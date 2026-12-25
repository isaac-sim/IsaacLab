# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import pathlib
import sys
import tempfile
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, ClassVar

import torch
import warp as wp

import isaaclab.utils.math as math_utils
from isaaclab.sensors.sensor_base import SensorBase
from isaaclab.sim.views import FrameView

from .spatialrt_camera_cfg import SpatialRTCameraCfg
from .spatialrt_camera_data import SpatialRTCameraData

if TYPE_CHECKING:
    from isaaclab.sim import SimulationContext


class SpatialRTCamera(SensorBase):
    """Scene-managed RGB-D camera sensor backed by the optional ``spatialrt`` package.

    Integrates with :class:`~isaaclab.scene.InteractiveScene` through :class:`SensorBase` and
    :class:`SpatialRTCameraCfg`:

    - **Scene construction**: Declare :class:`SpatialRTCameraCfg` on an
      :class:`~isaaclab.scene.InteractiveSceneCfg` with ``prim_path`` pointing to the parent body
      or frame and ``offset`` specifying the local mount pose ``(pos, rot)`` using Isaac Lab's
      ``(x, y, z, w)`` quaternion convention.
    - **Cloned environment origins**: Scene-driven updates automatically forward the active scene
      or clone-plan ``env_origins`` to ``SplitSpaceSensor`` so cloned environments query local
      capsule coordinates while :attr:`SpatialRTCameraData.pos_w` remains in world coordinates.
    - **Static capsule & opt-in demo arena**: :attr:`SpatialRTCameraCfg.capsule_path` points to a
      caller-owned pre-baked ``.npz`` scene capsule aligned to the static physics geometry. To
      avoid silently rendering an unrelated environment, leaving ``capsule_path`` empty raises a
      ``ValueError`` unless :attr:`SpatialRTCameraCfg.use_demo_arena` is explicitly set to
      ``True`` (which bakes a temporary synthetic demo arena owned by this sensor and removes it
      in :meth:`close`).
    - **Dynamic robots and rigid objects**: Register local-frame meshes via
      :attr:`SpatialRTCameraCfg.dynamic_meshes` and bind their per-environment prims via
      :attr:`SpatialRTCameraCfg.dynamic_prim_paths` (resolved through backend-agnostic
      :class:`~isaaclab.sim.views.FrameView` across PhysX, OVPhysX, and Newton) so articulated
      links and movable rigid objects stay synchronized with physics on every update, or forward
      explicit per-link poses via :meth:`render_from_poses`. Unregistered physics prims are not
      automatically extracted from the USD stage by this sensor.
    - **Outputs**: :attr:`data` refreshes only due environment rows lazily according to
      :attr:`SpatialRTCameraCfg.update_period` and exposes mounted world poses
      (:attr:`SpatialRTCameraData.pos_w` [m], :attr:`SpatialRTCameraData.quat_w_world` in
      ``(x, y, z, w)``) together with ``data.output["rgb"]`` ``(N, H, W, 3)`` and
      ``data.output["distance_to_image_plane"]`` [m] ``(N, H, W, 1)``.
    """

    SUPPORTED_DATA_TYPES: ClassVar[frozenset[str]] = frozenset({"rgb", "distance_to_image_plane"})
    """Supported output modality names for :attr:`SpatialRTCameraCfg.data_types`."""

    cfg: SpatialRTCameraCfg
    """The configuration parameters."""

    def __init__(self, cfg: SpatialRTCameraCfg, sim: SimulationContext) -> None:
        """Initialize the SpatialRT camera sensor.

        Args:
            cfg: Configuration parameters for the sensor.
            sim: Simulation context the sensor belongs to.

        Raises:
            ValueError: If image dimensions, ``face_res``, ``data_types``, capsule/demo-arena
                settings, or dynamic mesh bindings are invalid.
            ModuleNotFoundError: If the optional ``spatialrt`` package (or one of its dependencies)
                is not installed.
        """
        if cfg.width <= 0 or cfg.height <= 0:
            raise ValueError(f"Camera dimensions must be positive, got ({cfg.width}, {cfg.height}).")
        if cfg.face_res <= 0:
            raise ValueError(f"Cubemap face_res must be positive, got {cfg.face_res}.")
        if not cfg.data_types:
            raise ValueError("SpatialRTCameraCfg.data_types must specify at least one modality.")
        unsupported = [name for name in cfg.data_types if name not in self.SUPPORTED_DATA_TYPES]
        if unsupported:
            raise ValueError(
                f"Unsupported SpatialRTCamera data_types: {unsupported}. "
                f"Supported data_types: {sorted(self.SUPPORTED_DATA_TYPES)}."
            )

        capsule_path = cfg.capsule_path.strip()
        if capsule_path and cfg.use_demo_arena:
            raise ValueError("SpatialRTCameraCfg cannot set both capsule_path and use_demo_arena=True.")
        if not capsule_path and not cfg.use_demo_arena:
            raise ValueError(
                "SpatialRTCameraCfg requires capsule_path to a pre-baked .npz scene capsule, "
                "or use_demo_arena=True to explicitly opt in to the synthetic demo arena."
            )

        dynamic_prim_paths = tuple(cfg.dynamic_prim_paths)
        if any(not isinstance(path, str) or not path.strip() for path in dynamic_prim_paths):
            raise ValueError("SpatialRTCameraCfg.dynamic_prim_paths entries must be non-empty strings.")
        if dynamic_prim_paths and cfg.dynamic_meshes is None:
            raise ValueError("SpatialRTCameraCfg.dynamic_prim_paths requires dynamic_meshes to be configured.")
        if cfg.dynamic_meshes is not None and not callable(cfg.dynamic_meshes):
            self._validate_dynamic_meshes(cfg.dynamic_meshes, dynamic_prim_paths)

        import spatialrt  # noqa: PLC0415

        self._srt: Any = spatialrt
        self._data = SpatialRTCameraData()
        self._view: FrameView | None = None
        self._dynamic_views: list[FrameView] = []
        self._num_dynamic_links: int = 0
        self._sensor: Any | None = None
        self._tmp_dir: tempfile.TemporaryDirectory[str] | None = None
        self._zero_origins: torch.Tensor | None = None
        self._offset_pos_b: torch.Tensor | None = None
        self._offset_quat_xyzw: torch.Tensor | None = None

        super().__init__(cfg, sim)

    @staticmethod
    def _validate_dynamic_meshes(dynamic_meshes: Any, dynamic_prim_paths: tuple[str, ...]) -> int:
        """Validate a resolved dynamic mesh registry against optional prim path bindings."""
        num_links = getattr(dynamic_meshes, "num_links", None)
        if not isinstance(num_links, int) or isinstance(num_links, bool) or num_links <= 0:
            raise ValueError("SpatialRTCameraCfg.dynamic_meshes must expose a positive integer num_links.")
        if dynamic_prim_paths and len(dynamic_prim_paths) != num_links:
            raise ValueError(
                f"Expected {num_links} dynamic_prim_paths matching dynamic_meshes.num_links, "
                f"got {len(dynamic_prim_paths)}."
            )
        return num_links

    def __del__(self, _sys: Any = sys) -> None:
        """Release view handles and temporary capsule directories outside interpreter shutdown."""
        if _sys.is_finalizing() or _sys.meta_path is None:
            return
        self.close()

    def __str__(self) -> str:
        """Return a human-readable summary of the sensor instance."""
        return (
            f"SpatialRTCamera @ '{self.cfg.prim_path}':\n"
            f"\tdata types        : {list(self.cfg.data_types)}\n"
            f"\tupdate period (s) : {self.cfg.update_period}\n"
            f"\tshape             : {self.image_shape}\n"
            f"\tnum instances     : {self.num_instances}\n"
            f"\tdynamic links     : {self._num_dynamic_links}\n"
        )

    @property
    def image_shape(self) -> tuple[int, int]:
        """Image dimensions as ``(height, width)`` in pixels."""
        return (self.cfg.height, self.cfg.width)

    @property
    def data(self) -> SpatialRTCameraData:
        """Sensor output data container, refreshing outdated buffers lazily."""
        self._update_outdated_buffers()
        return self._data

    def reset(self, env_ids: Sequence[int] | None = None, env_mask: wp.array | None = None) -> None:
        """Reset sensor timing clocks and mark the selected environments outdated.

        Args:
            env_ids: Environment indices to reset. Defaults to None (all environments).
            env_mask: Boolean Warp mask selecting environments to reset. Takes precedence over
                ``env_ids`` when provided.
        """
        resolved_mask = self._resolve_indices_and_mask(env_ids, env_mask)
        super().reset(env_mask=resolved_mask)
        self._invalidate_buffers(resolved_mask)

    def _initialize_impl(self) -> None:
        """Bind parent and dynamic frame views, prepare the scene capsule, and allocate GPU render buffers."""
        super()._initialize_impl()

        try:
            provider = self._sim.get_scene_data_provider()
            self._view = FrameView(
                self.cfg.prim_path, device=self._device, stage=self.stage, scene_data_backend=provider.backend
            )
            self._check_env_count(self._view.count, self.cfg.prim_path)

            capsule_path = self.cfg.capsule_path.strip()
            if self.cfg.use_demo_arena:
                if self._tmp_dir is None:
                    self._tmp_dir = tempfile.TemporaryDirectory()
                auto_cap = pathlib.Path(self._tmp_dir.name) / "spatialrt_auto_capsule.npz"
                self._srt.build_demo_arena_capsule(auto_cap, device=str(self._device), face_res=self.cfg.face_res)
                capsule_path = str(auto_cap)
            elif not pathlib.Path(capsule_path).is_file():
                raise FileNotFoundError(f"SpatialRT scene capsule not found at '{capsule_path}'.")

            dynamic_prim_paths = tuple(self.cfg.dynamic_prim_paths)
            dynamic_meshes = (
                self.cfg.dynamic_meshes() if callable(self.cfg.dynamic_meshes) else self.cfg.dynamic_meshes
            )
            if dynamic_meshes is not None:
                self._num_dynamic_links = self._validate_dynamic_meshes(dynamic_meshes, dynamic_prim_paths)
            else:
                self._num_dynamic_links = 0

            self._dynamic_views = []
            for dyn_path in dynamic_prim_paths:
                dyn_view = FrameView(
                    dyn_path, device=self._device, stage=self.stage, scene_data_backend=provider.backend
                )
                self._check_env_count(dyn_view.count, dyn_path)
                self._dynamic_views.append(dyn_view)

            # Mount translation and rotation are composed on the Isaac Lab side so reported camera poses
            # in SpatialRTCameraData match the exact pose supplied to SplitSpaceSensor.
            srt_cfg = self._srt.SplitSpaceCameraCfg(
                capsule_path=capsule_path,
                width=self.cfg.width,
                height=self.cfg.height,
                offset_pos=(0.0, 0.0, 0.0),
                offset_quat_wxyz=(1.0, 0.0, 0.0, 0.0),
            )
            sensor_kwargs: dict[str, Any] = {
                "cfg": srt_cfg,
                "num_envs": self._num_envs,
                "device": str(self._device),
            }
            if dynamic_meshes is not None:
                sensor_kwargs["dynamic_meshes"] = dynamic_meshes
            self._sensor = self._srt.SplitSpaceSensor(**sensor_kwargs)
        except Exception:
            self.close()
            raise

        self._zero_origins = torch.zeros((self._num_envs, 3), dtype=torch.float32, device=self._device)
        self._offset_pos_b = torch.tensor(
            self.cfg.offset.pos, dtype=torch.float32, device=self._device
        ).expand(self._num_envs, 3)
        offset_q = torch.tensor(self.cfg.offset.rot, dtype=torch.float32, device=self._device).unsqueeze(0)
        self._offset_quat_xyzw = math_utils.normalize(offset_q).expand(self._num_envs, 4)

        self._data.pos_w = torch.zeros((self._num_envs, 3), dtype=torch.float32, device=self._device)
        self._data.quat_w_world = (
            torch.tensor([0.0, 0.0, 0.0, 1.0], dtype=torch.float32, device=self._device)
            .unsqueeze(0)
            .repeat(self._num_envs, 1)
        )
        self._data.output = {}
        self._invalidate_buffers(self._ALL_ENV_MASK)

    def _resolve_scene_env_origins(self) -> torch.Tensor:
        """Resolve per-environment world origins from the active scene or clone plan."""
        assert self._zero_origins is not None
        if self._is_global:
            return self._zero_origins
        provider = self._sim.get_scene_data_provider()
        get_scene = getattr(provider, "get_interactive_scene", None)
        scene = get_scene() if callable(get_scene) else None
        scene_origins = getattr(scene, "env_origins", None) if scene is not None else None
        if scene_origins is not None:
            return torch.as_tensor(scene_origins, dtype=torch.float32, device=self._device)
        clone_plan = self._sim.get_clone_plan()
        plan_positions = getattr(clone_plan, "positions", None) if clone_plan is not None else None
        if plan_positions is not None:
            return torch.as_tensor(plan_positions, dtype=torch.float32, device=self._device)
        return self._zero_origins

    def _publish_rgbd_rows(
        self,
        rgbd: torch.Tensor,
        cam_pos_w: torch.Tensor,
        cam_quat_xyzw: torch.Tensor,
        env_ids: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Write rendered RGB-D and mounted world poses into sensor-owned output storage."""
        assert self._data.pos_w is not None and self._data.quat_w_world is not None
        if "rgb" in self.cfg.data_types and (
            "rgb" not in self._data.output or self._data.output["rgb"].dtype != rgbd.dtype
        ):
            self._data.output["rgb"] = torch.zeros(
                (self._num_envs, self.cfg.height, self.cfg.width, 3),
                dtype=rgbd.dtype,
                device=rgbd.device,
            )
        if "distance_to_image_plane" in self.cfg.data_types and (
            "distance_to_image_plane" not in self._data.output
            or self._data.output["distance_to_image_plane"].dtype != rgbd.dtype
        ):
            self._data.output["distance_to_image_plane"] = torch.zeros(
                (self._num_envs, self.cfg.height, self.cfg.width, 1),
                dtype=rgbd.dtype,
                device=rgbd.device,
            )

        if env_ids is None:
            self._data.pos_w.copy_(cam_pos_w)
            self._data.quat_w_world.copy_(cam_quat_xyzw)
            if "rgb" in self.cfg.data_types:
                self._data.output["rgb"].copy_(rgbd[..., :3])
            if "distance_to_image_plane" in self.cfg.data_types:
                self._data.output["distance_to_image_plane"].copy_(rgbd[..., 3:4])
        else:
            self._data.pos_w[env_ids] = cam_pos_w
            self._data.quat_w_world[env_ids] = cam_quat_xyzw
            if "rgb" in self.cfg.data_types:
                self._data.output["rgb"][env_ids] = rgbd[..., :3]
            if "distance_to_image_plane" in self.cfg.data_types:
                self._data.output["distance_to_image_plane"][env_ids] = rgbd[..., 3:4]
        return self._data.output

    def _read_dynamic_link_states_xyzw(self, env_ids: torch.Tensor | None = None) -> torch.Tensor | None:
        """Query bound dynamic frame views and stack world poses as ``(N, L, 7)`` in Isaac Lab ``xyzw`` format."""
        if not self._dynamic_views:
            return None
        link_states: list[torch.Tensor] = []
        for dyn_view in self._dynamic_views:
            pos_w, quat_xyzw = dyn_view.get_world_poses()
            pos_t = pos_w.torch if env_ids is None else pos_w.torch[env_ids]
            quat_t = quat_xyzw.torch if env_ids is None else quat_xyzw.torch[env_ids]
            pos_t = pos_t.to(device=self._device, dtype=torch.float32)
            quat_t = math_utils.normalize(quat_t.to(device=self._device, dtype=torch.float32))
            link_states.append(torch.cat((pos_t, quat_t), dim=-1))
        return torch.stack(link_states, dim=1)

    def _prepare_dynamic_link_states_wxyz(
        self,
        dynamic_link_states_w: torch.Tensor | None,
        batch_size: int,
    ) -> torch.Tensor | None:
        """Validate ``(batch_size, L, 7)`` Isaac Lab ``xyzw`` poses and convert quaternions to ``wxyz``."""
        if dynamic_link_states_w is None:
            return None
        if self._num_dynamic_links == 0:
            raise ValueError(
                "dynamic_link_states_w was provided, but SpatialRTCameraCfg.dynamic_meshes is not configured."
            )
        expected_shape = (batch_size, self._num_dynamic_links, 7)
        if tuple(dynamic_link_states_w.shape) != expected_shape:
            raise ValueError(
                f"Expected dynamic_link_states_w shape {expected_shape}, got {tuple(dynamic_link_states_w.shape)}."
            )
        states = dynamic_link_states_w.to(device=self._device, dtype=torch.float32)
        link_pos = states[..., :3]
        link_quat_xyzw = math_utils.normalize(states[..., 3:7])
        link_quat_wxyz = math_utils.convert_quat(link_quat_xyzw, to="wxyz")
        return torch.cat((link_pos, link_quat_wxyz), dim=-1).contiguous()

    def _update_buffers_impl(self, env_mask: wp.array) -> None:
        """Refresh RGB-D buffers and poses only for environments marked due in ``env_mask``."""
        if self._view is None or self._sensor is None or self._offset_pos_b is None or self._offset_quat_xyzw is None:
            raise RuntimeError(f"SpatialRTCamera at '{self.cfg.prim_path}' has not been initialized.")

        due_ids = wp.to_torch(env_mask).to(dtype=torch.bool).nonzero(as_tuple=False).squeeze(-1)
        if due_ids.numel() == 0:
            return

        parent_pos_w, parent_quat_xyzw = self._view.get_world_poses()
        scene_origins = self._resolve_scene_env_origins()

        if due_ids.numel() == self._num_envs:
            dyn_states_xyzw = self._read_dynamic_link_states_xyzw()
            self.render_from_poses(
                parent_pos_w.torch,
                parent_quat_xyzw.torch,
                env_origins=scene_origins,
                dynamic_link_states_w=dyn_states_xyzw,
            )
            return

        sub_pos = parent_pos_w.torch[due_ids].to(device=self._device, dtype=torch.float32)
        sub_quat = math_utils.normalize(parent_quat_xyzw.torch[due_ids].to(device=self._device, dtype=torch.float32))
        sub_origins = scene_origins[due_ids]
        sub_dyn_xyzw = self._read_dynamic_link_states_xyzw(env_ids=due_ids)
        sub_dyn_wxyz = self._prepare_dynamic_link_states_wxyz(sub_dyn_xyzw, batch_size=int(due_ids.numel()))

        cam_pos_w = sub_pos + math_utils.quat_apply(sub_quat, self._offset_pos_b[due_ids])
        cam_quat_xyzw = math_utils.normalize(math_utils.quat_mul(sub_quat, self._offset_quat_xyzw[due_ids]))
        cam_quat_wxyz = math_utils.convert_quat(cam_quat_xyzw, to="wxyz")

        render_kwargs: dict[str, Any] = {
            "base_pos_w": cam_pos_w,
            "base_quat_wxyz": cam_quat_wxyz,
            "env_origins": sub_origins,
        }
        if sub_dyn_wxyz is not None:
            render_kwargs["dynamic_link_states_w"] = sub_dyn_wxyz
        rgbd = self._sensor.render_from_isaac_states(**render_kwargs)
        self._publish_rgbd_rows(rgbd, cam_pos_w, cam_quat_xyzw, env_ids=due_ids)

    def render_from_poses(
        self,
        parent_pos_w: torch.Tensor,
        parent_quat_xyzw: torch.Tensor,
        env_origins: torch.Tensor | None = None,
        dynamic_link_states_w: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Compose the camera mount offset with parent poses and render batched RGB-D observations.

        Args:
            parent_pos_w: Parent-frame positions in world coordinates [m] with shape ``(N, 3)``.
            parent_quat_xyzw: Parent-frame orientations in world coordinates as ``(x, y, z, w)``
                quaternions with shape ``(N, 4)``.
            env_origins: Optional per-environment world origins [m] with shape ``(N, 3)`` subtracted
                before querying capsule coordinates. When ``None``, reuses an internal zero-origin
                buffer on the sensor device without allocating.
            dynamic_link_states_w: Optional dynamic link/object poses in world coordinates with
                shape ``(N, L, 7)`` ordered as ``(x, y, z, qx, qy, qz, qw)`` (meters and Isaac Lab
                ``xyzw`` quaternions), matching :attr:`SpatialRTCameraCfg.dynamic_meshes`.

        Returns:
            Dictionary mapping each configured modality in :attr:`SpatialRTCameraCfg.data_types` to
            its rendered tensor: ``"rgb"`` with shape ``(N, H, W, 3)`` and/or
            ``"distance_to_image_plane"`` in meters [m] with shape ``(N, H, W, 1)``.

        Raises:
            RuntimeError: If the sensor has not been initialized yet.
            ValueError: If input pose tensors do not match expected shapes or if
                ``dynamic_link_states_w`` is supplied without ``dynamic_meshes``.
        """
        if (
            self._sensor is None
            or self._zero_origins is None
            or self._offset_pos_b is None
            or self._offset_quat_xyzw is None
            or self._data.pos_w is None
            or self._data.quat_w_world is None
        ):
            raise RuntimeError(f"SpatialRTCamera at '{self.cfg.prim_path}' has not been initialized.")

        if parent_pos_w.shape != (self._num_envs, 3):
            raise ValueError(
                f"Expected parent_pos_w shape ({self._num_envs}, 3), got {tuple(parent_pos_w.shape)}."
            )
        if parent_quat_xyzw.shape != (self._num_envs, 4):
            raise ValueError(
                f"Expected parent_quat_xyzw shape ({self._num_envs}, 4), got {tuple(parent_quat_xyzw.shape)}."
            )
        if env_origins is not None and env_origins.shape != (self._num_envs, 3):
            raise ValueError(
                f"Expected env_origins shape ({self._num_envs}, 3), got {tuple(env_origins.shape)}."
            )

        dyn_states_wxyz = self._prepare_dynamic_link_states_wxyz(
            dynamic_link_states_w, batch_size=self._num_envs
        )

        parent_pos = parent_pos_w.to(device=self._device, dtype=torch.float32)
        parent_quat = math_utils.normalize(parent_quat_xyzw.to(device=self._device, dtype=torch.float32))

        cam_pos_w = parent_pos + math_utils.quat_apply(parent_quat, self._offset_pos_b)
        cam_quat_xyzw = math_utils.normalize(math_utils.quat_mul(parent_quat, self._offset_quat_xyzw))
        cam_quat_wxyz = math_utils.convert_quat(cam_quat_xyzw, to="wxyz")

        origins = (
            self._zero_origins
            if env_origins is None
            else env_origins.to(device=self._device, dtype=torch.float32)
        )

        render_kwargs: dict[str, Any] = {
            "base_pos_w": cam_pos_w,
            "base_quat_wxyz": cam_quat_wxyz,
            "env_origins": origins,
        }
        if dyn_states_wxyz is not None:
            render_kwargs["dynamic_link_states_w"] = dyn_states_wxyz
        rgbd = self._sensor.render_from_isaac_states(**render_kwargs)
        return self._publish_rgbd_rows(rgbd, cam_pos_w, cam_quat_xyzw)

    def close(self) -> None:
        """Release frame views and remove any temporary auto-baked capsule directory."""
        for dyn_view in getattr(self, "_dynamic_views", ()):
            dyn_view.close()
        if hasattr(self, "_dynamic_views"):
            self._dynamic_views.clear()
        if getattr(self, "_view", None) is not None:
            self._view.close()
            self._view = None
        if hasattr(self, "_sensor"):
            self._sensor = None
        if getattr(self, "_tmp_dir", None) is not None:
            self._tmp_dir.cleanup()
            self._tmp_dir = None
