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
    - **Capsule ownership**: When :attr:`SpatialRTCameraCfg.capsule_path` points to an existing
      ``.npz`` capsule, the file remains caller-owned. When empty, initialization bakes a
      temporary arena capsule owned by this sensor and deletes it in :meth:`close`.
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
            ValueError: If image dimensions, ``face_res``, or ``data_types`` are invalid.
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

        import spatialrt  # noqa: PLC0415

        self._srt: Any = spatialrt
        self._data = SpatialRTCameraData()
        self._view: FrameView | None = None
        self._sensor: Any | None = None
        self._tmp_dir: tempfile.TemporaryDirectory[str] | None = None
        self._zero_origins: torch.Tensor | None = None
        self._offset_pos_b: torch.Tensor | None = None
        self._offset_quat_xyzw: torch.Tensor | None = None

        super().__init__(cfg, sim)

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
        """Bind parent frame views, prepare the scene capsule, and allocate GPU render buffers."""
        super()._initialize_impl()

        provider = self._sim.get_scene_data_provider()
        self._view = FrameView(
            self.cfg.prim_path, device=self._device, stage=self.stage, scene_data_backend=provider.backend
        )
        self._check_env_count(self._view.count, self.cfg.prim_path)

        capsule_path = self.cfg.capsule_path
        if not capsule_path:
            if self._tmp_dir is None:
                self._tmp_dir = tempfile.TemporaryDirectory()
            auto_cap = pathlib.Path(self._tmp_dir.name) / "spatialrt_auto_capsule.npz"
            self._srt.build_demo_arena_capsule(auto_cap, device=str(self._device), face_res=self.cfg.face_res)
            capsule_path = str(auto_cap)

        # Mount translation and rotation are composed on the Isaac Lab side so reported camera poses
        # in SpatialRTCameraData match the exact pose supplied to SplitSpaceSensor.
        srt_cfg = self._srt.SplitSpaceCameraCfg(
            capsule_path=capsule_path,
            width=self.cfg.width,
            height=self.cfg.height,
            offset_pos=(0.0, 0.0, 0.0),
            offset_quat_wxyz=(1.0, 0.0, 0.0, 0.0),
        )
        self._sensor = self._srt.SplitSpaceSensor(
            cfg=srt_cfg,
            num_envs=self._num_envs,
            device=str(self._device),
        )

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
            self.render_from_poses(parent_pos_w.torch, parent_quat_xyzw.torch, env_origins=scene_origins)
            return

        sub_pos = parent_pos_w.torch[due_ids].to(device=self._device, dtype=torch.float32)
        sub_quat = math_utils.normalize(parent_quat_xyzw.torch[due_ids].to(device=self._device, dtype=torch.float32))
        sub_origins = scene_origins[due_ids]

        cam_pos_w = sub_pos + math_utils.quat_apply(sub_quat, self._offset_pos_b[due_ids])
        cam_quat_xyzw = math_utils.normalize(math_utils.quat_mul(sub_quat, self._offset_quat_xyzw[due_ids]))
        cam_quat_wxyz = math_utils.convert_quat(cam_quat_xyzw, to="wxyz")

        rgbd = self._sensor.render_from_isaac_states(
            base_pos_w=cam_pos_w,
            base_quat_wxyz=cam_quat_wxyz,
            env_origins=sub_origins,
        )
        self._publish_rgbd_rows(rgbd, cam_pos_w, cam_quat_xyzw, env_ids=due_ids)

    def render_from_poses(
        self,
        parent_pos_w: torch.Tensor,
        parent_quat_xyzw: torch.Tensor,
        env_origins: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Compose the camera mount offset with parent poses and render batched RGB-D observations.

        Args:
            parent_pos_w: Parent-frame positions in world coordinates [m] with shape ``(N, 3)``.
            parent_quat_xyzw: Parent-frame orientations in world coordinates as ``(x, y, z, w)``
                quaternions with shape ``(N, 4)``.
            env_origins: Optional per-environment world origins [m] with shape ``(N, 3)`` subtracted
                before querying capsule coordinates. When ``None``, reuses an internal zero-origin
                buffer on the sensor device without allocating.

        Returns:
            Dictionary mapping each configured modality in :attr:`SpatialRTCameraCfg.data_types` to
            its rendered tensor: ``"rgb"`` with shape ``(N, H, W, 3)`` and/or
            ``"distance_to_image_plane"`` in meters [m] with shape ``(N, H, W, 1)``.

        Raises:
            RuntimeError: If the sensor has not been initialized yet.
            ValueError: If input pose tensors do not match ``(num_instances, 3)`` and
                ``(num_instances, 4)``.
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

        rgbd = self._sensor.render_from_isaac_states(
            base_pos_w=cam_pos_w,
            base_quat_wxyz=cam_quat_wxyz,
            env_origins=origins,
        )
        return self._publish_rgbd_rows(rgbd, cam_pos_w, cam_quat_xyzw)

    def close(self) -> None:
        """Release the frame view and remove any temporary auto-baked capsule directory."""
        if getattr(self, "_view", None) is not None:
            self._view.close()
            self._view = None
        if getattr(self, "_tmp_dir", None) is not None:
            self._tmp_dir.cleanup()
            self._tmp_dir = None
