# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Abstract base class for renderer implementations."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar

from .output_contract import BUFFER_LAYOUTS, RenderBufferKind, RenderBufferSpec
from .sensor_render_spec import SensorRenderSpec

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Sequence

    import torch

    from ..sensors.camera.camera_data import CameraData
    from ..sim import SimulationContext
    from ..utils.warp import ProxyArray
    from .renderer_cfg import RendererCfg


@dataclass(frozen=True)
class VisualMaterialBatch:
    """One flat material-channel buffer and its aligned backend addresses."""

    channel: str
    material_paths: tuple[str, ...]
    shader_paths: tuple[str, ...]
    input_names: tuple[str, ...]
    values: torch.Tensor


class BaseRenderer(ABC):
    """Abstract base class for renderer implementations."""

    is_graphable: ClassVar[bool] = False
    """Whether :meth:`render` runs on the device without host work, so that a CUDA graph can record it."""
    is_reset_graphable: ClassVar[bool] = False
    """Whether :meth:`reset` runs on the device without host work, so that a CUDA graph can record it."""

    def __init__(self, cfg: RendererCfg, *, sim: SimulationContext) -> None:
        """Bind this renderer to its owning simulation.

        Args:
            cfg: Renderer configuration.
            sim: Simulation that creates and owns this renderer through its backend registry.
        """
        self.cfg = cfg
        self._sim = sim
        self._camera_pose_versions: dict[str, Any] = {}
        """Version of the pose that this renderer holds for each camera, by data path."""

    def initialize(self) -> None:
        """Post-physics one-time initialization hook. Called only once."""
        return

    @property
    def visual_material_writer(self) -> Callable[[tuple[VisualMaterialBatch, ...]], Any] | None:
        """Return the backend's shared material-writer factory, if supported.

        Its writer accepts ``None`` for a full sync or channel-to-material-offset device arrays plus
        one environment-id device array for partial writes, and provides an idempotent ``close()``.
        """
        return None

    def supported_output_types(self) -> dict[RenderBufferKind, RenderBufferSpec]:
        """Return buffer layouts for the outputs declared by this renderer."""
        specs = {kind: BUFFER_LAYOUTS[kind] for kind in self.cfg.supported_outputs or ()}
        if RenderBufferKind.SEMANTIC_SEGMENTATION in specs and self.cfg.colorize_semantic_segmentation:
            specs[RenderBufferKind.SEMANTIC_SEGMENTATION] = BUFFER_LAYOUTS[RenderBufferKind.RGBA]
        if RenderBufferKind.INSTANCE_SEGMENTATION in specs and self.cfg.colorize_instance_segmentation:
            specs[RenderBufferKind.INSTANCE_SEGMENTATION] = BUFFER_LAYOUTS[RenderBufferKind.RGBA]
        return specs

    @abstractmethod
    def prepare_stage(self, stage: Any, num_envs: int) -> None:
        """Prepare the stage for rendering before :meth:`create_render_data` is called.

        Some renderers need to export or preprocess the USD stage before
        creating render data. This method is called after the renderer is
        instantiated and before :meth:`create_render_data`.

        Args:
            stage: USD stage to prepare, or None if not applicable.
            num_envs: Number of environments.
        """
        pass

    @abstractmethod
    def create_render_data(self, spec: SensorRenderSpec, *, data_path: str) -> None:
        """Create render data for the given sensor specification.

        Args:
            spec: Immutable description of the tiled sensor (paths, config, device).
            data_path: Absolute path to register on this renderer, such as ``/Sensor/Wrist``.
                Pass it to subsequent sensor operations. Cleanup makes it available for reuse.

        Raises:
            FileExistsError: If the path is already registered on this renderer.
            TypeError: If this renderer does not support the sensor configuration type.
        """
        pass

    @abstractmethod
    def set_outputs(self, render_data: str, output_data: dict[str, ProxyArray]) -> None:
        """Store reference to output buffers for writing during render.

        Args:
            render_data: The capture data path from :meth:`create_render_data`.
            output_data: Dictionary mapping output names (e.g. ``"rgb"``, ``"depth"``)
                to pre-allocated :class:`~isaaclab.utils.warp.ProxyArray` wrappers where
                rendered data will be written. Use ``.warp`` for the underlying warp array
                or ``.torch`` for a zero-copy tensor view.
        """
        pass

    def prepare_capture(self, render_data: str, camera_data: CameraData, frame: ProxyArray) -> None:
        """Prepare the next capture after the camera recorded its poses and before calling :meth:`render`.

        Backends may initialize capture state here. Delayed captures publish their pose, calibration,
        and frame indices through ``camera_data.info[output_name]["capture"]`` without changing
        the live camera fields.

        Args:
            render_data: The capture data path.
            camera_data: Current camera pose and calibration.
            frame: Current per-environment capture indices, shape (N,), dtype ``wp.int64``.
        """

    @abstractmethod
    def update_transforms(self) -> None:
        """Update scene transforms before rendering.

        Called to sync physics/asset pose state into the renderer's scene representation.
        """
        pass

    @abstractmethod
    def update_geometries(self) -> None:
        """Update mutable geometry attributes before rendering.

        Called to sync physics-driven geometry such as mesh points, extents, or other
        per-frame geometry buffers into the renderer's scene representation.
        """
        pass

    @abstractmethod
    def update_sensor_pose(
        self,
        render_data: str,
        positions: ProxyArray,
        orientations: ProxyArray,
    ) -> None:
        """Update sensor poses for the next render.

        :meth:`update_camera_poses` calls this method for :class:`~isaaclab.sensors.camera.Camera` sensors. Call it
        for other sensors, and for captures registered without a camera sensor.

        Args:
            render_data: The capture data path from :meth:`create_render_data`.
            positions: Sensor positions in world frame. Shape ``(N,)``, dtype ``wp.vec3f``.
                Use ``.torch`` for a ``(N, 3)`` tensor view.
            orientations: Sensor orientations as quaternions ``(x, y, z, w)``. Shape ``(N,)``,
                dtype ``wp.quatf``. Use ``.torch`` for a ``(N, 4)`` tensor view.
        """
        pass

    def update_camera_poses(self, data_paths: Iterable[str]) -> None:
        """Take the current poses of the cameras that moved since this renderer last took them.

        :class:`~isaaclab.renderers.RenderContext` calls this method before :meth:`render`, with the captures to
        render. A renderer that draws more cameras than the requested ones calls it for those itself. Captures
        without a camera sensor keep the pose from :meth:`update_sensor_pose`.

        Args:
            data_paths: Capture data paths of the cameras.
        """
        cameras = self._sim.get_scene_data_provider().cameras_by_data_path
        for data_path in data_paths:
            camera = cameras.get(data_path)
            if camera is None:
                continue
            positions, orientations, version = camera.get_render_poses()
            if self._camera_pose_versions.get(data_path) != version:
                self.update_sensor_pose(data_path, positions, orientations)
                self._camera_pose_versions[data_path] = version

    def update_sensor_intrinsics(self, render_data: str, intrinsics: ProxyArray, parameters: ProxyArray) -> None:
        """Apply sensor calibration from device buffers.

        The camera commits its public buffers after this succeeds. Backends validate restrictions before
        modifying runtime state. They consume the arrays before returning or order their reads on the
        producing Warp stream so the camera can reuse their storage on the next call.
        Both calibration buffers are ``ProxyArray`` instances with ``.warp`` and ``.torch`` views.

        Args:
            render_data: The capture data path.
            intrinsics: Complete proposed calibration, shape (N,), dtype ``wp.mat33f``.
            parameters: Complete physical projection parameters, shape (5, N), dtype ``wp.float32``.
                Rows are focal length, horizontal/vertical aperture, and horizontal/vertical aperture
                offsets, in the scene's camera length units. Unselected cameras retain their values.
        """
        raise NotImplementedError(f"{type(self).__name__} does not support runtime camera calibration.")

    @abstractmethod
    def render(self, *render_data: str) -> None:
        """Submit captures after all camera poses and shared scene state have been prepared.

        Call :meth:`read_output` for each requested camera to publish its available observation.

        Args:
            render_data: Distinct capture paths registered with this renderer.
                Pass one positional argument per camera.
        """
        pass

    @abstractmethod
    def read_output(self, render_data: str, camera_data: CameraData) -> None:
        """Read rendered outputs from the renderer into the camera data container.

        Asynchronous renderers may return the previous capture with its matching metadata in
        ``camera_data.info``. Publishing one camera must not change another camera's observations.

        Args:
            render_data: The capture data path from :meth:`create_render_data`.
            camera_data: The :class:`~isaaclab.sensors.camera.camera_data.CameraData`
                instance to populate.
        """
        pass

    @abstractmethod
    def cleanup(self, render_data: str) -> None:
        """Release the renderer resources for a capture.

        Args:
            render_data: The capture data path passed to :meth:`create_render_data`.
        """
        pass

    def reset(self, render_data: str, env_ids: Sequence[int] | None = None) -> None:
        """Reset the renderer-owned state of a camera when its environments reset.

        A renderer implementation drops whatever per-camera state must not survive a reset.
        Examples are pending asynchronous observations and accumulated temporal render history.
        The default does nothing.

        Args:
            render_data: The capture data path from :meth:`create_render_data`.
            env_ids: Environments being reset, or ``None`` for all. An implementation may reset
                more than the given environments when its state is not separable per environment.
        """

    def close(self) -> None:
        """Release resources owned by the renderer itself rather than by a render data.

        A renderer is shared by every camera whose configuration resolves to it (see
        :meth:`~isaaclab.sim.SimulationContext.get_or_create_backend`), so state it owns
        outlives any single camera and cannot be released from :meth:`cleanup`.
        :meth:`~isaaclab.sim.SimulationContext.close` calls this once at
        simulation teardown, while the stage and the underlying renderer backend are still alive.

        The default implementation is a no-op, for backends whose state lives entirely on the
        render data. Implementations must be idempotent.
        """
        return
