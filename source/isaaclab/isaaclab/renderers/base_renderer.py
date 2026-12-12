# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Abstract base class for renderer implementations."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar

from .camera_render_spec import CameraRenderSpec
from .output_contract import RenderBufferKind, RenderBufferSpec

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    import torch
    import warp as wp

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

    @abstractmethod
    def supported_output_types(self) -> dict[RenderBufferKind, RenderBufferSpec]:
        """Per-output layout (channels + dtype) this renderer can produce.

        Outputs absent from the mapping are not produced by this backend.

        Returns:
            Mapping from supported :class:`RenderBufferKind` to its :class:`RenderBufferSpec`.
        """
        pass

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
    def create_render_data(self, spec: CameraRenderSpec, *, data_path: str) -> None:
        """Create render data for the given camera :class:`CameraRenderSpec`.

        Args:
            spec: Immutable description of the tiled camera (paths, config, device).
            data_path: Absolute path to register on this renderer, such as ``/Sensor/Wrist``.
                Pass it to subsequent camera operations. Cleanup makes it available for reuse.

        Raises:
            FileExistsError: If the path is already registered on this renderer.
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
        """Snapshot metadata for the next capture when its image will be delivered asynchronously.

        Synchronous renderers need no snapshot. Delayed captures publish their pose, calibration,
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
    def update_camera(
        self,
        render_data: str,
        positions: ProxyArray,
        orientations: ProxyArray,
        intrinsics: ProxyArray,
    ) -> None:
        """Update camera poses and supply initial calibration for the next render.

        Backends may use ``intrinsics`` to initialize projection state. Runtime calibration changes
        are submitted separately through :meth:`update_camera_intrinsics`.

        Args:
            render_data: The capture data path from :meth:`create_render_data`.
            positions: Camera positions in world frame. Shape ``(N,)``, dtype ``wp.vec3f``.
                Use ``.torch`` for a ``(N, 3)`` tensor view.
            orientations: Camera orientations as quaternions ``(x, y, z, w)``. Shape ``(N,)``,
                dtype ``wp.quatf``. Use ``.torch`` for a ``(N, 4)`` tensor view.
            intrinsics: Camera intrinsic matrices. Shape ``(N,)``, dtype ``wp.mat33f``.
                Use ``.torch`` for a ``(N, 3, 3)`` tensor view.
        """
        pass

    def update_camera_intrinsics(self, render_data: str, intrinsics: wp.array, parameters: wp.array) -> None:
        """Apply a proposed runtime calibration without accessing the authored USD stage.

        Called only for calibration changes, independently of pose updates. The camera commits its
        public buffers after this succeeds. Backends validate restrictions before modifying runtime
        state, and consume the arrays before returning or order their reads on the producing Warp
        stream; the camera reuses their storage on the next call.

        Args:
            render_data: The capture data path.
            intrinsics: Complete proposed calibration, shape (N,), dtype ``wp.mat33f``.
            parameters: Complete physical projection parameters, shape (5, N), dtype ``wp.float32``.
                Rows are focal length, horizontal/vertical aperture, and horizontal/vertical aperture
                offsets, in the scene's camera length units. Unselected cameras retain their values.
        """
        raise NotImplementedError(f"{type(self).__name__} does not support runtime camera calibration.")

    def advance(self, physics_step_count: int) -> None:
        """Record the simulated time that the next capture renders.

        Called after each physics step. It must not render.
        A renderer whose sensors share one clock steps it to this time on the next capture. The
        default does nothing.

        Args:
            physics_step_count: Physics steps integrated since the simulation was created.
        """

    @abstractmethod
    def render(self, render_data: str) -> None:
        """Submit a capture; :meth:`read_output` publishes its camera's available observation.

        Args:
            render_data: The capture data path from :meth:`create_render_data`.
        """
        pass

    def render_batch(self, render_data: Sequence[str]) -> None:
        """Submit captures for a collection of cameras.

        All camera poses and shared scene state must be prepared before calling this method.
        An empty sequence is a no-op. Each path must belong to this renderer and appear once.
        The default implementation calls :meth:`render` for each camera; subclasses may override
        this method to submit all cameras together.

        Args:
            render_data: Capture data paths from :meth:`create_render_data`.
        """
        for data in render_data:
            self.render(data)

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

    def reset_mask(self, render_data: str, env_mask: wp.array, *, env_ids: Sequence[int] | None = None) -> None:
        """Reset the renderer-owned state of a camera for the environments of a mask.

        :class:`~isaaclab.sensors.Camera` calls this on every reset. The default calls :meth:`reset` with
        ``env_ids``, which is ``None`` for all environments when the caller has only the mask, so a renderer that
        implements only :meth:`reset` keeps working. A renderer whose state is separable per environment overrides
        this to reset only the environments of the mask.

        Args:
            render_data: The capture data path from :meth:`create_render_data`.
            env_mask: Boolean mask of the environments being reset. The caller owns it, so an implementation copies
                it to keep it.
            env_ids: The same environments as indices, when the caller has them.
        """
        self.reset(render_data, env_ids)

    def close(self) -> None:
        """Release resources owned by the renderer itself rather than by a render data.

        A renderer is shared by every camera whose configuration resolves to it (see
        :meth:`~isaaclab.sim.SimulationContext.get_or_create_backend`), so state it owns
        outlives any single camera and cannot be released from :meth:`cleanup`.
        :meth:`~isaaclab.sim.SimulationContext.clear_instance` calls this once at
        simulation teardown, while the stage and the underlying renderer backend are still alive.

        The default implementation is a no-op, for backends whose state lives entirely on the
        render data. Implementations must be idempotent.
        """
        return
