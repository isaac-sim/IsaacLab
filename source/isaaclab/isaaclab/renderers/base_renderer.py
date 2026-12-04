# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Abstract base class for renderer implementations."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING, Any, TypeAlias, Union

from .camera_render_spec import CameraRenderSpec
from .output_contract import RenderBufferKind, RenderBufferSpec

if TYPE_CHECKING:
    from collections.abc import Callable

    import torch
    import warp as wp

    from ..sensors.camera.camera_data import CameraData
    from ..sim import SimulationContext
    from ..utils.warp import ProxyArray
    from .renderer_cfg import RendererCfg


class WriteMode(StrEnum):
    """OV Simulation Data API modes for an Update operation."""

    UPSERT = "UPSERT"
    INSERT = "INSERT"


ValueColumn: TypeAlias = Union[Sequence[str], "wp.array", "ProxyArray"]
"""A string key column or a typed array of renderer input values."""


@dataclass(frozen=True)
class Update:
    """Update named inputs of one registered render product.

    Put the path returned by ``create_render_data()`` in ``keys=(path,)``. Each column is
    one array-valued product attribute with one element per view in sensor order.
    """

    keys: ValueColumn
    attributes: Sequence[str]
    columns: Sequence[ValueColumn]
    simulation_time_ns: int | None = None
    write_mode: WriteMode = WriteMode.UPSERT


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
    def create_render_data(self, spec: CameraRenderSpec) -> str:
        """Create render data for the given camera :class:`CameraRenderSpec`.

        Args:
            spec: Immutable description of the tiled camera (paths, config, device).

        Returns:
            Absolute data path identifying this capture within the simulation. It stays valid until :meth:`cleanup`.
            Pass the path back to this renderer for all subsequent camera operations. Camera still forwards
            legacy object handles from custom implementations during the deprecation period.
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

    def write(self, write: Sequence[Update], *, simulation_time_ns: int | None = None) -> None:
        """Write one complete camera sample to an existing render product.

        Args:
            write: A single Update keyed by the path from :meth:`create_render_data`.
                Supply position and orientation for every view, with optional initial intrinsics.
            simulation_time_ns: Optional timestamp metadata. Camera samples are applied in call order.
        """
        raise NotImplementedError(f"{type(self).__name__} does not support renderer writes.")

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
        attributes = ("camera:position", "camera:orientation")
        columns = (positions, orientations)
        if intrinsics is not None:
            attributes += ("camera:intrinsics",)
            columns += (intrinsics,)
        update = Update(keys=(render_data,), attributes=attributes, columns=columns)
        self.write((update,))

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
            render_data: The capture data path returned by :meth:`create_render_data`.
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
        :meth:`~isaaclab.sim.SimulationContext.clear_instance` calls this once at
        simulation teardown, while the stage and the underlying renderer backend are still alive.

        The default implementation is a no-op, for backends whose state lives entirely on the
        render data. Implementations must be idempotent.
        """
        return
