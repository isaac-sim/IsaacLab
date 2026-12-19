# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""OVRTX version compatibility with lazy imports of the optional native runtime."""

from __future__ import annotations

import importlib.metadata
import logging
from collections import OrderedDict
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from functools import cache
from typing import TYPE_CHECKING

from packaging.version import InvalidVersion, Version

from ..ovstage_compat import check_wheel_requirements, installed_version, require_1_0, usd_population

if TYPE_CHECKING:
    import numpy as np
    import ovstage
    import warp as wp
    from ovrtx import RendererConfig

    from isaaclab.utils.warp import ProxyArray

    from ..stage import OvstageBackend
    from .ovrtx_renderer import OVRTXCameraRenderData, OVRTXLidarRenderData
    from .ovrtx_renderer_cfg import OVRTXBackendCfg

    SensorRenderData = OVRTXCameraRenderData | OVRTXLidarRenderData

logger = logging.getLogger(__name__)


def _detect_ovrtx_version() -> Version | None:
    """Return the installed ``ovrtx`` version from package metadata.

    Returns:
        The installed version, or ``None`` when ``ovrtx`` is absent or unparsable.
    """
    try:
        raw = importlib.metadata.version("ovrtx")
    except importlib.metadata.PackageNotFoundError:
        # Documentation and kitless environments without ovrtx do not install its distribution.
        return None
    try:
        return Version(raw)
    except InvalidVersion:
        logger.warning("Could not parse ovrtx version %r; assuming the OVRTX 0.7 lidar contract.", raw)
        return None


# Internal pre-1.0 builds report 0.8.0.dev versions; ovrtx 0.8 will not be published externally.
# TODO: Remove once pyproject.toml pins ovrtx >= 1.0.0.
OVRTX_VERSION: Version | None = _detect_ovrtx_version()
"""Installed ``ovrtx`` version, or ``None`` when absent or unparsable."""


def uses_ovrtx_08() -> bool:
    """Return whether :data:`OVRTX_VERSION` uses the post-0.7 lidar contract."""
    return OVRTX_VERSION is not None and OVRTX_VERSION.release[:2] >= (0, 8)


def requires_ovstage() -> bool:
    """Return whether OVRTX only renders from an attached OVStage."""
    return OVRTX_VERSION is not None and OVRTX_VERSION.major >= 1


class SensorPoseWriter:
    """Publish camera and lidar poses through the installed OVRTX scene API."""

    def __init__(self) -> None:
        import warp
        from ovstage import AttributeSemantic

        from .. import stage
        from .ovrtx_renderer_kernels import create_sensor_transforms_kernel

        self._warp = warp
        self._stage_support = stage
        self._matrix_semantic = AttributeSemantic.MATRIX
        self._token_semantic = AttributeSemantic.TOKEN_ID
        self._convert_pose = create_sensor_transforms_kernel
        self._coalesce = requires_ovstage()
        self._pending: OrderedDict[SensorRenderData, tuple[wp.array, wp.Stream]] = OrderedDict()
        self._stage: ovstage.Stage | None = None
        self._ordinal = -1
        self._known_paths: set[str] = set()
        self._shared_paths = False
        self._written: dict[str, set[str]] = {}

    def initialize_binding(
        self,
        scene: OvstageBackend,
        data: SensorRenderData,
        partitions: Sequence[str],
    ) -> None:
        """Set sensor metadata, skipping cells already written at this ordinal on OVStage 1.0."""
        import numpy as np

        paths = data.prim_paths
        if self._coalesce:
            self._begin_ordinal(scene)
            self._shared_paths |= not self._known_paths.isdisjoint(paths)
            self._known_paths.update(paths)
        self._write_attribute(scene, data, "omni:resetXformStack", np.full(data.num_envs, True, dtype=np.bool_))
        if partitions:
            tokens = np.array([scene.paths.intern_token(partition).raw_id for partition in partitions], dtype=np.uint64)
            self._write_attribute(scene, data, "omni:scenePartition", tokens, semantic=self._token_semantic)

    def update(
        self,
        data: SensorRenderData,
        positions: ProxyArray,
        orientations: ProxyArray,
        *,
        scene: OvstageBackend | None,
        warp_device: wp.Device,
        asynchronous: bool,
    ) -> None:
        """Convert sensor poses and publish them immediately or queue them for the next OVStage render.

        Args:
            data: Capture and pose buffers in resolved sensor path order.
            positions: World-frame positions in meters. Shape ``(N,)`` with dtype ``wp.vec3f``.
                The Torch view has shape ``(N, 3)``.
            orientations: Sensor-to-world quaternions in ``(x, y, z, w)`` order, with +X forward and +Z up.
                Shape ``(N,)`` with dtype ``wp.quatf``. The Torch view has shape ``(N, 4)``.
            scene: Attached OVStage, or None for a renderer-owned scene.
            warp_device: Device whose current stream produced the poses.
            asynchronous: Whether renderer-owned scene writes may complete asynchronously.
        """
        binding = data.xform_binding
        if binding is None:
            return
        stream = warp_device.stream
        matrices = data.pose_writes.acquire(stream)
        if scene is not None and self._coalesce:
            previous = self._pending.get(data)
            if previous is not None and previous[1] != stream:
                stream.wait_stream(previous[1])
        self._warp.launch(
            self._convert_pose,
            len(matrices),
            [positions, orientations, data.uses_camera_axes, matrices],
            device=matrices.device,
        )
        if scene is None:
            operation = data.pose_writes.submit(binding, matrices, stream)
            if not asynchronous:
                operation.wait()
        elif self._coalesce:
            # OVStage 1.0 requires distinct ordinals for repeated writes to the same cell.
            self._pending[data] = (matrices, stream)
            self._pending.move_to_end(data)
        else:
            self._write_pose(scene, data, matrices, stream, unique=False)

    def flush(self, scene: OvstageBackend) -> None:
        """Publish pending sensor poses before the stage commit."""
        if not self._pending:
            return
        pending = tuple(self._pending.items())
        if self._shared_paths:
            self._begin_ordinal(scene)
            # For overlapping captures, the latest update owns each shared prim.
            pending = pending[::-1]
        for data, (matrices, stream) in pending:
            if not self._write_pose(scene, data, matrices, stream, unique=self._shared_paths):
                # All rows were superseded. No native write will wait for this conversion.
                self._warp.synchronize_stream(stream)
            del self._pending[data]

    def discard(self, data: SensorRenderData) -> None:
        """Wait for a discarded pose's conversion before releasing its pose buffers."""
        pending = self._pending.pop(data, None)
        if pending is not None:
            self._warp.synchronize_stream(pending[1])

    def _begin_ordinal(self, scene: OvstageBackend) -> None:
        if scene.stage is not self._stage:
            self._stage = scene.stage
            self._known_paths.clear()
            self._shared_paths = False
            self._ordinal = -1
        if scene.ordinal != self._ordinal:
            self._ordinal = scene.ordinal
            self._written.clear()

    def _write_pose(
        self,
        scene: OvstageBackend,
        data: SensorRenderData,
        matrices: wp.array,
        stream: wp.Stream,
        *,
        unique: bool,
    ) -> bool:
        return self._write_attribute(
            scene,
            data,
            "omni:xform",
            self._stage_support.xform_tensor_from_warp(matrices),
            unique=unique,
            semantic=self._matrix_semantic,
            cuda_stream=stream.cuda_stream or 1,
        )

    def _write_attribute(
        self,
        scene: OvstageBackend,
        data: SensorRenderData,
        attribute: str,
        tensors: np.ndarray | ovstage.DLTensor,
        *,
        unique: bool = True,
        **options,
    ) -> bool:
        written = None
        if self._coalesce and unique:
            paths = data.prim_paths
            written = self._written.setdefault(attribute, set())
            new_paths: set[str] = set()
            mask = [0] * ((len(paths) + 63) // 64)
            for row, path in enumerate(paths):
                if path not in written and path not in new_paths:
                    new_paths.add(path)
                    mask[row // 64] |= 1 << (row % 64)
            if not new_paths:
                return False
            if len(new_paths) != len(paths):
                options.update(mask=mask, count=len(paths))
        scene.stage.write_attribute(
            data.xform_binding, attribute, ordinal=scene.ordinal, tensors=tensors, is_array=False, **options
        ).wait()
        if written is not None:
            written.update(new_paths)
        return True


@contextmanager
def ovrtx_1_0_renderer_config(cfg: OVRTXBackendCfg, active_cuda_gpus: str | None) -> Iterator[RendererConfig | None]:
    """Initialize process-wide OVRTX 1.0 settings while the caller creates a renderer.

    The renderer retains the runtime after the startup reference is released. Global
    settings are released when the last renderer is destroyed.

    Args:
        cfg: Configuration of the backend creating the renderer.
        active_cuda_gpus: Simulation CUDA ordinal as a string, or None for OVRTX's default.

    Yields:
        Per-renderer configuration for the initialized runtime, or None for the combined configuration API.
    """
    if not requires_ovstage():
        yield None
        return

    from ovrtx import GlobalConfig, RendererConfig, TextureStreamingMode, initialize, shutdown

    native_cfg = RendererConfig(motion_bvh=cfg.motion_bvh, suppress_deprecation_warnings=True)
    initialize(
        GlobalConfig(
            active_cuda_gpus=active_cuda_gpus,
            log_file_path=cfg.log_file_path,
            log_level=cfg.log_level,
            read_gpu_transforms=cfg.read_gpu_transforms,
            keep_system_alive=False,
            texture_streaming_mode=TextureStreamingMode.SYNCHRONOUS,
            enable_minimal=True,
            enable_realtimepathtracing=not cfg._minimal_only,
            enable_pathtracing=not cfg._minimal_only,
        )
    )
    try:
        yield native_cfg
    finally:
        shutdown()


def validate_ovrtx_stage_route(*, use_ovstage: bool, share_ovstage: bool = False) -> None:
    """Reject scene ownership modes that OVRTX 1.0 cannot use."""
    if requires_ovstage() and (share_ovstage or not use_ovstage):
        raise ValueError(
            "OVRTX 1.0 requires an independent OVStage. "
            "Set ISAAC_LAB_OVRTX_USE_OVSTAGE to 1 or leave it unset, and unset ISAAC_LAB_SHARE_OVSTAGE."
        )


@cache
def validate_ovrtx_installation() -> None:
    """Reject incompatible OV wheel versions before creating native resources."""
    if OVRTX_VERSION is None:
        return
    if requires_ovstage():
        require_1_0("ovrtx")
        require_1_0("ovstage")
        dependencies = {"ovfoundation", "ovstage"}
        if installed_version("ovstage-usd") is not None:
            dependencies.add("ovstage-usd")
        check_wheel_requirements("ovrtx", dependencies)
        usd_population()
        return
    stage_version = installed_version("ovstage")
    if stage_version is not None and stage_version.major >= 1:
        raise RuntimeError(
            f"ovrtx {OVRTX_VERSION} is incompatible with ovstage {stage_version}. "
            "Install matching OV 1.0 wheels or restore the pinned environment."
        )
