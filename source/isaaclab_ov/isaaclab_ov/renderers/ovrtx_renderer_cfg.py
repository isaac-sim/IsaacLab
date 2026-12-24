# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Configuration for OVRTX Renderer."""

from __future__ import annotations

import os
import tempfile
from collections.abc import Callable, Iterator, Sequence
from contextlib import AbstractContextManager, contextmanager
from dataclasses import MISSING
from typing import TYPE_CHECKING, Any, ClassVar, Literal

import warp as wp

from isaaclab.renderers import RenderBufferKind, RenderBufferSpec
from isaaclab.renderers.renderer_cfg import RendererCfg
from isaaclab.renderers.rtx_renderer_cfg import (
    RtxMinimalShadingMode,
    RtxRenderMode,
    apply_minimal_shading_mode,
    apply_render_mode,
    resolve_rtx_render_mode,
)
from isaaclab.sensors.camera.camera_cfg import CameraCfg, render_data_types
from isaaclab.sensors.sensor_base_cfg import SensorBaseCfg
from isaaclab.sim import BackendCfg
from isaaclab.utils import configclass

if TYPE_CHECKING:
    from .ovrtx_renderer import OVRTXBackend, OVRTXRenderer


def prepare_ovrtx(renderers: Sequence[RendererCfg], configs: tuple[Any, ...]) -> AbstractContextManager:
    """Check all RTX consumers before deciding which modes the shared engine needs.

    A lidar, an XR session, an unbound renderer or a non-Minimal camera requires all modes.
    Schema registration runs only when launch enters the returned context, before stage creation.
    """
    sensors = [
        node
        for node in configs
        if isinstance(node, SensorBaseCfg) and isinstance(getattr(node, "renderer_cfg", None), OVRTXRendererCfg)
    ]
    camera_modes = {
        resolve_rtx_render_mode(sensor.render_settings, render_data_types(sensor))[0]
        for sensor in sensors
        if isinstance(sensor, CameraCfg)
    }
    minimal_only = (
        camera_modes == {RtxRenderMode.MINIMAL}
        and all(isinstance(sensor, CameraCfg) for sensor in sensors)
        and all(any(sensor.renderer_cfg == renderer for sensor in sensors) for renderer in renderers)
    )
    for renderer in renderers:
        if isinstance(renderer, OVRTXRendererCfg):
            renderer._minimal_only = minimal_only
    return _register_schemas()


@contextmanager
def _register_schemas() -> Iterator[None]:
    from .ovrtx_compat import validate_ovrtx_installation

    validate_ovrtx_installation()
    import ovrtx

    ovrtx.register_schema_paths()
    yield


@configclass
class OVRTXBackendCfg(BackendCfg):
    """Native engine settings and the configuration identifying its scene resource."""

    class_type: type[OVRTXBackend] | str = "{DIR}.ovrtx_renderer:OVRTXBackend"
    scene_key: OVRTXRendererCfg | None = None
    """None shares the simulation scene; standalone renderers retain their own scene policy."""
    log_file_path: str = os.path.join(tempfile.gettempdir(), "ovrtx_renderer.log")
    """Native renderer log destination."""
    # FIXME: revert once OVRTX stops warning on every cloned attribute without data.
    log_level: str = "error"
    """Native renderer log level."""
    log_to_terminal: bool = False
    """Whether the native renderer also prints its messages below fatal to the terminal."""
    use_ovstage: bool = MISSING
    """Whether the engine borrows a simulation-owned OVStage instead of using its internal stage."""
    read_gpu_transforms: bool = MISSING
    """Whether OVRTX reads its GPU transform cache, resolved before native construction."""
    device: str = MISSING
    """Normalized simulation device: ``cpu`` or ``cuda:<index>``."""
    motion_bvh: Literal["disable", "enable", "auto"] | None = None
    """Motion BVH mode passed to the native engine."""
    _minimal_only: bool = False
    """Whether native startup enables only RTX Minimal. Resolved from the complete launch configuration."""


@configclass
class OVRTXRendererCfg(RendererCfg):
    """Configuration for OVRTX Renderer.

    The OVRTX renderer uses the ovrtx library for high-fidelity RTX-based rendering.
    width, height, num_envs, and data_types are obtained from the
    :class:`~isaaclab.renderers.sensor_render_spec.SensorRenderSpec` when
    :meth:`~isaaclab.renderers.base_renderer.BaseRenderer.create_render_data` is called
    (same pattern as Isaac RTX).
    """

    class_type: type[OVRTXRenderer] | str = "{DIR}.ovrtx_renderer:OVRTXRenderer"
    """Renderer implementation class."""

    renderer_type: str = "ovrtx"
    """Type identifier for OVRTX renderer."""

    prepare_launch: ClassVar[Callable] = staticmethod(prepare_ovrtx)

    cloning_contexts: tuple[type | str, ...] = ("isaaclab_ov.cloner:OvrtxReplicateContext",)
    """Request native OVRTX copies; clone preparation may select a shared OVStage instead."""

    _minimal_only: bool = False
    """Derived at launch from all declared consumers; undeclared consumers retain all modes by default."""

    async_rendering: bool = False
    """Trade one capture of camera latency for pipelined rendering. Defaults to False (synchronous).

    Each camera returns its previous capture while rendering its next image. The first capture
    and the first capture after reset wait for a fresh image. Live pose and calibration fields
    stay current. ``camera.data.info[output_name]["capture"]`` carries the image's matching
    ``pos_w``, ``quat_w_world``, ``intrinsic_matrices``, and per-environment ``frame`` indices.
    The ovstage path does not support pipelining and renders synchronously.
    """

    temp_usd_dir: str | None = None
    """Directory for temporary USD debug dumps written during OVRTX stage preparation.

    When set, the renderer writes ``pre_ovrtx_renderer_stage.usda`` (raw stage before
    partition attributes and export trimming) and ``ovrtx_renderer_stage.usda`` (exported
    stage plus injected render products) under this directory. Must be writable.
    """

    # FIXME: revert once OVRTX stops warning on every cloned attribute without data.
    log_level: str = "error"
    """OVRTX carb log level: "verbose", "info", "warn", "error"."""

    log_file_path: str = os.path.join(tempfile.gettempdir(), "ovrtx_renderer.log")
    """Path for OVRTX log file. Defaults to ``<system temp>/ovrtx_renderer.log``."""

    log_to_terminal: bool = False
    """Whether OVRTX prints all its messages to the terminal. Defaults to False.

    By default, OVRTX prints only fatal messages to the terminal, and the log file at :attr:`log_file_path` keeps
    the messages at :attr:`log_level`. OVRTX reads this choice once per process, when its first renderer starts.
    """

    enable_shadows: bool = False
    """Whether lights cast shadows in RTX Minimal mode. Defaults to False.

    Shadow rays cost render time that rarely changes what a policy learns, so they are turned off
    and opted back into for visually faithful renders.

    This drives ``omni:rtx:minimal:castShadows`` for every output in explicit Minimal mode,
    including RGB. Path tracing always casts shadows and ignores this switch.
    """

    colorize_semantic_segmentation: bool = True
    """Whether to colorize semantic segmentation output. Defaults to True.

    If True, semantic IDs are mapped to RGBA colors and returned as a ``uint8`` 4-channel array.
    If False, raw semantic IDs are returned as an ``int32`` 1-channel array.

    Regardless of this setting, the semantic ID (or color) to label mapping is exposed via
    ``camera.data.info["semantic_segmentation"]["idToLabels"]``.
    """

    colorize_instance_segmentation: bool = True
    """Whether to colorize instance segmentation output. Defaults to True.

    If True, instance IDs are mapped to RGBA colors and returned as a ``uint8`` 4-channel array.
    If False, raw instance IDs are returned as an ``int32`` 1-channel array.

    Regardless of this setting, the instance ID (or color) to prim-path mapping is exposed via
    ``camera.data.info["instance_segmentation"]["idToLabels"]`` and the instance ID (or color) to
    semantic-label mapping via ``camera.data.info["instance_segmentation"]["idToSemantics"]``.
    """

    semantic_segmentation_mapping: dict[str, tuple[int, int, int, int]] = {}
    """RGBA colors for semantic labels such as ``{"class:robot": (61, 178, 255, 255)}``.

    Unspecified labels keep their generated colors. Applies to colorized semantic segmentation
    pixels and their ``idToLabels`` metadata, matching the Isaac RTX palette contract.
    """

    colorize_instance_id_segmentation: bool = True
    """Retained compatibility field; ignored by the OVRTX renderer. Defaults to True.

    OVRTX does not support ``instance_id_segmentation_fast``. Use
    :attr:`colorize_instance_segmentation` to control colorization of the supported instance segmentation output.
    """

    motion_bvh: Literal["disable", "enable", "auto"] | None = None
    """Motion BVH mode for non-visual sensor pipelines."""

    apply_render_mode: ClassVar[Callable[[CameraCfg, RtxRenderMode], None]] = staticmethod(apply_render_mode)
    apply_minimal_shading_mode: ClassVar[Callable[[CameraCfg, RtxMinimalShadingMode], None]] = staticmethod(
        apply_minimal_shading_mode
    )

    def validate_config(self) -> None:
        """Check that each color of :attr:`semantic_segmentation_mapping` has four integer channels in [0, 255]."""
        for label, color in self.semantic_segmentation_mapping.items():
            if len(color) != 4 or any(type(channel) is not int or not 0 <= channel <= 255 for channel in color):
                raise ValueError(f"Semantic color for {label!r} must have four integer channels in [0, 255].")

    def supported_output_types(self) -> dict[RenderBufferKind, RenderBufferSpec]:
        """Return the per-output layouts supported by the OVRTX renderer."""

        def segmentation_spec(colorize: bool) -> RenderBufferSpec:
            return RenderBufferSpec(4, wp.uint8) if colorize else RenderBufferSpec(1, wp.int32)

        return {
            RenderBufferKind.RGBA: RenderBufferSpec(4, wp.uint8),
            RenderBufferKind.RGB: RenderBufferSpec(3, wp.uint8),
            RenderBufferKind.RGB_HDR: RenderBufferSpec(3, wp.float32),
            RenderBufferKind.ALBEDO: RenderBufferSpec(4, wp.uint8),
            RenderBufferKind.SIMPLE_SHADING_CONSTANT_DIFFUSE: RenderBufferSpec(3, wp.uint8),
            RenderBufferKind.SIMPLE_SHADING_DIFFUSE_MDL: RenderBufferSpec(3, wp.uint8),
            RenderBufferKind.SIMPLE_SHADING_FULL_MDL: RenderBufferSpec(3, wp.uint8),
            RenderBufferKind.SEMANTIC_SEGMENTATION: segmentation_spec(self.colorize_semantic_segmentation),
            RenderBufferKind.INSTANCE_SEGMENTATION: segmentation_spec(self.colorize_instance_segmentation),
            RenderBufferKind.DEPTH: RenderBufferSpec(1, wp.float32),
            RenderBufferKind.DISTANCE_TO_IMAGE_PLANE: RenderBufferSpec(1, wp.float32),
            RenderBufferKind.DISTANCE_TO_CAMERA: RenderBufferSpec(1, wp.float32),
            RenderBufferKind.NORMALS: RenderBufferSpec(3, wp.float32),
            RenderBufferKind.MOTION_VECTORS: RenderBufferSpec(2, wp.float32),
        }
