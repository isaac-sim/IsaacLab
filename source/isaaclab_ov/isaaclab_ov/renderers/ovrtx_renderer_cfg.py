# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Configuration for OVRTX Renderer."""

from __future__ import annotations

import os
import tempfile
import warnings
from dataclasses import MISSING, field
from enum import IntEnum, StrEnum
from typing import TYPE_CHECKING, Any, ClassVar, Literal

from isaaclab.renderers import RenderBufferKind
from isaaclab.renderers.renderer_cfg import RendererCfg, RenderSettingsCfg
from isaaclab.sim import BackendCfg
from isaaclab.utils import configclass

if TYPE_CHECKING:
    from .ovrtx_backend import OVRTXBackend
    from .ovrtx_renderer import OVRTXRenderer


DEFAULT_LOG_FILE_PATH = os.getenv("ISAACLAB_OVRTX_LOG_FILE", os.path.join(tempfile.gettempdir(), "ovrtx_renderer.log"))


class RtxRenderMode(StrEnum):
    """Execution modes for an OVRTX render product."""

    REAL_TIME_PATH_TRACING = "RealTimePathTracing"
    """Render with real-time path tracing."""

    MINIMAL = "Minimal"
    """Render with simplified material evaluation and color rendering enabled."""


class RtxMinimalShadingMode(IntEnum):
    """Material evaluation modes with the native RTX Minimal values."""

    CONSTANT_DIFFUSE = 1
    """Shade every surface with one constant diffuse color."""

    DIFFUSE_MDL = 2
    """Evaluate textured diffuse MDL materials."""

    FULL_MDL = 3
    """Evaluate diffuse, glossy, and emissive MDL materials."""


@configclass
class RtxRenderSettingsCfg(RenderSettingsCfg):
    """Per-camera RTX overrides. Requested outputs determine the mode unless explicitly set."""

    render_mode: RtxRenderMode | None = None
    """Color defaults to path tracing. Data-only and simple-shading outputs select Minimal."""

    shading_mode: RtxMinimalShadingMode | None = None
    """Material evaluation for Minimal color rendering. Defaults to full MDL."""

    constant_color: tuple[float, float, float] | None = None
    """Linear RGB color for constant diffuse shading."""

    quality: int | None = None
    """Path tracer quality. Zero disables convergence."""

    samples_per_pixel: int | None = None
    """Path tracing samples per pixel."""

    enable_reflections: bool | None = None
    """Whether to render reflections."""

    max_reflection_bounces: int | None = None
    """Maximum number of reflection bounces."""

    attributes: dict[str, tuple[str, Any]] = dict()
    """Additional USD product attributes without a typed field."""

    def validate_config(self) -> None:
        """Reject invalid settings and duplicate ownership of typed attributes."""
        if self.render_mode is not None:
            RtxRenderMode(self.render_mode)
        if self.shading_mode is not None:
            if not isinstance(self.shading_mode, int) or isinstance(self.shading_mode, bool):
                raise ValueError("Minimal shading mode requires an integer.")
            RtxMinimalShadingMode(self.shading_mode)
        if self.samples_per_pixel is not None and (
            type(self.samples_per_pixel) is not int or self.samples_per_pixel < 1
        ):
            raise ValueError("samples_per_pixel must be positive.")
        for name, setting in self.attributes.items():
            if name in RTX_ATTRIBUTES:
                raise ValueError(f"Use {RTX_ATTRIBUTES[name][0]} for {name}.")
            if not (isinstance(setting, (tuple, list)) and len(setting) == 2 and isinstance(setting[0], str)):
                raise ValueError(f"Camera render setting {name!r} requires a USD type and value pair.")


# OVRTX uses this mapping to author typed settings on USD render products.
RTX_ATTRIBUTES = {
    "omni:rtx:rendermode": ("render_mode", "Token"),
    "omni:rtx:minimal:mode": ("shading_mode", "Int"),
    "omni:rtx:minimal:constantColor": ("constant_color", "Color3f"),
    "omni:rtx:quality": ("quality", "Int"),
    "omni:rtx:rtpt:spp": ("samples_per_pixel", "Int"),
    "omni:rtx:rt:reflections:enabled": ("enable_reflections", "Bool"),
    "omni:rtx:rt:reflections:maxBounces": ("max_reflection_bounces", "Int"),
}


def decode_render_settings(settings: RenderSettingsCfg | dict | None) -> RtxRenderSettingsCfg:
    """Translate legacy USD pairs for cameras and viewers. Remove in Isaac Lab 3.3."""
    if isinstance(settings, RtxRenderSettingsCfg):
        return settings
    if not isinstance(settings, dict):
        return RtxRenderSettingsCfg()
    warnings.warn(
        "Use RtxRenderSettingsCfg instead of a USD dictionary before Isaac Lab 3.3.", DeprecationWarning, stacklevel=2
    )
    values, attributes = {}, dict(settings)
    for name in RTX_ATTRIBUTES.keys() & attributes.keys():
        field, usd_type = RTX_ATTRIBUTES[name]
        setting = attributes.pop(name)
        if not isinstance(setting, (tuple, list)) or len(setting) != 2 or setting[0] != usd_type:
            raise ValueError(f"Camera render setting {name!r} requires USD type '{usd_type}' and a value.")
        values[field] = setting[1]
    cfg = RtxRenderSettingsCfg(**values, attributes=attributes)
    cfg.validate_config()
    return cfg


SIMPLE_SHADING_MODES = {
    "simple_shading_constant_diffuse": RtxMinimalShadingMode.CONSTANT_DIFFUSE,
    "simple_shading_diffuse_mdl": RtxMinimalShadingMode.DIFFUSE_MDL,
    "simple_shading_full_mdl": RtxMinimalShadingMode.FULL_MDL,
}
"""Public simple-shading output names and their RTX Minimal shading modes."""


def resolve_rtx_render_mode(render_settings: RtxRenderSettingsCfg, data_types: list[str]) -> tuple[str, int]:
    """Return the native mode and shading level for one product, including implicit ISP inputs.

    Simple-shading outputs override both settings. Reject conflicting shading levels and HDR in Minimal.
    """
    color = {"rgb", "rgba", "rgb_hdr"}.intersection(data_types)
    render_mode = render_settings.render_mode or (
        RtxRenderMode.REAL_TIME_PATH_TRACING if color else RtxRenderMode.MINIMAL
    )
    # Native mode 0 writes data buffers without shading LdrColor.
    minimal_shading_mode = render_settings.shading_mode or (RtxMinimalShadingMode.FULL_MDL if color else 0)
    requested = SIMPLE_SHADING_MODES.keys() & data_types
    if len(requested) > 1:
        raise ValueError("A render product supports at most one simple shading level; use separate cameras.")
    if requested:
        render_mode = RtxRenderMode.MINIMAL
        minimal_shading_mode = SIMPLE_SHADING_MODES[requested.pop()]
    if render_mode == RtxRenderMode.MINIMAL and "rgb_hdr" in data_types:
        raise ValueError(
            "RTX Minimal does not support 'rgb_hdr' or ISP, which requires HDR. "
            "Remove the HDR output and isp_cfg, or use real-time path tracing without simple_shading_* outputs."
        )
    return RtxRenderMode(render_mode).value, int(minimal_shading_mode)


@configclass
class OVRTXBackendCfg(BackendCfg):
    """Native engine settings and the configuration identifying its scene resource."""

    class_type: type[OVRTXBackend] | str = "{DIR}.ovrtx_backend:OVRTXBackend"
    scene_key: OVRTXBaseRendererCfg | None = field(default=None, metadata={"copy": False})
    """None shares the simulation scene; standalone renderers retain their own scene policy."""
    log_file_path: str = DEFAULT_LOG_FILE_PATH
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
    minimal_only: bool = False
    """Whether native startup enables only RTX Minimal. Resolved from the complete launch configuration."""


@configclass
class OVRTXBaseRendererCfg(RendererCfg):
    """Shared settings for renderers using the OVRTX native library."""

    active_cuda_gpus: ClassVar[tuple[int, ...] | None] = None
    """The simulation device owns rendering unless a renderer supports a separate selection."""

    # FIXME: revert once OVRTX stops warning on every cloned attribute without data.
    log_level: str = "error"
    """OVRTX carb log level: "verbose", "info", "warn", "error"."""

    log_file_path: str = DEFAULT_LOG_FILE_PATH
    """Path for the OVRTX log. Defaults to ``ISAACLAB_OVRTX_LOG_FILE`` or ``<system temp>/ovrtx_renderer.log``."""


@configclass
class OVRTXRendererCfg(OVRTXBaseRendererCfg):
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

    cloning_contexts: tuple[type | str, ...] = ("isaaclab_ov.cloner:OvrtxReplicateContext",)
    """Request native OVRTX copies; clone preparation may select a shared OVStage instead."""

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

    render_settings_type: ClassVar[type[RenderSettingsCfg]] = RtxRenderSettingsCfg
    supported_outputs: ClassVar[tuple[RenderBufferKind, ...]] = (
        RenderBufferKind.RGBA,
        RenderBufferKind.RGB,
        RenderBufferKind.RGB_HDR,
        RenderBufferKind.ALBEDO,
        RenderBufferKind.SIMPLE_SHADING_CONSTANT_DIFFUSE,
        RenderBufferKind.SIMPLE_SHADING_DIFFUSE_MDL,
        RenderBufferKind.SIMPLE_SHADING_FULL_MDL,
        RenderBufferKind.SEMANTIC_SEGMENTATION,
        RenderBufferKind.INSTANCE_SEGMENTATION,
        RenderBufferKind.DEPTH,
        RenderBufferKind.DISTANCE_TO_IMAGE_PLANE,
        RenderBufferKind.DISTANCE_TO_CAMERA,
        RenderBufferKind.NORMALS,
        RenderBufferKind.MOTION_VECTORS,
    )

    def validate_config(self) -> None:
        """Check that each color of :attr:`semantic_segmentation_mapping` has four integer channels in [0, 255]."""
        for label, color in self.semantic_segmentation_mapping.items():
            if len(color) != 4 or any(type(channel) is not int or not 0 <= channel <= 255 for channel in color):
                raise ValueError(f"Semantic color for {label!r} must have four integer channels in [0, 255].")
