# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Shared RTX render modes and camera configuration operations."""

from __future__ import annotations

from dataclasses import fields
from enum import IntEnum, StrEnum
from typing import Any

from ..utils import configclass
from .renderer_cfg import RenderSettingsCfg


class RtxRenderMode(StrEnum):
    """Per-render-product RTX execution modes shared by Isaac RTX and OVRTX."""

    REAL_TIME_PATH_TRACING = "RealTimePathTracing"
    """Render with real-time path tracing."""

    MINIMAL = "Minimal"
    """Render with simplified material evaluation and color rendering enabled."""


class RtxMinimalShadingMode(IntEnum):
    """Material evaluation modes for the RTX Minimal renderer.

    Values match the native RTX settings. Use enum members in Python configuration;
    serialized configurations retain their numeric values.
    """

    CONSTANT_DIFFUSE = 1
    """Shade every surface with one constant diffuse color."""

    DIFFUSE_MDL = 2
    """Evaluate textured diffuse MDL materials."""

    FULL_MDL = 3
    """Evaluate diffuse, glossy, and emissive MDL materials."""


@configclass
class RtxRenderSettingsCfg(RenderSettingsCfg):
    """Per-camera RTX overrides. Unset fields retain the renderer defaults."""

    render_mode: RtxRenderMode | None = None
    """Select path tracing for color and Minimal for data-only outputs by default."""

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
        if self.render_mode is not None and not isinstance(self.render_mode, RtxRenderMode):
            raise ValueError("render_mode must be a RtxRenderMode member.")
        if self.shading_mode is not None and not isinstance(self.shading_mode, RtxMinimalShadingMode):
            raise ValueError("shading_mode must be a RtxMinimalShadingMode member.")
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


def decode_render_settings(settings, current=None):
    """Restore serialized RtxRenderSettingsCfg fields and their enum values."""
    if not isinstance(settings, dict):
        return settings
    values = dict(settings)
    # Temporary compatibility for cameras and Newton viewers using {USD name: (type, value)}.
    # Remove this block and the dataclasses.fields import in Isaac Lab 3.3.
    if values.keys().isdisjoint(field.name for field in fields(RtxRenderSettingsCfg)):
        attributes, values = values, {}
        for name in RTX_ATTRIBUTES.keys() & attributes.keys():
            field, usd_type = RTX_ATTRIBUTES[name]
            setting = attributes.pop(name)
            if not isinstance(setting, (tuple, list)) or len(setting) != 2 or setting[0] != usd_type:
                raise ValueError(f"Camera render setting {name!r} requires USD type '{usd_type}' and a value.")
            values[field] = setting[1]
        values["attributes"] = attributes

    if values.get("render_mode") is not None:
        values["render_mode"] = RtxRenderMode(values["render_mode"])
    if values.get("shading_mode") is not None:
        level = values["shading_mode"]
        if not isinstance(level, int) or isinstance(level, bool):
            raise ValueError("Minimal shading mode requires an integer.")
        values["shading_mode"] = RtxMinimalShadingMode(level)
    return current.replace(**values) if current is not None else RtxRenderSettingsCfg(**values)


SIMPLE_SHADING_MODES = {
    "simple_shading_constant_diffuse": RtxMinimalShadingMode.CONSTANT_DIFFUSE,
    "simple_shading_diffuse_mdl": RtxMinimalShadingMode.DIFFUSE_MDL,
    "simple_shading_full_mdl": RtxMinimalShadingMode.FULL_MDL,
}
"""Public simple-shading output names and their RTX Minimal shading modes."""


def resolve_rtx_render_mode(
    render_settings: RenderSettingsCfg | None,
    data_types: list[str],
) -> tuple[str, int]:
    """Resolve per-product RTX settings, including simple-shading output shortcuts.

    A ``simple_shading_*`` output overrides both configured settings with Minimal rendering
    and its matching shading mode. Without an explicit mode, color keeps path-traced lighting
    and data-only products use Minimal with color shading disabled.

    Args:
        render_settings: Per-camera overrides.
        data_types: Requested camera output names, including implicit ISP inputs.

    Returns:
        Effective render mode and native integer shading level to author on the render product.

    Raises:
        ValueError: If a setting is invalid, different shading outputs are requested, or the
            effective mode cannot produce a requested output.
    """
    color = {"rgb", "rgba", "rgb_hdr"}.intersection(data_types)
    render_mode = RtxRenderMode.REAL_TIME_PATH_TRACING if color else RtxRenderMode.MINIMAL
    # Native mode 0 writes data buffers without shading LdrColor.
    minimal_shading_mode = RtxMinimalShadingMode.FULL_MDL if color else 0
    if isinstance(render_settings, RtxRenderSettingsCfg):
        render_mode = render_settings.render_mode or render_mode
        minimal_shading_mode = render_settings.shading_mode or minimal_shading_mode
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
    return render_mode.value, int(minimal_shading_mode)
