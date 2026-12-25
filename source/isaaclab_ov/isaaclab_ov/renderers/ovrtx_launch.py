# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""OVRTX render mode selection and pre-stage schema registration."""

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

from isaaclab.renderers.rtx_renderer_cfg import RtxRenderMode, resolve_rtx_render_mode
from isaaclab.sensors.camera.camera_cfg import CameraCfg, render_data_types
from isaaclab.sensors.sensor_base_cfg import SensorBaseCfg

from .ovrtx_renderer_cfg import OVRTXBaseRendererCfg, OVRTXRendererCfg

minimal_only = ContextVar("ovrtx_minimal_only", default=False)
"""Startup request for the first engine constructed in this launch scope."""


def required_modes(configs: tuple[Any, ...]) -> set[str]:
    """Validate camera outputs and collect modes needed before native engine creation."""
    unbound = {id(cfg) for cfg in configs if isinstance(cfg, OVRTXBaseRendererCfg)}
    modes = set()
    if not unbound:
        return modes

    for sensor in configs:
        if not isinstance(sensor, SensorBaseCfg):
            continue
        if not isinstance(getattr(sensor, "renderer_cfg", None), OVRTXRendererCfg):
            continue
        if isinstance(sensor, CameraCfg):
            mode, _ = resolve_rtx_render_mode(sensor.render_settings, render_data_types(sensor))
            modes.add(mode)
            unbound.discard(id(sensor.renderer_cfg))
        else:
            modes.update(RtxRenderMode)
    # XR sessions and unbound renderers require every mode.
    return set(RtxRenderMode) if unbound else modes


@contextmanager
def start(configs: tuple[Any, ...]) -> Iterator[None]:
    """Register schemas before stage creation and scope engine startup to this launch."""
    modes = required_modes(configs)
    if modes:
        from .ovrtx_compat import validate_ovrtx_installation

        validate_ovrtx_installation()
        import ovrtx

        ovrtx.register_schema_paths()

    token = minimal_only.set(modes == {RtxRenderMode.MINIMAL})
    try:
        yield
    finally:
        minimal_only.reset(token)
