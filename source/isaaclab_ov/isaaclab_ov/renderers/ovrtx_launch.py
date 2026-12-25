# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Preflight checks and startup for the shared OVRTX engine."""

from collections.abc import Iterator, Sequence
from contextlib import AbstractContextManager, contextmanager
from typing import Any

from isaaclab.renderers.renderer_cfg import RendererCfg
from isaaclab.renderers.rtx_renderer_cfg import RtxRenderMode, resolve_rtx_render_mode
from isaaclab.sensors.camera.camera_cfg import CameraCfg, render_data_types
from isaaclab.sensors.sensor_base_cfg import SensorBaseCfg


def prepare_ovrtx(renderers: Sequence[RendererCfg], configs: tuple[Any, ...]) -> AbstractContextManager:
    """Check all RTX consumers before deciding which modes the shared engine needs.

    A lidar, an XR session, an unbound renderer or a non-Minimal camera requires all modes.
    Schema registration runs only when launch enters the returned context, before stage creation.
    """
    from .ovrtx_renderer_cfg import OVRTXRendererCfg

    modes = set()
    bound = []
    for sensor in configs:
        if isinstance(sensor, SensorBaseCfg) and isinstance(getattr(sensor, "renderer_cfg", None), OVRTXRendererCfg):
            bound.append(sensor.renderer_cfg)
            modes.add(
                resolve_rtx_render_mode(sensor.render_settings, render_data_types(sensor))[0]
                if isinstance(sensor, CameraCfg)
                else None
            )
    minimal_only = modes == {RtxRenderMode.MINIMAL} and all(renderer in bound for renderer in renderers)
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
