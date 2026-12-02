# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Startup render modes shared by the Isaac Lab engines that own a native OVRTX renderer.

Kept apart from ``ovrtx_renderer`` so the OVXR engine does not import the OVRTX renderer's implementation.
"""

from __future__ import annotations

import contextlib
import dataclasses
from collections.abc import Iterator
from typing import TYPE_CHECKING

from ovrtx import Renderer, RendererConfig

from .ovrtx_renderer_cfg import OVRTXBackendCfg

if TYPE_CHECKING:
    from isaaclab.sim import SimulationContext

_retained_native_cfg: RendererConfig | None = None
"""Last native renderer an Isaac Lab engine started; ``keep_system_alive`` retains its modes after it closes."""

_RENDER_MODE_OPTIONS = ("enable_minimal", "enable_realtimepathtracing", "enable_pathtracing")


@contextlib.contextmanager
def startup_render_modes(native_cfg: RendererConfig, sim: SimulationContext | None) -> Iterator[None]:
    """Release retained native resources that started with other modes, then record ``native_cfg`` on success.

    Every Isaac Lab engine must redirect its shader cache and create its native renderer within this context.

    Args:
        native_cfg: Configuration of the native renderer created within the context.
        sim: Simulation whose backend registry owns the Isaac Lab OVRTX engines, or None without a simulation.

    Raises:
        ValueError: If OVRTX engines of the simulation still use the retained modes.
    """
    global _retained_native_cfg
    retained = _retained_native_cfg
    if retained is not None and any(
        getattr(retained, option) != getattr(native_cfg, option) for option in _RENDER_MODE_OPTIONS
    ):
        if sim is not None and sim.get_backends(OVRTXBackendCfg):
            raise ValueError(
                "OVRTX keeps its startup render modes while any OVRTX engine exists. Declare every OVRTX camera,"
                " lidar, and OVXR renderer in the configuration passed to launch_simulation()."
            )
        # A renderer that omits the modes inherits them, and without keep-alive its destruction releases them.
        release_cfg = dataclasses.replace(retained, keep_system_alive=False, **dict.fromkeys(_RENDER_MODE_OPTIONS))
        Renderer(release_cfg).destroy()
        _retained_native_cfg = None
    yield
    _retained_native_cfg = native_cfg
