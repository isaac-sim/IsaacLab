# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Startup render modes shared by the Isaac Lab engines that own a native OVRTX renderer.

Kept apart from ``ovrtx_renderer`` so the OVXR session's engine, which does not depend on the OVRTX
renderer's implementation, starts its native renderer through the same release and record steps.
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
"""Configuration of the last native renderer that an Isaac Lab engine started in this process.

Its startup render modes stay fixed while any native renderer exists or ``keep_system_alive`` retains the
shared graphics resources after the last one is destroyed.
"""

_RENDER_MODE_OPTIONS = ("enable_minimal", "enable_realtimepathtracing", "enable_pathtracing")
"""Native options that select the render modes OVRTX makes available while its shared graphics resources exist."""


@contextlib.contextmanager
def startup_render_modes(native_cfg: RendererConfig, sim: SimulationContext | None) -> Iterator[None]:
    """Prepare the startup render modes of a native renderer that an engine creates within this context.

    Retained shared graphics resources that started with other modes are released before the context runs, and
    ``native_cfg`` is recorded after it succeeds. Every Isaac Lab engine, including the OVXR session's, must create
    its native renderer and redirect its shader cache within this context, so the next engine can compare modes.

    Args:
        native_cfg: Configuration of the native renderer created within the context.
        sim: Simulation whose backend registry owns the Isaac Lab OVRTX engines, or None without a simulation.

    Raises:
        ValueError: If OVRTX engines of the simulation still use the shared graphics resources.
    """
    global _retained_native_cfg
    retained = _retained_native_cfg
    if retained is not None and any(
        getattr(retained, option) != getattr(native_cfg, option) for option in _RENDER_MODE_OPTIONS
    ):
        if sim is not None and sim.get_backends(OVRTXBackendCfg):
            raise ValueError(
                "OVRTX keeps its startup render modes while any OVRTX engine exists, and this simulation's engines"
                " started with different modes. Declare every OVRTX camera, lidar, and OVXR renderer in the"
                " configuration passed to launch_simulation(), or close simulations that use OVRTX before starting"
                " one that needs other modes."
            )
        # Omitting the mode options inherits the retained modes; disabling keep-alive drops the retention, so
        # destroying this renderer releases the shared graphics resources.
        release_cfg = dataclasses.replace(retained, keep_system_alive=False, **dict.fromkeys(_RENDER_MODE_OPTIONS))
        Renderer(release_cfg).destroy()
        _retained_native_cfg = None
    yield
    _retained_native_cfg = native_cfg
