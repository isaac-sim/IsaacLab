# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Immutable description of a tiled sensor passed to render backends."""

from __future__ import annotations

from dataclasses import dataclass

from ..sensors.sensor_base_cfg import SensorBaseCfg


@dataclass(frozen=True)
class SensorRenderSpec:
    """Stable inputs for :meth:`~isaaclab.renderers.base_renderer.BaseRenderer.create_render_data`.

    Passing this description keeps render data independent of the live sensor instance.

    Args:
        cfg: Configuration of the sensor whose render resources are being registered.
        device: Torch device string (e.g. ``"cuda:0"``) used by GPU annotators and Warp.
        num_instances: Number of tiled sensor instances (environments).
        prim_paths: Absolute paths of the authored sensor prims. When the renderer
            clones environments internally, this may contain only the source sensor path.
            The renderer resolves its logical per-environment paths during registration.
        view_count: Number of logical sensor instances in the sensor view.
    """

    cfg: SensorBaseCfg
    device: str
    num_instances: int
    prim_paths: tuple[str, ...]
    view_count: int
