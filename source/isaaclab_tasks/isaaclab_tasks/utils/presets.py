# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from typing import ClassVar

from isaaclab_newton.renderers import NewtonOptixRendererCfg, NewtonWarpRendererCfg
from isaaclab_ov.renderers import OVRTXRendererCfg
from isaaclab_visualizers.isaac_sim import IsaacSimBackendCfg
from isaaclab_visualizers.newton import NewtonGLBackendCfg
from isaaclab_visualizers.rerun import RerunBackendCfg
from isaaclab_visualizers.viser import ViserBackendCfg

from isaaclab.utils import configclass
from isaaclab.visualizers.visualizer_cfg import (
    VisualizerBackendCfg,
)

from .hydra import PresetCfg


@configclass
class MultiBackendRendererCfg(PresetCfg):
    rtx: OVRTXRendererCfg = OVRTXRendererCfg()
    ovrtx: OVRTXRendererCfg = OVRTXRendererCfg()
    newton_warp: NewtonWarpRendererCfg = NewtonWarpRendererCfg()
    newton_optix: NewtonOptixRendererCfg = NewtonOptixRendererCfg()
    default: NewtonWarpRendererCfg = NewtonWarpRendererCfg()


VISUALIZER_PRESET_FIELDS = {"newton": "newton_gl"}
"""Visualizer names whose :class:`MultiBackendVisualizerCfg` field is spelled differently."""


@configclass
class MultiBackendVisualizerCfg(PresetCfg):
    """Built-in visualizers selected with ``visualizer=NAME``; no viewer opens by default."""

    isaac_sim: IsaacSimBackendCfg = IsaacSimBackendCfg()
    isaac_sim_browser: IsaacSimBackendCfg = IsaacSimBackendCfg(ui="browser")
    newton_gl: NewtonGLBackendCfg = NewtonGLBackendCfg()
    newton_rtx: NewtonGLBackendCfg = NewtonGLBackendCfg(initial_renderer="rtx")
    rerun: RerunBackendCfg = RerunBackendCfg()
    viser: ViserBackendCfg = ViserBackendCfg()
    none: list[VisualizerBackendCfg] = []
    default: list[VisualizerBackendCfg] = []

    # ``newton`` selects ``newton_gl`` only when chosen explicitly (``--viz`` or ``visualizer=``), not as an alias
    # here: a global ``physics=newton`` / ``presets=newton`` would otherwise match this field as well.
    _explicit_aliases: ClassVar[dict[str, str]] = VISUALIZER_PRESET_FIELDS
