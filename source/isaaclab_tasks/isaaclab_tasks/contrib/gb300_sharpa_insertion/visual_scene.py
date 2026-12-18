# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Renderer-only scenery for the Sharpa RJ45 example."""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg
from isaaclab.utils.assets import ISAACLAB_NUCLEUS_DIR

from .workcell import (
    FLOOR_OFFSET_M,
    GB300_PRESENTATION_ROTATION_XYZW,
    GB300_PRESENTATION_TRANSLATION_E,
    GB300_SIMREADY_COMPOSED_BOUNDS_MAX_M,
    GB300_SIMREADY_COMPOSED_BOUNDS_MIN_M,
)

if TYPE_CHECKING:
    from pxr import Usd


def _spawn_visual_racks(
    prim_path: str,
    cfg: sim_utils.UsdFileCfg,
    translation: tuple[float, float, float] | None = None,
    orientation: tuple[float, float, float, float] | None = None,
    **kwargs,
) -> Usd.Prim:
    """Compose eight instanceable CAD references at the measured cabinet spacing [m]."""
    root = sim_utils.create_prim(prim_path, translation=translation, orientation=orientation)
    spacing = GB300_SIMREADY_COMPOSED_BOUNDS_MAX_M[1] - GB300_SIMREADY_COMPOSED_BOUNDS_MIN_M[1]
    # Offset the parents along local Y so the CAD references retain their authored rotation and lift.
    for index in range(8):
        rack_path = f"{prim_path}/Rack{index:02d}"
        sim_utils.create_prim(rack_path, translation=(0.0, index * spacing, 0.0))
        sim_utils.spawn_from_usd(f"{rack_path}/Asset", cfg).SetInstanceable(True)
    return root


VISUAL_ROOT = os.environ.get(
    "ISAACLAB_SHARPA_RJ45_VISUAL_ROOT", f"{ISAACLAB_NUCLEUS_DIR}/Environments/RizonSharpaRJ45"
).rstrip("/")
SWITCH_FRONT_USD = f"{VISUAL_ROOT}/Environments/GB300/switch_front_c0ddcdf9d4ef.usdc"
USD_ONLY = ("isaaclab.cloner:UsdReplicateContext",)

DATACENTER_CFG = AssetBaseCfg(
    prim_path="{ENV_REGEX_NS}/VisualScene",
    spawn=sim_utils.UsdFileCfg(usd_path=f"{VISUAL_ROOT}/Environments/Datacenter/datacenter.usdc"),
    cloning_contexts=USD_ONLY,
)
_x, _y, _z = GB300_PRESENTATION_TRANSLATION_E
RACKS_CFG = AssetBaseCfg(
    prim_path="{ENV_REGEX_NS}/VisualRacks",
    init_state=AssetBaseCfg.InitialStateCfg(pos=(_x, _y, _z + FLOOR_OFFSET_M), rot=GB300_PRESENTATION_ROTATION_XYZW),
    spawn=sim_utils.UsdFileCfg(usd_path=f"{VISUAL_ROOT}/Environments/GB300/external.usd", func=_spawn_visual_racks),
    cloning_contexts=USD_ONLY,
)
