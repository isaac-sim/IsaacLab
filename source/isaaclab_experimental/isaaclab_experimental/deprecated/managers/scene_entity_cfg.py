# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Experimental fork of :class:`isaaclab.managers.SceneEntityCfg`.

This adds Warp-only cached selections (e.g. a joint mask) while keeping compatibility
with the stable manager stack (which type-checks against the stable SceneEntityCfg).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import warp as wp

from isaaclab.assets import ArticulationCfg
from isaaclab.managers import resolve_scene_entity as resolve_members
from isaaclab.managers.scene_entity_cfg import SceneEntityCfg as _SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.scene import InteractiveScene


class SceneEntityCfg(_SceneEntityCfg):
    """Scene entity configuration with an optional Warp joint mask.

    Notes:
    - `joint_mask` is intended for Warp kernels only.
    """

    joint_mask: wp.array | None = None

    """Integer indices of selected joints — used for subset-sized gathers where a boolean mask
    cannot provide the mapping from output index k to joint index."""
    joint_ids_wp: wp.array | None = None

    """Integer indices of selected bodies — used for subset-sized body gathers."""
    body_ids_wp: wp.array | None = None


def resolve_scene_entity(cfg: SceneEntityCfg, scene: InteractiveScene) -> None:
    """Build Warp selectors from the same host IDs as stable manager terms."""
    # run the stable resolution first (fills joint_ids/body_ids from names/regex)
    resolve_members(cfg, scene)

    entity = scene[cfg.name]

    # -- Warp joint mask / ids for articulations
    if isinstance(entity.cfg, ArticulationCfg):
        ids = cfg.joint_ids
        selected = list(range(entity.num_joints)[ids]) if isinstance(ids, slice) else ids
        mask = [False] * entity.num_joints
        for idx in selected:
            mask[idx] = True
        cfg.joint_mask = wp.array(mask, dtype=wp.bool, device=scene.device)
        cfg.joint_ids_wp = wp.array(selected, dtype=wp.int32, device=scene.device)

    if hasattr(entity, "num_bodies"):
        ids = cfg.body_ids
        selected = list(range(entity.num_bodies)[ids]) if isinstance(ids, slice) else ids
        cfg.body_ids_wp = wp.array(selected, dtype=wp.int32, device=scene.device)
