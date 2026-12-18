# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Termination terms of the G1 environments on MPM sand."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.managers import ManagerTermBase, SceneEntityCfg, TerminationTermCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def root_height_above_feet_below_minimum(
    env: ManagerBasedRLEnv, minimum_height: float, asset_cfg: SceneEntityCfg
) -> torch.Tensor:
    """Terminate when the root is less than ``minimum_height`` [m] above the lowest of the selected bodies."""
    asset = env.scene[asset_cfg.name]
    lowest_foot = asset.data.body_pos_w.torch[:, asset_cfg.body_ids, 2].min(dim=1).values
    return asset.data.root_pos_w.torch[:, 2] - lowest_foot < minimum_height


def root_state_not_finite(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Terminate when the root state holds a value that is not finite.

    Other terminations compare against a limit, which is false for NaN, so they do not end such an episode.
    """
    return ~torch.isfinite(env.scene[asset_cfg.name].data.root_state_w.torch).all(dim=-1)


def root_outside_box(
    env: ManagerBasedRLEnv, half_extent: tuple[float, float], asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """Terminate when the asset's root leaves a box around the origin of its environment.

    Args:
        env: The environment.
        half_extent: Half the size of the box along X and Y [m].
        asset_cfg: The asset whose root is checked.

    Returns:
        Which environments have their asset's root outside the box, shape ``(num_envs,)``.
    """
    asset = env.scene[asset_cfg.name]
    offset = asset.data.root_pos_w.torch[:, :2] - env.scene.env_origins[:, :2]
    return (offset.abs() > torch.tensor(half_extent, device=env.device)).any(dim=1)


class extreme_joint_position_action(ManagerTermBase):
    """Terminate when a joint position target is far beyond the joint's limits.

    A target beyond a limit by more than ``torque_fraction * effort_limit / stiffness`` ends the episode: with
    the joint at that limit, the position drive would ask for ``torque_fraction`` times the effort limit.
    The action term must set a target for every joint of the asset, in the asset's joint order.
    """

    def __init__(self, cfg: TerminationTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        asset = env.scene[cfg.params["asset_cfg"].name]
        self._action_term = env.action_manager.get_term(cfg.params["action_name"])
        margin = cfg.params["torque_fraction"] * asset.data.joint_effort_limits.torch / asset.data.joint_stiffness.torch
        limits = asset.data.joint_pos_limits.torch
        self._lower = limits[..., 0] - margin
        self._upper = limits[..., 1] + margin

    def __call__(
        self, env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg, action_name: str, torque_fraction: float
    ) -> torch.Tensor:
        target = self._action_term.processed_actions
        return ((target < self._lower) | (target > self._upper)).any(dim=1)
