# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Rewards of the MicroDuck active-vision tasks. None of them says where to look."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

from isaaclab.managers import ManagerTermBase

from .events import scene_objects, target_distance

if TYPE_CHECKING:
    from isaaclab.assets import Articulation
    from isaaclab.envs import ManagerBasedRLEnv
    from isaaclab.managers import RewardTermCfg


def ended_by(env: ManagerBasedRLEnv, term_name: str) -> torch.Tensor:
    """One per episode that the termination term ended this step: the reward weight is the whole payment."""
    return env.termination_manager.get_term(term_name).float() / env.step_dt


def approach_target_speed(env: ManagerBasedRLEnv, robot_name: str = "robot") -> torch.Tensor:
    """The robot's speed towards the target [m/s]; integrated over time it is the distance closed on a target
    that stands still."""
    robot: Articulation = env.scene[robot_name]
    offset = scene_objects(env).positions[:, 0, :2] - robot.data.root_pos_w.torch[:, :2]
    direction = offset / offset.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    return (robot.data.root_lin_vel_w.torch[:, :2] * direction).sum(dim=-1)


class NearerThanBefore(ManagerTermBase):
    """Pays for coming nearer to the target than at any time before in the episode [m/s].

    Integrated over an episode it is the distance by which the robot's nearest approach beat its start, so it is never
    negative and never more than the distance the episode started with. With a target that moves, the two simpler
    measures of progress both pay for the wrong thing: the robot's speed towards the target pays without end for
    following a target it never catches, and the rate at which the distance shrinks charges the robot for the
    target's own flight, which ending the episode on another object would stop.
    """

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self.nearest = torch.full((env.num_envs,), math.inf, device=env.device)
        """The least distance to the target so far in each episode [m]; infinite until its first step."""

    def reset(self, env_ids=None) -> None:
        self.nearest[slice(None) if env_ids is None else env_ids] = math.inf

    def __call__(self, env: ManagerBasedRLEnv) -> torch.Tensor:
        distance = target_distance(env)
        gained = torch.where(self.nearest.isfinite(), (self.nearest - distance).clamp(min=0.0), 0.0)
        self.nearest = torch.minimum(self.nearest, distance)
        return gained / env.step_dt
