# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Velocity command that also gives the heading its yaw rate integrates to."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

import isaaclab.utils.math as math_utils
from isaaclab.envs.mdp import UniformVelocityCommand, UniformVelocityCommandCfg
from isaaclab.utils import configclass

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv


class UniformVelocityYawCommand(UniformVelocityCommand):
    """Base velocity command with a heading target that follows the commanded yaw rate.

    The heading target starts at the robot's heading when the command is resampled and turns with the commanded
    yaw rate. It restarts from the robot's heading when the two are more than 90 degrees apart.
    """

    def __init__(self, cfg: UniformVelocityYawCommandCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        self.heading_target = torch.zeros((self.num_envs, 4), device=self.device)
        self.heading_target[:, 3] = 1.0

    @property
    def command(self) -> torch.Tensor:
        """The velocity command in the base frame and the heading target as a world-frame quaternion (x, y, z, w).

        Shape is (num_envs, 7): linear velocity along X and Y [m/s], yaw rate [rad/s] and the quaternion.
        """
        return torch.cat([self.vel_command_b, self.heading_target], dim=-1)

    def _resample_command(self, env_ids: Sequence[int]):
        r = torch.empty(self.vel_command_b[env_ids].shape[0], device=self.device)
        self.vel_command_b[env_ids, 0] = r.uniform_(*self.cfg.ranges.lin_vel_x)
        self.vel_command_b[env_ids, 1] = r.uniform_(*self.cfg.ranges.lin_vel_y)
        self.vel_command_b[env_ids, 2] = r.uniform_(*self.cfg.ranges.ang_vel_z)
        self.heading_target[env_ids] = math_utils.yaw_quat(self.robot.data.root_quat_w.torch[env_ids])
        self.is_standing_env[env_ids] = r.uniform_(0.0, 1.0) <= self.cfg.rel_standing_envs

    def _update_command(self):
        self.vel_command_b[self.is_standing_env] = 0.0
        heading = math_utils.yaw_quat(self.robot.data.root_quat_w.torch)
        restart = math_utils.quat_error_magnitude(heading, self.heading_target) > torch.pi / 2
        self.heading_target[restart] = heading[restart]
        zeros = torch.zeros(self.num_envs, device=self.device)
        turn = math_utils.quat_from_euler_xyz(zeros, zeros, self.vel_command_b[:, 2] * self._env.step_dt)
        self.heading_target[:] = math_utils.quat_unique(math_utils.quat_mul(turn, self.heading_target))


@configclass
class UniformVelocityYawCommandCfg(UniformVelocityCommandCfg):
    """Configuration of :class:`UniformVelocityYawCommand`. The heading settings of the parent are not used."""

    class_type: type = UniformVelocityYawCommand
