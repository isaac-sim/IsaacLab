# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Metric terms, the MDP2 counterparts of the metrics of MDP1's commands and success rates.

Each is a quantity that the environment logs at the end of every episode with ``Quantity(record=...)``, such as
``record="Metrics/success_rate"``.
"""

from __future__ import annotations

import torch
import warp as wp

from isaaclab.utils import math as math_utils

from ..terms import State, Term


@wp.func
def _survival(world: int, time_out: wp.array(dtype=wp.bool)) -> float:
    return float(time_out[world])


survival = Term(torch=lambda time_out: time_out.float(), warp=_survival)
"""One for worlds whose episode reached its time limit this step, bound to ``mdp2.time_out``."""


@wp.func
def _episode_mean(
    world: int, value: wp.array(dtype=float), total: wp.array(dtype=float), count: wp.array(dtype=float)
) -> float:
    total[world] = total[world] + value[world]
    count[world] = count[world] + 1.0
    return total[world] / count[world]


def _episode_mean_torch(value: torch.Tensor, total: torch.Tensor, count: torch.Tensor) -> torch.Tensor:
    total.add_(value)
    count.add_(1.0)
    return total / count


episode_mean = Term(torch=_episode_mean_torch, warp=_episode_mean, state={"total": State(), "count": State()})
"""Mean of ``value`` over the steps of the episode so far, which is its mean over the episode at its end."""


@wp.func
def _lin_vel_xy_command_error(
    world: int,
    command: wp.array2d(dtype=float),
    root_link_pose_w: wp.array(dtype=wp.transformf),
    root_com_vel_w: wp.array(dtype=wp.spatial_vectorf),
) -> float:
    quat = wp.transform_get_rotation(root_link_pose_w[world])
    velocity = wp.quat_rotate_inv(quat, wp.spatial_top(root_com_vel_w[world]))
    return wp.length(wp.vec2f(command[world, 0] - velocity[0], command[world, 1] - velocity[1]))


def _lin_vel_xy_command_error_torch(
    command: torch.Tensor, root_link_pose_w: torch.Tensor, root_com_vel_w: torch.Tensor
) -> torch.Tensor:
    velocity = math_utils.quat_apply_inverse(root_link_pose_w[:, 3:7], root_com_vel_w[:, :3])
    return (command[:, :2] - velocity[:, :2]).norm(dim=-1)


lin_vel_xy_command_error = Term(torch=_lin_vel_xy_command_error_torch, warp=_lin_vel_xy_command_error)
"""Norm [m/s] of the error of the root's horizontal velocity, in the root frame, from a velocity command."""


@wp.func
def _ang_vel_z_command_error(
    world: int,
    command: wp.array2d(dtype=float),
    root_link_pose_w: wp.array(dtype=wp.transformf),
    root_com_vel_w: wp.array(dtype=wp.spatial_vectorf),
) -> float:
    quat = wp.transform_get_rotation(root_link_pose_w[world])
    velocity = wp.quat_rotate_inv(quat, wp.spatial_bottom(root_com_vel_w[world]))
    return wp.abs(command[world, 2] - velocity[2])


def _ang_vel_z_command_error_torch(
    command: torch.Tensor, root_link_pose_w: torch.Tensor, root_com_vel_w: torch.Tensor
) -> torch.Tensor:
    velocity = math_utils.quat_apply_inverse(root_link_pose_w[:, 3:7], root_com_vel_w[:, 3:6])
    return (command[:, 2] - velocity[:, 2]).abs()


ang_vel_z_command_error = Term(torch=_ang_vel_z_command_error_torch, warp=_ang_vel_z_command_error)
"""Absolute error [rad/s] of the root's yaw rate, in the root frame, from a velocity command."""


@wp.func
def _below(
    world: int, first: wp.array(dtype=float), second: wp.array(dtype=float), first_max: float, second_max: float
) -> float:
    return wp.where(first[world] < first_max and second[world] < second_max, 1.0, 0.0)


below = Term(
    torch=lambda first, second, *, first_max, second_max: ((first < first_max) & (second < second_max)).float(),
    warp=_below,
)
"""One where ``first`` is below ``first_max`` and ``second`` below ``second_max``, such as the episode means of the
velocity errors below their tolerances, MDP1's velocity command success."""


@wp.func
def _reached(
    world: int,
    first: wp.array(dtype=float),
    second: wp.array(dtype=float),
    reached: wp.array(dtype=float),
    first_max: float,
    second_max: float,
) -> float:
    if first[world] < first_max and second[world] < second_max:
        reached[world] = 1.0
    return reached[world]


def _reached_torch(
    first: torch.Tensor, second: torch.Tensor, reached: torch.Tensor, *, first_max: float, second_max: float
) -> torch.Tensor:
    reached.copy_(torch.where((first < first_max) & (second < second_max), 1.0, reached))
    return reached


reached = Term(torch=_reached_torch, warp=_reached, state={"reached": State()})
"""One once ``first`` and ``second`` were below ``first_max`` and ``second_max`` together in the episode, such as the
position and orientation errors below their tolerances, MDP1's pose command success."""
