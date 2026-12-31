# Copyright (c) 2022-2027, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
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

from ..config import Entity, FieldSelector, Quantity, typed_term
from ..terms import State


@wp.func
def _survival(world: int, time_out: wp.array(dtype=wp.bool)) -> float:
    return float(time_out[world])


@typed_term(torch=lambda time_out: time_out.float(), warp=_survival)
def survival(*, record: bool | str = False) -> Quantity:
    """One for worlds whose episode reached its time limit this step.

    Args:
        record: Whether to log the value at the end of each episode, or the tag to log it under.
    """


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


@typed_term(torch=_episode_mean_torch, warp=_episode_mean, state={"total": State(), "count": State()})
def episode_mean(value: FieldSelector, *, record: bool | str = False) -> Quantity:
    """Mean of a value over the steps of the episode so far.

    Args:
        value: The value to average, one per world.
        record: Whether to log the value at the end of each episode, or the tag to log it under.
    """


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


@typed_term(torch=_lin_vel_xy_command_error_torch, warp=_lin_vel_xy_command_error)
def lin_vel_xy_command_error(entity: Entity, command: FieldSelector, *, record: bool | str = False) -> Quantity:
    """Error [m/s] of the root's planar velocity from the command, in the root frame.

    Args:
        entity: The robot.
        command: Velocity command ``(lin_vel_x, lin_vel_y, ang_vel_z)``, such as ``mdp2.commands.base_velocity``.
        record: Whether to log the value at the end of each episode, or the tag to log it under.
    """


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


@typed_term(torch=_ang_vel_z_command_error_torch, warp=_ang_vel_z_command_error)
def ang_vel_z_command_error(entity: Entity, command: FieldSelector, *, record: bool | str = False) -> Quantity:
    """Absolute error [rad/s] of the root's yaw rate from the command, in the root frame.

    Args:
        entity: The robot.
        command: Velocity command ``(lin_vel_x, lin_vel_y, ang_vel_z)``, such as ``mdp2.commands.base_velocity``.
        record: Whether to log the value at the end of each episode, or the tag to log it under.
    """


@wp.func
def _below(
    world: int, first: wp.array(dtype=float), second: wp.array(dtype=float), first_max: float, second_max: float
) -> float:
    return wp.where(first[world] < first_max and second[world] < second_max, 1.0, 0.0)


@typed_term(
    torch=lambda first, second, *, first_max, second_max: ((first < first_max) & (second < second_max)).float(),
    warp=_below,
)
def below(
    first: FieldSelector, second: FieldSelector, first_max: float, second_max: float, *, record: bool | str = False
) -> Quantity:
    """One where two values are both below their limits, such as the episode means of two errors.

    MDP1's velocity command success, with the :func:`episode_mean` of the velocity errors.

    Args:
        first: First value, such as a position error.
        second: Second value, such as an orientation error.
        first_max: Value that the first must stay below.
        second_max: Value that the second must stay below.
        record: Whether to log the value at the end of each episode, or the tag to log it under.
    """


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


@typed_term(torch=_reached_torch, warp=_reached, state={"reached": State()})
def reached(
    first: FieldSelector, second: FieldSelector, first_max: float, second_max: float, *, record: bool | str = False
) -> Quantity:
    """One once two values were below their limits together in the episode, as MDP1's pose command success.

    Args:
        first: First value, such as a position error.
        second: Second value, such as an orientation error.
        first_max: Value that the first must stay below.
        second_max: Value that the second must stay below.
        record: Whether to log the value at the end of each episode, or the tag to log it under.
    """
