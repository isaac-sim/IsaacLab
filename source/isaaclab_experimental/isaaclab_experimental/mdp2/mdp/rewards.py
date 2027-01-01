# Copyright (c) 2022-2027, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Reward terms, the MDP2 counterparts of :mod:`isaaclab.envs.mdp.rewards`.

Each term returns one value per world, which the reward use weighs. Joint terms sum over the joints of a subset
input, ``joint_ids=robot.joints(".*")``.
"""

from __future__ import annotations

import torch
import warp as wp

from isaaclab.utils import math as math_utils
from isaaclab.utils.warp.math import quat_error_magnitude, yaw_quat

from ..config import Constant, Entity, FieldSelector, Quantity, Reward, SubsetSelector, Tunable, step_dt, typed_term
from ..eager import TermContext
from ..terms import Implementation, State
from .observations import projected_gravity_b, projected_gravity_torch

FIRST_CONTACT_TOLERANCE = wp.constant(1.0e-4)
"""Margin [s] on the step duration within which a contact counts as new: below any physics step, above rounding."""


# Episode.


@wp.func
def _is_alive(world: int, terminated: wp.array(dtype=wp.bool)) -> float:
    return wp.where(terminated[world], 0.0, 1.0)


@typed_term(torch=lambda terminated: (~terminated).float(), warp=_is_alive)
def is_alive(*, weight: float | Tunable = 1.0, scale: FieldSelector | None = None) -> Reward:
    """One for worlds whose episode did not terminate this step.

    Args:
        weight: Weight of the reward.
        scale: Field of one value per world that multiplies the reward, such as a curriculum's ramp, or None.
    """


@wp.func
def _is_terminated(world: int, terminated: wp.array(dtype=wp.bool)) -> float:
    return wp.where(terminated[world], 1.0, 0.0)


@typed_term(torch=lambda terminated: terminated.float(), warp=_is_terminated)
def is_terminated(*, weight: float | Tunable = 1.0, scale: FieldSelector | None = None) -> Reward:
    """One for worlds whose episode terminated this step, not by a time-out.

    Args:
        weight: Weight of the reward, negative for a penalty.
        scale: Field of one value per world that multiplies the reward, such as a curriculum's ramp, or None.
    """


@wp.func
def _is_terminated_before_time_out(
    world: int, terminated: wp.array(dtype=wp.bool), time_out: wp.array(dtype=wp.bool)
) -> float:
    return float(terminated[world] and not time_out[world])


@typed_term(torch=lambda terminated, time_out: (terminated & ~time_out).float(), warp=_is_terminated_before_time_out)
def is_terminated_before_time_out(*, weight: float | Tunable = 1.0, scale: FieldSelector | None = None) -> Reward:
    """One for worlds whose episode terminated this step without also reaching its time limit.

    Args:
        weight: Weight of the reward, negative for a penalty.
        scale: Field of one value per world that multiplies the reward, such as a curriculum's ramp, or None.
    """


@wp.func
def _value(world: int, value: wp.array(dtype=float)) -> float:
    return value[world]


def _value_torch(value: torch.Tensor) -> torch.Tensor:
    return value


@typed_term(torch=_value_torch, warp=_value)
def value(value: FieldSelector, *, weight: float | Tunable = 1.0, scale: FieldSelector | None = None) -> Reward:
    """One value per world, passed through as the reward.

    Args:
        value: The value, such as a quantity or the state of another term.
        weight: Weight of the reward, negative for a penalty.
        scale: Field of one value per world that multiplies the reward, such as a curriculum's ramp, or None.
    """


@wp.func
def _resting_on(
    world: int,
    normal_force_matrix_w: wp.array3d(dtype=wp.vec3f),
    body_ids: wp.array(dtype=wp.int32),
    root_com_vel_w: wp.array(dtype=wp.spatial_vectorf),
    filter_index: int,
    min_force: float,
    min_cos: float,
    max_speed: float,
) -> float:
    force = wp.vec3f(0.0)
    for i in range(body_ids.shape[0]):
        force += normal_force_matrix_w[world, body_ids[i], filter_index]
    magnitude = wp.length(force)
    supported = force[2] > 0.0 and magnitude >= min_force and force[2] >= min_cos * magnitude
    still = wp.length(wp.spatial_top(root_com_vel_w[world])) < max_speed
    return wp.where(supported and still, 1.0, 0.0)


def _resting_on_torch(
    normal_force_matrix_w, body_ids, root_com_vel_w, *, filter_index, min_force, min_cos, max_speed
) -> torch.Tensor:
    force = normal_force_matrix_w[:, body_ids.long(), filter_index].sum(dim=1)
    magnitude = force.norm(dim=-1)
    supported = (force[:, 2] > 0.0) & (magnitude >= min_force) & (force[:, 2] >= min_cos * magnitude)
    still = root_com_vel_w[:, :3].norm(dim=-1) < max_speed
    return (supported & still).float()


@typed_term(torch=_resting_on_torch, warp=_resting_on)
def resting_on(
    bodies: Entity | SubsetSelector,
    root_com_vel_w: FieldSelector,
    filter_index: int,
    min_force: float,
    min_cos: float,
    max_speed: float,
    *,
    normal_force_matrix_w: FieldSelector | None = None,
    record: bool | str = False,
) -> Quantity:
    """One when the destination supports the object and its speed is below ``max_speed`` [m/s].

    Args:
        bodies: The object's bodies in its contact sensor, which filters the contacts with the destination.
        root_com_vel_w: Root center of mass velocity of the object in the world frame.
        filter_index: Index of the destination among the sensor's filters.
        min_force: Least contact force [N] from the destination, summed over the bodies. It must also point upward.
        min_cos: Least cosine of the angle between that force and up.
        max_speed: Speed [m/s] that the object must stay below.
        normal_force_matrix_w: Forces to use, or None for the sensor's normal forces. Its ``force_matrix_w`` includes
            friction, such as for an object at rest on the sloped side of a bowl.
        record: Whether to log the value at the end of each episode, or the tag to log it under.
    """


# Joint state.


@wp.func
def _joint_vel_l1(world: int, joint_vel: wp.array2d(dtype=float), joint_ids: wp.array(dtype=wp.int32)) -> float:
    total = float(0.0)
    for k in range(joint_ids.shape[0]):
        total += wp.abs(joint_vel[world, joint_ids[k]])
    return total


@typed_term(torch=lambda joint_vel, joint_ids: joint_vel[:, joint_ids].abs().sum(-1), warp=_joint_vel_l1)
def joint_vel_l1(
    joints: Entity | SubsetSelector, *, weight: float | Tunable = 1.0, scale: FieldSelector | None = None
) -> Reward:
    """Sum of the absolute joint velocities.

    Args:
        joints: The joints to penalize, or an entity for all of its joints.
        weight: Weight of the reward, negative for a penalty.
        scale: Field of one value per world that multiplies the reward, such as a curriculum's ramp, or None.
    """


@wp.func
def _joint_vel_l2(world: int, joint_vel: wp.array2d(dtype=float), joint_ids: wp.array(dtype=wp.int32)) -> float:
    total = float(0.0)
    for k in range(joint_ids.shape[0]):
        velocity = joint_vel[world, joint_ids[k]]
        total += velocity * velocity
    return total


@typed_term(torch=lambda joint_vel, joint_ids: joint_vel[:, joint_ids].square().sum(-1), warp=_joint_vel_l2)
def joint_vel_l2(
    joints: Entity | SubsetSelector, *, weight: float | Tunable = 1.0, scale: FieldSelector | None = None
) -> Reward:
    """Sum of the squared joint velocities.

    Args:
        joints: The joints to penalize, or an entity for all of its joints.
        weight: Weight of the reward, negative for a penalty.
        scale: Field of one value per world that multiplies the reward, such as a curriculum's ramp, or None.
    """


@wp.func
def _joint_torques_l2(
    world: int, applied_effort: wp.array2d(dtype=float), joint_ids: wp.array(dtype=wp.int32)
) -> float:
    total = float(0.0)
    for k in range(joint_ids.shape[0]):
        effort = applied_effort[world, joint_ids[k]]
        total += effort * effort
    return total


@typed_term(
    torch=lambda applied_effort, joint_ids: applied_effort[:, joint_ids].square().sum(-1), warp=_joint_torques_l2
)
def joint_torques_l2(
    joints: Entity | SubsetSelector, *, weight: float | Tunable = 1.0, scale: FieldSelector | None = None
) -> Reward:
    """Sum of the squared joint efforts that the actuators applied.

    Args:
        joints: The joints to penalize, or an entity for all of its joints.
        weight: Weight of the reward, negative for a penalty.
        scale: Field of one value per world that multiplies the reward, such as a curriculum's ramp, or None.
    """


@wp.func
def _joint_acc_l2(world: int, joint_acc: wp.array2d(dtype=float), joint_ids: wp.array(dtype=wp.int32)) -> float:
    total = float(0.0)
    for k in range(joint_ids.shape[0]):
        acceleration = joint_acc[world, joint_ids[k]]
        total += acceleration * acceleration
    return total


@typed_term(torch=lambda joint_acc, joint_ids: joint_acc[:, joint_ids].square().sum(-1), warp=_joint_acc_l2)
def joint_acc_l2(
    joints: Entity | SubsetSelector, *, weight: float | Tunable = 1.0, scale: FieldSelector | None = None
) -> Reward:
    """Sum of the squared joint accelerations.

    Args:
        joints: The joints to penalize, or an entity for all of its joints.
        weight: Weight of the reward, negative for a penalty.
        scale: Field of one value per world that multiplies the reward, such as a curriculum's ramp, or None.
    """


@wp.func
def _joint_deviation_l1(
    world: int,
    joint_pos: wp.array2d(dtype=float),
    default_joint_pos: wp.array2d(dtype=float),
    joint_ids: wp.array(dtype=wp.int32),
) -> float:
    total = float(0.0)
    for k in range(joint_ids.shape[0]):
        j = joint_ids[k]
        total += wp.abs(joint_pos[world, j] - default_joint_pos[world, j])
    return total


def _joint_deviation_l1_torch(
    joint_pos: torch.Tensor, default_joint_pos: torch.Tensor, joint_ids: torch.Tensor
) -> torch.Tensor:
    deviation = joint_pos[:, joint_ids] - default_joint_pos[:, joint_ids]
    return deviation.abs().sum(-1)


@typed_term(torch=_joint_deviation_l1_torch, warp=_joint_deviation_l1)
def joint_deviation_l1(
    joints: Entity | SubsetSelector, *, weight: float | Tunable = 1.0, scale: FieldSelector | None = None
) -> Reward:
    """Sum of the absolute deviations of the joint positions from their defaults.

    Args:
        joints: The joints to penalize, or an entity for all of its joints.
        weight: Weight of the reward, negative for a penalty.
        scale: Field of one value per world that multiplies the reward, such as a curriculum's ramp, or None.
    """


@wp.func
def _joint_deviation_l2(
    world: int,
    joint_pos: wp.array2d(dtype=float),
    default_joint_pos: wp.array2d(dtype=float),
    joint_ids: wp.array(dtype=wp.int32),
) -> float:
    total = float(0.0)
    for k in range(joint_ids.shape[0]):
        j = joint_ids[k]
        deviation = joint_pos[world, j] - default_joint_pos[world, j]
        total += deviation * deviation
    return total


def _joint_deviation_l2_torch(
    joint_pos: torch.Tensor, default_joint_pos: torch.Tensor, joint_ids: torch.Tensor
) -> torch.Tensor:
    deviation = joint_pos[:, joint_ids] - default_joint_pos[:, joint_ids]
    return deviation.square().sum(-1)


@typed_term(torch=_joint_deviation_l2_torch, warp=_joint_deviation_l2)
def joint_deviation_l2(
    joints: Entity | SubsetSelector, *, weight: float | Tunable = 1.0, scale: FieldSelector | None = None
) -> Reward:
    """Sum of the squared deviations of the joint positions from their defaults.

    Args:
        joints: The joints to penalize, or an entity for all of its joints.
        weight: Weight of the reward, negative for a penalty.
        scale: Field of one value per world that multiplies the reward, such as a curriculum's ramp, or None.
    """


@wp.func
def _joint_pos_target_l2(
    world: int, joint_pos: wp.array2d(dtype=float), joint_ids: wp.array(dtype=wp.int32), target: float
) -> float:
    total = float(0.0)
    for k in range(joint_ids.shape[0]):
        error = joint_pos[world, joint_ids[k]] - target
        error = wp.atan2(wp.sin(error), wp.cos(error))
        total += error * error
    return total


def _joint_pos_target_l2_torch(joint_pos: torch.Tensor, joint_ids: torch.Tensor, *, target: float) -> torch.Tensor:
    return math_utils.wrap_to_pi(joint_pos[:, joint_ids] - target).square().sum(-1)


@typed_term(torch=_joint_pos_target_l2_torch, warp=_joint_pos_target_l2)
def joint_pos_target_l2(
    joints: Entity | SubsetSelector, target: float, *, weight: float | Tunable = 1.0, scale: FieldSelector | None = None
) -> Reward:
    """Sum of the squared errors of the joint positions from a target, each wrapped to ``[-pi, pi]``.

    Args:
        joints: The joints to compare, or an entity for all of its joints.
        target: Target position of every selected joint [m or rad, depending on joint type].
        weight: Weight of the reward, negative for a penalty.
        scale: Field of one value per world that multiplies the reward, such as a curriculum's ramp, or None.
    """


@wp.func
def _joint_pos_limits(
    world: int,
    joint_pos: wp.array2d(dtype=float),
    soft_joint_pos_limits: wp.array2d(dtype=wp.vec2f),
    joint_ids: wp.array(dtype=wp.int32),
) -> float:
    total = float(0.0)
    for k in range(joint_ids.shape[0]):
        j = joint_ids[k]
        position = joint_pos[world, j]
        limits = soft_joint_pos_limits[world, j]
        total += wp.max(limits[0] - position, 0.0) + wp.max(position - limits[1], 0.0)
    return total


def _joint_pos_limits_torch(
    joint_pos: torch.Tensor, soft_joint_pos_limits: torch.Tensor, joint_ids: torch.Tensor
) -> torch.Tensor:
    position = joint_pos[:, joint_ids]
    limits = soft_joint_pos_limits[:, joint_ids]

    below = (limits[..., 0] - position).clip(min=0.0)
    above = (position - limits[..., 1]).clip(min=0.0)
    return (below + above).sum(-1)


@typed_term(torch=_joint_pos_limits_torch, warp=_joint_pos_limits)
def joint_pos_limits(
    joints: Entity | SubsetSelector, *, weight: float | Tunable = 1.0, scale: FieldSelector | None = None
) -> Reward:
    """Sum of the distances of the joint positions beyond their soft limits.

    Args:
        joints: The joints to penalize, or an entity for all of its joints.
        weight: Weight of the reward, negative for a penalty.
        scale: Field of one value per world that multiplies the reward, such as a curriculum's ramp, or None.
    """


# Root state.


@wp.func
def _lin_vel_z_l2(
    world: int, root_link_pose_w: wp.array(dtype=wp.transformf), root_com_vel_w: wp.array(dtype=wp.spatial_vectorf)
) -> float:
    quat = wp.transform_get_rotation(root_link_pose_w[world])
    velocity = wp.quat_rotate_inv(quat, wp.spatial_top(root_com_vel_w[world]))
    return velocity[2] * velocity[2]


def _lin_vel_z_l2_torch(root_link_pose_w: torch.Tensor, root_com_vel_w: torch.Tensor) -> torch.Tensor:
    velocity = math_utils.quat_apply_inverse(root_link_pose_w[:, 3:7], root_com_vel_w[:, :3])
    return velocity[:, 2].square()


@typed_term(torch=_lin_vel_z_l2_torch, warp=_lin_vel_z_l2)
def lin_vel_z_l2(entity: Entity, *, weight: float | Tunable = 1.0, scale: FieldSelector | None = None) -> Reward:
    """Squared vertical linear velocity of the root, in the root frame.

    Args:
        entity: The entity whose root to penalize.
        weight: Weight of the reward, negative for a penalty.
        scale: Field of one value per world that multiplies the reward, such as a curriculum's ramp, or None.
    """


@wp.func
def _ang_vel_xy_l2(
    world: int, root_link_pose_w: wp.array(dtype=wp.transformf), root_com_vel_w: wp.array(dtype=wp.spatial_vectorf)
) -> float:
    quat = wp.transform_get_rotation(root_link_pose_w[world])
    velocity = wp.quat_rotate_inv(quat, wp.spatial_bottom(root_com_vel_w[world]))
    return velocity[0] * velocity[0] + velocity[1] * velocity[1]


def _ang_vel_xy_l2_torch(root_link_pose_w: torch.Tensor, root_com_vel_w: torch.Tensor) -> torch.Tensor:
    velocity = math_utils.quat_apply_inverse(root_link_pose_w[:, 3:7], root_com_vel_w[:, 3:6])
    return velocity[:, :2].square().sum(-1)


@typed_term(torch=_ang_vel_xy_l2_torch, warp=_ang_vel_xy_l2)
def ang_vel_xy_l2(entity: Entity, *, weight: float | Tunable = 1.0, scale: FieldSelector | None = None) -> Reward:
    """Sum of the squared roll and pitch rates of the root, in the root frame.

    Args:
        entity: The entity whose root to penalize.
        weight: Weight of the reward, negative for a penalty.
        scale: Field of one value per world that multiplies the reward, such as a curriculum's ramp, or None.
    """


@wp.func
def _flat_orientation_l2(
    world: int, root_link_pose_w: wp.array(dtype=wp.transformf), gravity_w: wp.array(dtype=wp.vec3f)
) -> float:
    gravity = projected_gravity_b(world, root_link_pose_w, gravity_w)
    return gravity[0] * gravity[0] + gravity[1] * gravity[1]


def _flat_orientation_l2_torch(root_link_pose_w: torch.Tensor, gravity_w: torch.Tensor) -> torch.Tensor:
    gravity = projected_gravity_torch(root_link_pose_w, gravity_w)
    return gravity[:, :2].square().sum(-1)


@typed_term(torch=_flat_orientation_l2_torch, warp=_flat_orientation_l2)
def flat_orientation_l2(entity: Entity, *, weight: float | Tunable = 1.0, scale: FieldSelector | None = None) -> Reward:
    """Sum of the squared horizontal components of the gravity direction in the root frame, zero for a level root.

    Args:
        entity: The entity whose root to penalize.
        weight: Weight of the reward, negative for a penalty.
        scale: Field of one value per world that multiplies the reward, such as a curriculum's ramp, or None.
    """


@wp.func
def _base_height_l2(world: int, root_link_pose_w: wp.array(dtype=wp.transformf), target_height: float) -> float:
    error = wp.transform_get_translation(root_link_pose_w[world])[2] - target_height
    return error * error


@typed_term(
    torch=lambda root_link_pose_w, *, target_height: (root_link_pose_w[:, 2] - target_height).square(),
    warp=_base_height_l2,
)
def base_height_l2(
    entity: Entity, target_height: float, *, weight: float | Tunable = 1.0, scale: FieldSelector | None = None
) -> Reward:
    """Squared error of the root height from a target, in the world frame.

    Args:
        entity: The entity whose root to penalize.
        target_height: Target height [m] above the world's zero height, not above the terrain.
        weight: Weight of the reward, negative for a penalty.
        scale: Field of one value per world that multiplies the reward, such as a curriculum's ramp, or None.
    """


# Velocity tracking.


@wp.func
def _track_lin_vel_xy_exp(
    world: int,
    command: wp.array2d(dtype=float),
    root_link_pose_w: wp.array(dtype=wp.transformf),
    root_com_vel_w: wp.array(dtype=wp.spatial_vectorf),
    std: float,
) -> float:
    quat = wp.transform_get_rotation(root_link_pose_w[world])
    velocity = wp.quat_rotate_inv(quat, wp.spatial_top(root_com_vel_w[world]))

    error_x = command[world, 0] - velocity[0]
    error_y = command[world, 1] - velocity[1]
    return wp.exp(-(error_x * error_x + error_y * error_y) / (std * std))


def _track_lin_vel_xy_exp_torch(
    command: torch.Tensor, root_link_pose_w: torch.Tensor, root_com_vel_w: torch.Tensor, *, std: float
) -> torch.Tensor:
    velocity = math_utils.quat_apply_inverse(root_link_pose_w[:, 3:7], root_com_vel_w[:, :3])
    error = (command[:, :2] - velocity[:, :2]).square().sum(-1)
    return torch.exp(-error / std**2)


@typed_term(torch=_track_lin_vel_xy_exp_torch, warp=_track_lin_vel_xy_exp)
def track_lin_vel_xy_exp(
    entity: Entity,
    command: FieldSelector,
    std: float,
    *,
    weight: float | Tunable = 1.0,
    scale: FieldSelector | None = None,
) -> Reward:
    """Exponential kernel of the squared error of the root's planar velocity from the command, in the root frame.

    Args:
        entity: The robot.
        command: Velocity command ``(lin_vel_x, lin_vel_y, ang_vel_z)``, such as ``mdp2.commands.base_velocity``.
        std: Width [m/s] of the kernel.
        weight: Weight of the reward, negative for a penalty.
        scale: Field of one value per world that multiplies the reward, such as a curriculum's ramp, or None.
    """


@wp.func
def _track_ang_vel_z_exp(
    world: int,
    command: wp.array2d(dtype=float),
    root_link_pose_w: wp.array(dtype=wp.transformf),
    root_com_vel_w: wp.array(dtype=wp.spatial_vectorf),
    std: float,
) -> float:
    quat = wp.transform_get_rotation(root_link_pose_w[world])
    velocity = wp.quat_rotate_inv(quat, wp.spatial_bottom(root_com_vel_w[world]))

    error = command[world, 2] - velocity[2]
    return wp.exp(-(error * error) / (std * std))


def _track_ang_vel_z_exp_torch(
    command: torch.Tensor, root_link_pose_w: torch.Tensor, root_com_vel_w: torch.Tensor, *, std: float
) -> torch.Tensor:
    velocity = math_utils.quat_apply_inverse(root_link_pose_w[:, 3:7], root_com_vel_w[:, 3:6])
    return torch.exp(-(command[:, 2] - velocity[:, 2]).square() / std**2)


@typed_term(torch=_track_ang_vel_z_exp_torch, warp=_track_ang_vel_z_exp)
def track_ang_vel_z_exp(
    entity: Entity,
    command: FieldSelector,
    std: float,
    *,
    weight: float | Tunable = 1.0,
    scale: FieldSelector | None = None,
) -> Reward:
    """Exponential kernel of the squared error of the root's yaw rate from the command, in the root frame.

    Args:
        entity: The robot.
        command: Velocity command ``(lin_vel_x, lin_vel_y, ang_vel_z)``, such as ``mdp2.commands.base_velocity``.
        std: Width [rad/s] of the kernel.
        weight: Weight of the reward, negative for a penalty.
        scale: Field of one value per world that multiplies the reward, such as a curriculum's ramp, or None.
    """


@wp.func
def _track_lin_vel_xy_yaw_frame_exp(
    world: int,
    command: wp.array2d(dtype=float),
    root_link_pose_w: wp.array(dtype=wp.transformf),
    root_com_vel_w: wp.array(dtype=wp.spatial_vectorf),
    std: float,
) -> float:
    quat = yaw_quat(wp.transform_get_rotation(root_link_pose_w[world]))
    velocity = wp.quat_rotate_inv(quat, wp.spatial_top(root_com_vel_w[world]))
    error_x = command[world, 0] - velocity[0]
    error_y = command[world, 1] - velocity[1]
    return wp.exp(-(error_x * error_x + error_y * error_y) / (std * std))


def _track_lin_vel_xy_yaw_frame_exp_torch(
    command: torch.Tensor, root_link_pose_w: torch.Tensor, root_com_vel_w: torch.Tensor, *, std: float
) -> torch.Tensor:
    quat = math_utils.yaw_quat(root_link_pose_w[:, 3:])
    velocity = math_utils.quat_apply_inverse(quat, root_com_vel_w[:, :3])
    return torch.exp(-(command[:, :2] - velocity[:, :2]).square().sum(dim=1) / std**2)


@typed_term(torch=_track_lin_vel_xy_yaw_frame_exp_torch, warp=_track_lin_vel_xy_yaw_frame_exp)
def track_lin_vel_xy_yaw_frame_exp(
    entity: Entity,
    command: FieldSelector,
    std: float,
    *,
    weight: float | Tunable = 1.0,
    scale: FieldSelector | None = None,
) -> Reward:
    """Exponential kernel of the squared error of the root's planar velocity from the command, in the root's yaw frame.

    Args:
        entity: The robot.
        command: Velocity command ``(lin_vel_x, lin_vel_y, ang_vel_z)``, such as ``mdp2.commands.base_velocity``.
        std: Width [m/s] of the kernel.
        weight: Weight of the reward, negative for a penalty.
        scale: Field of one value per world that multiplies the reward, such as a curriculum's ramp, or None.
    """


@wp.func
def _track_ang_vel_z_world_exp(
    world: int, command: wp.array2d(dtype=float), root_com_vel_w: wp.array(dtype=wp.spatial_vectorf), std: float
) -> float:
    error = command[world, 2] - wp.spatial_bottom(root_com_vel_w[world])[2]
    return wp.exp(-(error * error) / (std * std))


@typed_term(
    torch=lambda command, root_com_vel_w, *, std: torch.exp(-(command[:, 2] - root_com_vel_w[:, 5]).square() / std**2),
    warp=_track_ang_vel_z_world_exp,
)
def track_ang_vel_z_world_exp(
    entity: Entity,
    command: FieldSelector,
    std: float,
    *,
    weight: float | Tunable = 1.0,
    scale: FieldSelector | None = None,
) -> Reward:
    """Exponential kernel of the squared error of the root's yaw rate from the command, in the world frame.

    Args:
        entity: The robot.
        command: Velocity command ``(lin_vel_x, lin_vel_y, ang_vel_z)``, such as ``mdp2.commands.base_velocity``.
        std: Width [rad/s] of the kernel.
        weight: Weight of the reward, negative for a penalty.
        scale: Field of one value per world that multiplies the reward, such as a curriculum's ramp, or None.
    """


# Actions.


@wp.func
def _action_l2(world: int, actions: wp.array2d(dtype=float)) -> float:
    total = float(0.0)
    for k in range(actions.shape[1]):
        total += actions[world, k] * actions[world, k]
    return total


@typed_term(torch=lambda actions: actions.square().sum(-1), warp=_action_l2)
def action_l2(*, weight: float | Tunable = 1.0, scale: FieldSelector | None = None) -> Reward:
    """Sum of the squared actions.

    Args:
        weight: Weight of the reward, negative for a penalty.
        scale: Field of one value per world that multiplies the reward, such as a curriculum's ramp, or None.
    """


@wp.func
def _action_rate_l2(world: int, actions: wp.array2d(dtype=float), previous_actions: wp.array2d(dtype=float)) -> float:
    total = float(0.0)
    for k in range(actions.shape[1]):
        change = actions[world, k] - previous_actions[world, k]
        total += change * change
    return total


@wp.func
def _action_rate_update(world: int, actions: wp.array2d(dtype=float), previous_actions: wp.array2d(dtype=float)):
    for k in range(actions.shape[1]):
        previous_actions[world, k] = actions[world, k]


@typed_term(
    torch=Implementation(
        compute=lambda actions, previous_actions: (actions - previous_actions).square().sum(-1),
        update=lambda actions, previous_actions: previous_actions.copy_(actions),
    ),
    warp=Implementation(compute=_action_rate_l2, update=_action_rate_update),
    state={"previous_actions": State(("worlds", "actions"))},
)
def action_rate_l2(*, weight: float | Tunable = 1.0, scale: FieldSelector | None = None) -> Reward:
    """Sum of the squared changes of the actions since the last step.

    The previous actions are zero after a reset, as in MDP1.

    Args:
        weight: Weight of the reward, negative for a penalty.
        scale: Field of one value per world that multiplies the reward, such as a curriculum's ramp, or None.
    """


# Contacts.


@wp.func
def contact_count(
    world: int,
    net_normal_forces_w_history: wp.array3d(dtype=wp.vec3f),
    body_ids: wp.array(dtype=wp.int32),
    threshold: float,
) -> int:
    """Return the number of bodies whose normal contact force exceeded ``threshold`` in the sensor history."""
    count = int(0)
    for k in range(body_ids.shape[0]):
        peak = float(0.0)
        for step in range(net_normal_forces_w_history.shape[1]):
            peak = wp.max(peak, wp.length(net_normal_forces_w_history[world, step, body_ids[k]]))
        if peak > threshold:
            count += 1
    return count


def contact_mask_torch(
    net_normal_forces_w_history: torch.Tensor, body_ids: torch.Tensor, threshold: float
) -> torch.Tensor:
    """Return whether each body's normal contact force exceeded ``threshold`` in the sensor history."""
    return net_normal_forces_w_history[:, :, body_ids].norm(dim=-1).amax(dim=1) > threshold


@wp.func
def _undesired_contacts(
    world: int,
    net_normal_forces_w_history: wp.array3d(dtype=wp.vec3f),
    body_ids: wp.array(dtype=wp.int32),
    threshold: float,
) -> float:
    return float(contact_count(world, net_normal_forces_w_history, body_ids, threshold))


def _undesired_contact_mask_torch(
    net_normal_forces_w_history: torch.Tensor, body_ids: torch.Tensor, *, threshold: float
) -> torch.Tensor:
    return contact_mask_torch(net_normal_forces_w_history, body_ids, threshold).sum(-1).float()


@typed_term(torch=_undesired_contact_mask_torch, warp=_undesired_contacts)
def undesired_contacts(
    bodies: Entity | SubsetSelector,
    threshold: float,
    *,
    weight: float | Tunable = 1.0,
    scale: FieldSelector | None = None,
) -> Reward:
    """Number of bodies whose normal contact force exceeded a threshold in the sensor history.

    Args:
        bodies: The contact sensor's bodies to count, or the sensor for all of its bodies.
        threshold: Force [N] above which a body counts as in contact.
        weight: Weight of the reward, negative for a penalty.
        scale: Field of one value per world that multiplies the reward, such as a curriculum's ramp, or None.
    """


@wp.func
def _feet_air_time(
    world: int,
    current_contact_time: wp.array2d(dtype=float),
    last_air_time: wp.array2d(dtype=float),
    command: wp.array2d(dtype=float),
    body_ids: wp.array(dtype=wp.int32),
    threshold: float,
    step_dt: float,
) -> float:
    if wp.length(wp.vec2f(command[world, 0], command[world, 1])) <= 0.1:
        return 0.0

    total = float(0.0)
    for k in range(body_ids.shape[0]):
        body = body_ids[k]
        contact_time = current_contact_time[world, body]
        if contact_time > 0.0 and contact_time < step_dt + FIRST_CONTACT_TOLERANCE:
            total += last_air_time[world, body] - threshold
    return total


def _feet_air_time_torch(
    current_contact_time: torch.Tensor,
    last_air_time: torch.Tensor,
    command: torch.Tensor,
    body_ids: torch.Tensor,
    *,
    threshold: float,
    step_dt: float,
) -> torch.Tensor:
    contact_time = current_contact_time[:, body_ids]
    first_contact = (contact_time > 0.0) & (contact_time < step_dt + FIRST_CONTACT_TOLERANCE)

    reward = ((last_air_time[:, body_ids] - threshold) * first_contact).sum(-1)
    return reward * (command[:, :2].norm(dim=-1) > 0.1)


@typed_term(torch=_feet_air_time_torch, warp=_feet_air_time)
def feet_air_time(
    feet: SubsetSelector,
    command: FieldSelector,
    threshold: float,
    *,
    step_dt: float | Constant = step_dt,
    weight: float | Tunable = 1.0,
    scale: FieldSelector | None = None,
) -> Reward:
    """Sum of the air times [s], each minus a threshold, of the feet that touched down this step.

    Zero for planar velocity commands of at most 0.1 m/s.

    Args:
        feet: The feet, selected from the contact sensor, such as ``contact_forces.bodies(".*FOOT")``.
        command: Velocity command ``(lin_vel_x, lin_vel_y, ang_vel_z)``, such as ``mdp2.commands.base_velocity``.
        threshold: Air time [s] subtracted from each foot's.
        step_dt: Duration [s] of a control step.
        weight: Weight of the reward, negative for a penalty.
        scale: Field of one value per world that multiplies the reward, such as a curriculum's ramp, or None.
    """


@wp.func
def _feet_air_time_positive_biped(
    world: int,
    current_air_time: wp.array2d(dtype=float),
    current_contact_time: wp.array2d(dtype=float),
    command: wp.array2d(dtype=float),
    body_ids: wp.array(dtype=wp.int32),
    threshold: float,
    overstay_scale: float,
) -> float:
    if wp.length(wp.vec2f(command[world, 0], command[world, 1])) <= 0.1:
        return 0.0

    contacts = int(0)
    min_duration = threshold
    overstay = float(0.0)
    for k in range(body_ids.shape[0]):
        body = body_ids[k]
        air_time = current_air_time[world, body]
        contact_time = current_contact_time[world, body]
        in_contact = contact_time > 0.0
        contacts += int(in_contact)
        min_duration = wp.min(min_duration, wp.where(in_contact, contact_time, air_time))
        overstay += wp.max(air_time - threshold, 0.0)
    reward = wp.where(contacts == 1, min_duration, wp.min(threshold, 0.0))
    return reward - wp.max(overstay_scale, 0.0) * overstay


def _feet_air_time_positive_biped_torch(
    current_air_time: torch.Tensor,
    current_contact_time: torch.Tensor,
    command: torch.Tensor,
    body_ids: torch.Tensor,
    *,
    threshold: float,
    overstay_scale: float,
) -> torch.Tensor:
    air_time = current_air_time[:, body_ids]
    contact_time = current_contact_time[:, body_ids]
    in_contact = contact_time > 0.0
    mode_time = torch.where(in_contact, contact_time, air_time)
    single_stance = in_contact.sum(dim=1) == 1
    reward = torch.where(single_stance, mode_time.amin(dim=1), 0.0).clamp(max=threshold)
    reward -= max(overstay_scale, 0.0) * (air_time - threshold).clamp(min=0.0).sum(dim=1)
    return reward * (command[:, :2].norm(dim=1) > 0.1)


@typed_term(torch=_feet_air_time_positive_biped_torch, warp=_feet_air_time_positive_biped)
def feet_air_time_positive_biped(
    feet: SubsetSelector,
    command: FieldSelector,
    threshold: float,
    overstay_scale: float,
    *,
    weight: float | Tunable = 1.0,
    scale: FieldSelector | None = None,
) -> Reward:
    """Shorter of the swing and stance times in single support, capped at a threshold.

    Zero for planar velocity commands of at most 0.1 m/s.

    Args:
        feet: The feet, selected from the contact sensor, such as ``contact_forces.bodies(".*FOOT")``.
        command: Velocity command ``(lin_vel_x, lin_vel_y, ang_vel_z)``, such as ``mdp2.commands.base_velocity``.
        threshold: Largest time [s] rewarded.
        overstay_scale: Penalty per second that a foot stays in the air past the threshold.
        weight: Weight of the reward, negative for a penalty.
        scale: Field of one value per world that multiplies the reward, such as a curriculum's ramp, or None.
    """


@wp.func
def _feet_air_time_variance(
    world: int,
    last_air_time: wp.array2d(dtype=float),
    last_contact_time: wp.array2d(dtype=float),
    command: wp.array2d(dtype=float),
    body_ids: wp.array(dtype=wp.int32),
    max_time: float,
) -> float:
    if wp.length(wp.vec2f(command[world, 0], command[world, 1])) <= 0.1:
        return 0.0

    count = body_ids.shape[0]
    mean = wp.vec2f()
    for k in range(count):
        body = body_ids[k]
        mean += wp.vec2f(wp.min(last_air_time[world, body], max_time), wp.min(last_contact_time[world, body], max_time))
    mean /= float(count)

    total = float(0.0)
    for k in range(count):
        body = body_ids[k]
        times = wp.vec2f(wp.min(last_air_time[world, body], max_time), wp.min(last_contact_time[world, body], max_time))
        total += wp.length_sq(times - mean)
    return total / float(count - 1)


def _feet_air_time_variance_torch(
    last_air_time: torch.Tensor,
    last_contact_time: torch.Tensor,
    command: torch.Tensor,
    body_ids: torch.Tensor,
    *,
    max_time: float,
) -> torch.Tensor:
    air_variance = last_air_time[:, body_ids].clamp(max=max_time).var(dim=1)
    contact_variance = last_contact_time[:, body_ids].clamp(max=max_time).var(dim=1)
    return (air_variance + contact_variance) * (command[:, :2].norm(dim=1) > 0.1)


def _validate_feet_air_time_variance(ctx: TermContext, **_params) -> None:
    if ctx.inputs["body_ids"].numel() < 2:
        raise ValueError("'feet_air_time_variance' needs at least two bodies to take a variance across feet.")


@typed_term(torch=_feet_air_time_variance_torch, warp=_feet_air_time_variance, init=_validate_feet_air_time_variance)
def feet_air_time_variance(
    feet: SubsetSelector,
    command: FieldSelector,
    max_time: float,
    *,
    weight: float | Tunable = 1.0,
    scale: FieldSelector | None = None,
) -> Reward:
    """Sum of the sample variances [s²] across the feet of their last swing and stance times.

    Zero for planar velocity commands of at most 0.1 m/s.

    Args:
        feet: The feet, at least two, selected from the contact sensor.
        command: Velocity command ``(lin_vel_x, lin_vel_y, ang_vel_z)``, such as ``mdp2.commands.base_velocity``.
        max_time: Cap [s] on each time before the variances are taken.
        weight: Weight of the reward, negative for a penalty.
        scale: Field of one value per world that multiplies the reward, such as a curriculum's ramp, or None.
    """


@wp.func
def _feet_slide(
    world: int,
    body_com_vel_w: wp.array2d(dtype=wp.spatial_vectorf),
    net_normal_forces_w_history: wp.array3d(dtype=wp.vec3f),
    body_ids: wp.array(dtype=wp.int32),
    aligned_sensor_ids: wp.array(dtype=float),
) -> float:
    speed = float(0.0)
    for k in range(body_ids.shape[0]):
        sensor_id = int(aligned_sensor_ids[k])
        touching = bool(False)
        for i in range(net_normal_forces_w_history.shape[1]):
            touching = touching or wp.length(net_normal_forces_w_history[world, i, sensor_id]) > 1.0
        if touching:
            velocity = wp.spatial_top(body_com_vel_w[world, body_ids[k]])
            speed += wp.length(wp.vec2f(velocity[0], velocity[1]))
    return speed


def _feet_slide_torch(
    body_com_vel_w: torch.Tensor,
    net_normal_forces_w_history: torch.Tensor,
    body_ids: torch.Tensor,
    aligned_sensor_ids: torch.Tensor,
) -> torch.Tensor:
    touching = contact_mask_torch(net_normal_forces_w_history, aligned_sensor_ids.long(), 1.0)
    return (body_com_vel_w[:, body_ids, :2].norm(dim=-1) * touching).sum(dim=1)


def _align_foot_contacts(ctx: TermContext) -> None:
    schema = ctx.scene_data.schema
    body_names = schema.entities[ctx.selectors["body_ids"].entity].names["bodies"]
    sensor_names = schema.entities[ctx.selectors["sensor_ids"].entity].names["bodies"]
    names = [body_names[index] for index in ctx.inputs["body_ids"].tolist()]
    sensor_by_name = {sensor_names[index]: index for index in ctx.inputs["sensor_ids"].tolist()}
    if set(names) != sensor_by_name.keys():
        raise ValueError("'feet_slide' needs matching articulation and contact sensor body names.")
    aligned = ctx.state["aligned_sensor_ids"]
    values = aligned.new_tensor([sensor_by_name[name] for name in names])
    # World configs that define the use differently share this state, which starts as NaN, so they must agree.
    if not aligned.isnan().all() and not torch.equal(aligned, values):
        raise ValueError("'feet_slide': the world configs of a use must select the same feet in the same order.")
    aligned.copy_(values)


@typed_term(
    torch=_feet_slide_torch,
    warp=_feet_slide,
    init=_align_foot_contacts,
    state={"aligned_sensor_ids": State(("body_ids",), initial=float("nan"), persistent=True)},
)
def feet_slide(
    feet: SubsetSelector,
    sensor_ids: SubsetSelector,
    net_normal_forces_w_history: FieldSelector,
    *,
    weight: float | Tunable = 1.0,
    scale: FieldSelector | None = None,
) -> Reward:
    """Sum of the planar speeds [m/s] of the feet whose normal contact force exceeded 1 N in the sensor history.

    Args:
        feet: The feet, selected from the robot.
        sensor_ids: The same feet by name, selected from the contact sensor.
        net_normal_forces_w_history: Normal force history of the contact sensor.
        weight: Weight of the reward, negative for a penalty.
        scale: Field of one value per world that multiplies the reward, such as a curriculum's ramp, or None.
    """


# Pose tracking.


@wp.func
def _position_command_error(
    world: int,
    command: wp.array2d(dtype=float),
    root_link_pose_w: wp.array(dtype=wp.transformf),
    body_link_pose_w: wp.array2d(dtype=wp.transformf),
    body_ids: wp.array(dtype=wp.int32),
) -> float:
    target_b = wp.vec3f(command[world, 0], command[world, 1], command[world, 2])
    target_w = wp.transform_point(root_link_pose_w[world], target_b)
    position = wp.transform_get_translation(body_link_pose_w[world, body_ids[0]])
    return wp.length(position - target_w)


def _position_command_error_torch(
    command: torch.Tensor, root_link_pose_w: torch.Tensor, body_link_pose_w: torch.Tensor, body_ids: torch.Tensor
) -> torch.Tensor:
    target = root_link_pose_w[:, :3] + math_utils.quat_apply(root_link_pose_w[:, 3:], command[:, :3])
    body = body_link_pose_w[:, body_ids][:, 0, :3]
    return (body - target).norm(dim=1)


@typed_term(torch=_position_command_error_torch, warp=_position_command_error)
def position_command_error(body: SubsetSelector, command: FieldSelector, *, record: bool | str = False) -> Quantity:
    """Distance [m] of a body from the position of a pose command.

    Args:
        body: The body to track, such as ``robot.bodies("ee_link")``; only the first one selected counts.
        command: Pose command ``(x, y, z, qx, qy, qz, qw)`` in the root frame.
        record: Whether to log the value at the end of each episode, or the tag to log it under.
    """


@wp.func
def _orientation_command_error(
    world: int,
    command: wp.array2d(dtype=float),
    root_link_pose_w: wp.array(dtype=wp.transformf),
    body_link_pose_w: wp.array2d(dtype=wp.transformf),
    body_ids: wp.array(dtype=wp.int32),
) -> float:
    target_b = wp.quatf(command[world, 3], command[world, 4], command[world, 5], command[world, 6])
    target_w = wp.transform_get_rotation(root_link_pose_w[world]) * target_b
    orientation = wp.transform_get_rotation(body_link_pose_w[world, body_ids[0]])
    return quat_error_magnitude(orientation, target_w)


def _orientation_command_error_torch(
    command: torch.Tensor, root_link_pose_w: torch.Tensor, body_link_pose_w: torch.Tensor, body_ids: torch.Tensor
) -> torch.Tensor:
    target = math_utils.quat_mul(root_link_pose_w[:, 3:], command[:, 3:])
    body = body_link_pose_w[:, body_ids][:, 0, 3:]
    return math_utils.quat_error_magnitude(body, target)


@typed_term(torch=_orientation_command_error_torch, warp=_orientation_command_error)
def orientation_command_error(body: SubsetSelector, command: FieldSelector, *, record: bool | str = False) -> Quantity:
    """Shortest angle [rad] of a body from the orientation of a pose command.

    Args:
        body: The body to track, such as ``robot.bodies("ee_link")``; only the first one selected counts.
        command: Pose command ``(x, y, z, qx, qy, qz, qw)`` in the root frame.
        record: Whether to log the value at the end of each episode, or the tag to log it under.
    """
