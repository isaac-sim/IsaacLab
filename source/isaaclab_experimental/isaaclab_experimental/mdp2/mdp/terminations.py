# Copyright (c) 2022-2027, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Termination terms, the MDP2 counterparts of :mod:`isaaclab.envs.mdp.terminations`.

Each term returns whether to end each world's episode. Time-outs are :class:`~isaaclab_experimental.mdp2.TimeLimit`.
"""

from __future__ import annotations

import torch
import warp as wp

from ..config import Entity, FieldSelector, SubsetSelector, Termination, typed_term
from .observations import projected_gravity_b, projected_gravity_torch
from .rewards import contact_count, contact_mask_torch

# Episode.


@wp.func
def _is_positive(world: int, value: wp.array(dtype=float)) -> bool:
    return value[world] > 0.0


def _is_positive_torch(value: torch.Tensor) -> torch.Tensor:
    return value > 0.0


@typed_term(torch=_is_positive_torch, warp=_is_positive)
def is_positive(value: FieldSelector) -> Termination:
    """Whether a value per world is positive.

    Args:
        value: The value, such as a quantity.
    """


@wp.func
def _is_true(world: int, value: wp.array(dtype=wp.bool)) -> bool:
    return value[world]


def _is_true_torch(value: torch.Tensor) -> torch.Tensor:
    return value


@typed_term(torch=_is_true_torch, warp=_is_true)
def is_true(value: FieldSelector) -> Termination:
    """One flag per world, passed through as the termination.

    Args:
        value: The flag, such as whether the task is done, ``mdp2.progress.done``.
    """


# Joint state.


@wp.func
def _joint_pos_out_of_bounds(
    world: int, joint_pos: wp.array2d(dtype=float), joint_ids: wp.array(dtype=wp.int32), bounds: wp.vec2f
) -> bool:
    outside = bool(False)
    for k in range(joint_ids.shape[0]):
        position = joint_pos[world, joint_ids[k]]
        outside = outside or position < bounds[0] or position > bounds[1]
    return outside


def _joint_pos_out_of_bounds_torch(
    joint_pos: torch.Tensor, joint_ids: torch.Tensor, *, bounds: tuple[float, float]
) -> torch.Tensor:
    position = joint_pos[:, joint_ids]
    return ((position < bounds[0]) | (position > bounds[1])).any(-1)


@typed_term(torch=_joint_pos_out_of_bounds_torch, warp=_joint_pos_out_of_bounds)
def joint_pos_out_of_bounds(joints: Entity | SubsetSelector, bounds: tuple[float, float]) -> Termination:
    """Whether a joint position is outside ``bounds``.

    Args:
        joints: The joints to check, or an entity for all of its joints.
        bounds: Lower and upper joint position [m or rad, depending on joint type].
    """


@wp.func
def _joint_vel_out_of_limit(
    world: int,
    joint_vel: wp.array2d(dtype=float),
    soft_joint_vel_limits: wp.array2d(dtype=float),
    joint_ids: wp.array(dtype=wp.int32),
) -> bool:
    outside = bool(False)
    for k in range(joint_ids.shape[0]):
        j = joint_ids[k]
        outside = outside or wp.abs(joint_vel[world, j]) > soft_joint_vel_limits[world, j]
    return outside


def _joint_vel_out_of_limit_torch(
    joint_vel: torch.Tensor, soft_joint_vel_limits: torch.Tensor, joint_ids: torch.Tensor
) -> torch.Tensor:
    return (joint_vel[:, joint_ids].abs() > soft_joint_vel_limits[:, joint_ids]).any(-1)


@typed_term(torch=_joint_vel_out_of_limit_torch, warp=_joint_vel_out_of_limit)
def joint_vel_out_of_limit(joints: Entity | SubsetSelector) -> Termination:
    """Whether a joint speed exceeds its soft velocity limit.

    Args:
        joints: The joints to check, or an entity for all of its joints.
    """


# Root state.


@wp.func
def _root_height_below_minimum(
    world: int, root_link_pose_w: wp.array(dtype=wp.transformf), minimum_height: float
) -> bool:
    return wp.transform_get_translation(root_link_pose_w[world])[2] < minimum_height


@typed_term(
    torch=lambda root_link_pose_w, *, minimum_height: root_link_pose_w[:, 2] < minimum_height,
    warp=_root_height_below_minimum,
)
def root_height_below_minimum(entity: Entity, minimum_height: float) -> Termination:
    """Whether the root is below a minimum height, in the world frame.

    Args:
        entity: The entity whose root to check.
        minimum_height: Minimum height [m] above the world's zero height, not above the terrain.
    """


@wp.func
def _bad_orientation(
    world: int,
    root_link_pose_w: wp.array(dtype=wp.transformf),
    gravity_w: wp.array(dtype=wp.vec3f),
    limit_angle: float,
) -> bool:
    gravity = projected_gravity_b(world, root_link_pose_w, gravity_w)
    return wp.acos(-gravity[2]) > limit_angle


def _bad_orientation_torch(
    root_link_pose_w: torch.Tensor, gravity_w: torch.Tensor, *, limit_angle: float
) -> torch.Tensor:
    gravity = projected_gravity_torch(root_link_pose_w, gravity_w)
    # Rounding can push the cosine just past -1 for an upside-down root, where acos is NaN; wp.acos clamps it.
    return torch.acos((-gravity[:, 2]).clamp(-1.0, 1.0)) > limit_angle


@typed_term(torch=_bad_orientation_torch, warp=_bad_orientation)
def bad_orientation(entity: Entity, limit_angle: float) -> Termination:
    """Whether the root is tilted too far from upright.

    Args:
        entity: The entity whose root to check.
        limit_angle: Largest tilt [rad] allowed.
    """


# Contacts.


@wp.func
def _illegal_contact(
    world: int,
    net_normal_forces_w_history: wp.array3d(dtype=wp.vec3f),
    body_ids: wp.array(dtype=wp.int32),
    threshold: float,
) -> bool:
    return contact_count(world, net_normal_forces_w_history, body_ids, threshold) > 0


def _illegal_contact_torch(
    net_normal_forces_w_history: torch.Tensor, body_ids: torch.Tensor, *, threshold: float
) -> torch.Tensor:
    return contact_mask_torch(net_normal_forces_w_history, body_ids, threshold).any(-1)


@typed_term(torch=_illegal_contact_torch, warp=_illegal_contact)
def illegal_contact(bodies: Entity | SubsetSelector, threshold: float) -> Termination:
    """Whether a normal contact force on a body exceeded a threshold in the sensor history.

    Args:
        bodies: The contact sensor's bodies to check, or the sensor for all of its bodies.
        threshold: Force [N] above which a body counts as in contact.
    """


@wp.func
def _pose_command_success(
    world: int,
    position_error: wp.array(dtype=float),
    orientation_error: wp.array(dtype=float),
    position_threshold: float,
    orientation_threshold: float,
) -> bool:
    return position_error[world] < position_threshold and orientation_error[world] < orientation_threshold


@typed_term(
    torch=lambda position_error, orientation_error, *, position_threshold, orientation_threshold: (
        (position_error < position_threshold) & (orientation_error < orientation_threshold)
    ),
    warp=_pose_command_success,
)
def pose_command_success(
    position_error: FieldSelector,
    orientation_error: FieldSelector,
    position_threshold: float,
    orientation_threshold: float,
) -> Termination:
    """Whether the position and orientation errors are both below their thresholds.

    Args:
        position_error: Position error [m], such as a :func:`position_command_error` quantity.
        orientation_error: Orientation error [rad], such as an :func:`orientation_command_error` quantity.
        position_threshold: Position error [m] to stay below.
        orientation_threshold: Orientation error [rad] to stay below.
    """
