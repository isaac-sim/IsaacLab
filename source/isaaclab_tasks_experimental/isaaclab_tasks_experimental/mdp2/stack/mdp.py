# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Actions, observations, and success conditions for the stack task.

Poses are ``wp.transformf`` with ``(x, y, z, w)`` quaternions, in the world frame. The tool is the point between the
fingertips, ``tool_offset`` in the frame of the hand.
"""

from __future__ import annotations

import warp as wp
from isaaclab_experimental.mdp2 import State, Term

GRIPPER_RANGE = wp.constant(1.0e6)


# Actions.


@wp.func
def _latched_gripper(
    world: int,
    action: wp.array2d(dtype=float),
    joint_pos: wp.array2d(dtype=float),
    joint_pos_target: wp.array2d(dtype=float),
    joint_ids: wp.array(dtype=wp.int32),
    open_position: float,
    close_position: float,
    band: float,
    closed: wp.array(dtype=float),
) -> None:
    if closed[world] < 0.0:
        opening = wp.abs(joint_pos[world, joint_ids[0]] - close_position)
        closed[world] = wp.where(opening < 0.9 * wp.abs(open_position - close_position), 1.0, 0.0)
    if action[world, 0] < -band:
        closed[world] = 1.0
    elif action[world, 0] > band:
        closed[world] = 0.0
    target = wp.where(closed[world] > 0.5, close_position, open_position)
    for joint in range(joint_ids.shape[0]):
        joint_pos_target[world, joint_ids[joint]] = target


latched_gripper = Term(warp=_latched_gripper, shape=("worlds", 1), state={"closed": State(initial=-1.0)})
"""A gripper that closes where the action is below ``-band``, opens where it is above ``band``, and otherwise keeps
its last command, so that exploration noise about zero does not chatter it. An episode starts with the command that
the fingers' opening shows. Bind ``joint_pos_target`` as an output."""


# The stack.


@wp.func
def _on(upper: wp.transformf, lower: wp.transformf, size: float, xy_tolerance: float, z_tolerance: float) -> bool:
    offset = wp.transform_get_translation(upper) - wp.transform_get_translation(lower)
    return wp.length(wp.vec2f(offset[0], offset[1])) < xy_tolerance and wp.abs(offset[2] - size) < z_tolerance


@wp.func
def _released(
    world: int,
    cube_1_vel_w: wp.array(dtype=wp.spatial_vectorf),
    cube_2_vel_w: wp.array(dtype=wp.spatial_vectorf),
    cube_3_vel_w: wp.array(dtype=wp.spatial_vectorf),
    joint_pos: wp.array2d(dtype=float),
    joint_ids: wp.array(dtype=wp.int32),
    max_speed: float,
    min_opening: float,
) -> float:
    still = (
        wp.length(wp.spatial_top(cube_1_vel_w[world])) < max_speed
        and wp.length(wp.spatial_top(cube_2_vel_w[world])) < max_speed
        and wp.length(wp.spatial_top(cube_3_vel_w[world])) < max_speed
    )
    opening = float(GRIPPER_RANGE)
    for k in range(joint_ids.shape[0]):
        opening = wp.min(opening, joint_pos[world, joint_ids[k]])
    return wp.where(still and opening > min_opening, 1.0, 0.0)


@wp.func
def _tower(
    world: int,
    cube_1_pose_w: wp.array(dtype=wp.transformf),
    cube_2_pose_w: wp.array(dtype=wp.transformf),
    cube_3_pose_w: wp.array(dtype=wp.transformf),
    cube_1_vel_w: wp.array(dtype=wp.spatial_vectorf),
    cube_2_vel_w: wp.array(dtype=wp.spatial_vectorf),
    cube_3_vel_w: wp.array(dtype=wp.spatial_vectorf),
    joint_pos: wp.array2d(dtype=float),
    joint_ids: wp.array(dtype=wp.int32),
    size: float,
    xy_tolerance: float,
    z_tolerance: float,
    max_speed: float,
    min_opening: float,
) -> float:
    built = _on(cube_2_pose_w[world], cube_1_pose_w[world], size, xy_tolerance, z_tolerance) and _on(
        cube_3_pose_w[world], cube_2_pose_w[world], size, xy_tolerance, z_tolerance
    )
    return wp.where(
        built,
        _released(world, cube_1_vel_w, cube_2_vel_w, cube_3_vel_w, joint_pos, joint_ids, max_speed, min_opening),
        0.0,
    )


tower = Term(warp=_tower)
"""One where the cubes stand as a tower, the second on the first and the third on the second, each centered on the
one below within ``xy_tolerance`` [m] and one cube ``size`` above it within ``z_tolerance`` [m], every cube slower than
``max_speed`` [m/s] and the ``joint_ids`` fingers opened past ``min_opening`` [m]: the tower stands on its own."""


@wp.func
def _out_of_workspace(
    world: int,
    cube_1_pose_w: wp.array(dtype=wp.transformf),
    cube_2_pose_w: wp.array(dtype=wp.transformf),
    cube_3_pose_w: wp.array(dtype=wp.transformf),
    env_origins: wp.array(dtype=wp.vec3f),
    workspace: wp.types.matrix(shape=(3, 2), dtype=wp.float32),
) -> bool:
    outside = bool(False)
    for cube in range(3):
        pose = cube_1_pose_w[world]
        if cube == 1:
            pose = cube_2_pose_w[world]
        if cube == 2:
            pose = cube_3_pose_w[world]
        position = wp.transform_get_translation(pose) - env_origins[world]
        for axis in range(3):
            outside = outside or position[axis] < workspace[axis, 0] or position[axis] > workspace[axis, 1]
    return outside


out_of_workspace = Term(warp=_out_of_workspace)
"""Whether a cube left ``workspace``, ``((x_min, x_max), (y_min, y_max), (z_min, z_max))`` from the environment
origin [m], such as one that fell off the table."""


# Observations.


@wp.func
def _cube_in_role(
    world: int,
    role: int,
    cube_1_pose_w: wp.array(dtype=wp.transformf),
    cube_2_pose_w: wp.array(dtype=wp.transformf),
    cube_3_pose_w: wp.array(dtype=wp.transformf),
    placed: wp.array(dtype=float),
) -> wp.transformf:
    # Placement precedes release. Keep cube 3 as the target through the final grasp and release.
    cube = (wp.where(placed[world] > 0.5, 1, 0) + role) % 3
    if cube == 0:
        return cube_1_pose_w[world]
    if cube == 1:
        return cube_2_pose_w[world]
    return cube_3_pose_w[world]


@wp.func
def _cube_pose_b(
    world: int,
    element: int,
    root_link_pose_w: wp.array(dtype=wp.transformf),
    cube_1_pose_w: wp.array(dtype=wp.transformf),
    cube_2_pose_w: wp.array(dtype=wp.transformf),
    cube_3_pose_w: wp.array(dtype=wp.transformf),
    placed: wp.array(dtype=float),
    role: int,
) -> float:
    cube = _cube_in_role(world, role, cube_1_pose_w, cube_2_pose_w, cube_3_pose_w, placed)
    pose = wp.transform_inverse(root_link_pose_w[world]) * cube
    if element < 3:
        return wp.transform_get_translation(pose)[element]
    return wp.transform_get_rotation(pose)[element - 3]


cube_pose_b = Term(warp=_cube_pose_b, shape=("worlds", 7))
"""Cube pose in the robot root frame: position (x, y, z) in metres and unit quaternion (x, y, z, w).

Roles identify the support, target and spare cubes for the current placement. They advance once, when cube 2
rests on cube 1. Cube 2 remains the support for cube 3 through release and the final hold.
"""


@wp.func
def _tool_to_cube(
    world: int,
    element: int,
    body_link_pose_w: wp.array2d(dtype=wp.transformf),
    cube_1_pose_w: wp.array(dtype=wp.transformf),
    cube_2_pose_w: wp.array(dtype=wp.transformf),
    cube_3_pose_w: wp.array(dtype=wp.transformf),
    placed: wp.array(dtype=float),
    body_ids: wp.array(dtype=wp.int32),
    tool_offset: wp.vec3f,
    role: int,
) -> float:
    cube = _cube_in_role(world, role, cube_1_pose_w, cube_2_pose_w, cube_3_pose_w, placed)
    tool = wp.transform_point(body_link_pose_w[world, body_ids[0]], tool_offset)
    return (wp.transform_get_translation(cube) - tool)[element]


tool_to_cube = Term(warp=_tool_to_cube, shape=("worlds", 3))
"""Position of the cube in ``role``, as :data:`cube_pose_b` names them, relative to the tool [m], in the world
frame."""


@wp.func
def _cube_offset(
    world: int,
    element: int,
    cube_1_pose_w: wp.array(dtype=wp.transformf),
    cube_2_pose_w: wp.array(dtype=wp.transformf),
    cube_3_pose_w: wp.array(dtype=wp.transformf),
    placed: wp.array(dtype=float),
    role: int,
    base_role: int,
) -> float:
    cube = _cube_in_role(world, role, cube_1_pose_w, cube_2_pose_w, cube_3_pose_w, placed)
    base = _cube_in_role(world, base_role, cube_1_pose_w, cube_2_pose_w, cube_3_pose_w, placed)
    return (wp.transform_get_translation(cube) - wp.transform_get_translation(base))[element]


cube_offset = Term(warp=_cube_offset, shape=("worlds", 3))
"""Position of the cube in ``role`` relative to the cube in ``base_role``, as :data:`cube_pose_b` names them [m], in
the world frame."""


# Progress.


@wp.func
def _placed(
    world: int,
    cube_1_pose_w: wp.array(dtype=wp.transformf),
    cube_2_pose_w: wp.array(dtype=wp.transformf),
    cube_3_pose_w: wp.array(dtype=wp.transformf),
    size: float,
    xy_tolerance: float,
    z_tolerance: float,
) -> float:
    if not _on(cube_2_pose_w[world], cube_1_pose_w[world], size, xy_tolerance, z_tolerance):
        return 0.0
    return wp.where(_on(cube_3_pose_w[world], cube_2_pose_w[world], size, xy_tolerance, z_tolerance), 2.0, 1.0)


placed = Term(warp=_placed)
"""The number of cubes standing in the tower on the first cube: the second on the first, then the third on the
second."""
