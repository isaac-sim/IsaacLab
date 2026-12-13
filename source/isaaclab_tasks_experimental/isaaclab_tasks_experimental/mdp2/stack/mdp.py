# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Terms of the stack task: the generators of its start states, and the conditions of a stack.

Poses are ``wp.transformf`` with ``(x, y, z, w)`` quaternions, in the world frame. The tool is the point between the
fingertips, ``tool_offset`` in the frame of the hand.
"""

from __future__ import annotations

import warp as wp
from isaaclab_experimental.mdp2 import State, Term

GRIPPER_RANGE = wp.constant(1.0e6)


@wp.func
def _tool(body_link_pose_w: wp.array2d(dtype=wp.transformf), world: int, body: int, tool_offset: wp.vec3f) -> wp.vec3f:
    return wp.transform_point(body_link_pose_w[world, body], tool_offset)


@wp.func
def _yaw(pose: wp.transformf) -> float:
    """Return the heading of a frame about the vertical, from its x-axis."""
    axis = wp.transform_vector(pose, wp.vec3f(1.0, 0.0, 0.0))
    return wp.atan2(axis[1], axis[0])


@wp.func
def _random_yaw(rng: wp.int32, offset: int, yaw: float, yaw_range: float) -> wp.quatf:
    angle = yaw + wp.randf(wp.rand_init(rng, offset), -yaw_range, yaw_range)
    return wp.quat_from_axis_angle(wp.vec3f(0.0, 0.0, 1.0), angle)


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
):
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


# Start states.


@wp.func
def _hold_joints(
    world: int,
    joint_pos: wp.array2d(dtype=float),
    joint_pos_target: wp.array2d(dtype=float),
    joint_ids: wp.array(dtype=wp.int32),
    offset: float,
):
    for k in range(joint_ids.shape[0]):
        joint_pos_target[world, joint_ids[k]] = joint_pos[world, joint_ids[k]] + offset


hold_joints = Term(warp=_hold_joints)
"""Set the position targets of the ``joint_ids`` joints to their positions plus ``offset``, so that a generator's
state holds while it settles, and fingers with a negative offset squeeze what they grasp."""


@wp.func
def _place_under_tool(
    world: int,
    object_pose_w: wp.array(dtype=wp.transformf),
    object_vel_w: wp.array(dtype=wp.spatial_vectorf),
    body_link_pose_w: wp.array2d(dtype=wp.transformf),
    env_origins: wp.array(dtype=wp.vec3f),
    body_ids: wp.array(dtype=wp.int32),
    tool_offset: wp.vec3f,
    height: float,
    xy_range: float,
    yaw_range: float,
    rng: wp.int32,
):
    hand = body_link_pose_w[world, body_ids[0]]
    tool = wp.transform_point(hand, tool_offset)
    x = tool[0] + wp.randf(wp.rand_init(rng, 0), -xy_range, xy_range)
    y = tool[1] + wp.randf(wp.rand_init(rng, 1), -xy_range, xy_range)
    position = wp.vec3f(x, y, env_origins[world][2] + height)
    object_pose_w[world] = wp.transformf(position, _random_yaw(rng, 2, _yaw(hand), yaw_range))
    object_vel_w[world] = wp.spatial_vectorf()


place_under_tool = Term(warp=_place_under_tool, random=True)
"""Place the object at rest below the tool, at ``height`` above the environment origin [m], within ``xy_range`` of
the tool horizontally [m] and turned by up to ``yaw_range`` [rad] from the hand's heading. The event must ask for a
commit, to read the body pose that the joint reset gave."""


@wp.func
def _place_on(
    world: int,
    object_pose_w: wp.array(dtype=wp.transformf),
    object_vel_w: wp.array(dtype=wp.spatial_vectorf),
    support_pose_w: wp.array(dtype=wp.transformf),
    height: float,
    xy_range: float,
    yaw_range: float,
    rng: wp.int32,
):
    support = wp.transform_get_translation(support_pose_w[world])
    heading = _yaw(support_pose_w[world])
    x = support[0] + wp.randf(wp.rand_init(rng, 0), -xy_range, xy_range)
    y = support[1] + wp.randf(wp.rand_init(rng, 1), -xy_range, xy_range)
    position = wp.vec3f(x, y, support[2] + height)
    object_pose_w[world] = wp.transformf(position, _random_yaw(rng, 2, heading, yaw_range))
    object_vel_w[world] = wp.spatial_vectorf()


place_on = Term(warp=_place_on, random=True)
"""Place the object at rest on the support, ``height`` above it [m], within ``xy_range`` of it horizontally [m] and
turned by up to ``yaw_range`` [rad] from the support's heading."""


# Criteria of valid start states: terminations of the generators, true where a state is invalid.


@wp.func
def _tool_outside(
    world: int,
    body_link_pose_w: wp.array2d(dtype=wp.transformf),
    env_origins: wp.array(dtype=wp.vec3f),
    body_ids: wp.array(dtype=wp.int32),
    tool_offset: wp.vec3f,
    max_tilt: float,
    tool_range: wp.types.matrix(shape=(3, 2), dtype=wp.float32),
) -> bool:
    pose = body_link_pose_w[world, body_ids[0]]
    down = wp.transform_vector(pose, wp.vec3f(0.0, 0.0, 1.0))
    tool = _tool(body_link_pose_w, world, body_ids[0], tool_offset) - env_origins[world]
    outside = down[2] > -wp.cos(max_tilt)
    for axis in range(3):
        outside = outside or tool[axis] < tool_range[axis, 0] or tool[axis] > tool_range[axis, 1]
    return outside


tool_outside = Term(warp=_tool_outside)
"""Whether the tool is outside ``tool_range``, ``((x_min, x_max), (y_min, y_max), (z_min, z_max))`` from the
environment origin [m], or the hand tilts more than ``max_tilt`` [rad] from pointing down."""


@wp.func
def _crowded_pair(a: wp.vec3f, b: wp.vec3f, min_distance: float, size: float) -> bool:
    offset = a - b
    return wp.abs(offset[2]) < 0.5 * size and wp.length(wp.vec2f(offset[0], offset[1])) < min_distance


@wp.func
def _cubes_crowded(
    world: int,
    cube_1_pose_w: wp.array(dtype=wp.transformf),
    cube_2_pose_w: wp.array(dtype=wp.transformf),
    cube_3_pose_w: wp.array(dtype=wp.transformf),
    min_distance: float,
    size: float,
) -> bool:
    a = wp.transform_get_translation(cube_1_pose_w[world])
    b = wp.transform_get_translation(cube_2_pose_w[world])
    c = wp.transform_get_translation(cube_3_pose_w[world])
    return (
        _crowded_pair(a, b, min_distance, size)
        or _crowded_pair(a, c, min_distance, size)
        or _crowded_pair(b, c, min_distance, size)
    )


cubes_crowded = Term(warp=_cubes_crowded)
"""Whether two cubes of edge ``size`` [m] side by side, less than half of ``size`` apart vertically, are closer than
``min_distance`` horizontally [m], too close to grasp one of them."""


@wp.func
def _moving(
    world: int,
    cube_1_vel_w: wp.array(dtype=wp.spatial_vectorf),
    cube_2_vel_w: wp.array(dtype=wp.spatial_vectorf),
    cube_3_vel_w: wp.array(dtype=wp.spatial_vectorf),
    joint_vel: wp.array2d(dtype=float),
    episode_length: wp.array(dtype=wp.int32),
    max_speed: float,
    max_joint_speed: float,
    after_steps: int,
) -> bool:
    if episode_length[world] < after_steps:
        return False
    moving = (
        wp.length(wp.spatial_top(cube_1_vel_w[world])) > max_speed
        or wp.length(wp.spatial_top(cube_2_vel_w[world])) > max_speed
        or wp.length(wp.spatial_top(cube_3_vel_w[world])) > max_speed
    )
    for j in range(joint_vel.shape[1]):
        moving = moving or wp.abs(joint_vel[world, j]) > max_joint_speed
    return moving


moving = Term(warp=_moving)
"""Whether a cube moves faster than ``max_speed`` [m/s] or a joint faster than ``max_joint_speed`` [rad/s or m/s] from
``after_steps`` steps into the episode on: a start state that does not hold still once its contacts settle is invalid,
such as one where the hand pushes a cube or a cube slips from the grasp."""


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
"""Pose of the cube in ``role`` relative to the robot's root [m]: position, then quaternion. The roles follow the
stack: the base, 0, is the top of the tower, the next, 1, is the cube to stack on it, and the spare, 2, is the
other, so that each placement looks the same."""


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
