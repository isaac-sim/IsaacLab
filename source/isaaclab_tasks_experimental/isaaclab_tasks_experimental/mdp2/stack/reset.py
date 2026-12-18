# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Generate and validate starting states for the stack task."""

from __future__ import annotations

import warp as wp
from isaaclab_experimental.mdp2 import Term


@wp.func
def _yaw(pose: wp.transformf) -> float:
    """Return the heading of a frame about the vertical, from its x-axis."""
    axis = wp.transform_vector(pose, wp.vec3f(1.0, 0.0, 0.0))
    return wp.atan2(axis[1], axis[0])


@wp.func
def _random_yaw(rng: wp.int32, offset: int, yaw: float, yaw_range: float) -> wp.quatf:
    angle = yaw + wp.randf(wp.rand_init(rng, offset), -yaw_range, yaw_range)
    return wp.quat_from_axis_angle(wp.vec3f(0.0, 0.0, 1.0), angle)


@wp.func
def _hold_joints(
    world: int,
    joint_pos: wp.array2d(dtype=float),
    joint_pos_target: wp.array2d(dtype=float),
    joint_ids: wp.array(dtype=wp.int32),
    offset: float,
) -> None:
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
) -> None:
    hand = body_link_pose_w[world, body_ids[0]]
    tool = wp.transform_point(hand, tool_offset)
    x = tool[0] + wp.randf(wp.rand_init(rng, 0), -xy_range, xy_range)
    y = tool[1] + wp.randf(wp.rand_init(rng, 1), -xy_range, xy_range)
    position = wp.vec3f(x, y, env_origins[world][2] + height)
    object_pose_w[world] = wp.transformf(position, _random_yaw(rng, 2, _yaw(hand), yaw_range))
    object_vel_w[world] = wp.spatial_vectorf()


place_under_tool = Term(warp=_place_under_tool, random=True)
"""Place the object at rest below the tool, at ``height`` above the environment origin [m], within ``xy_range`` of
the tool horizontally [m] and turned by up to ``yaw_range`` [rad] from the hand's heading. It reads the body pose
that the joint reset gave, so it needs a commit before it, which ``Event.commit=None`` infers."""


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
) -> None:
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
    tool = wp.transform_point(body_link_pose_w[world, body_ids[0]], tool_offset) - env_origins[world]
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
