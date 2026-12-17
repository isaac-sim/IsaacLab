# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Filtered joint commands and geometric observations for Franka pouring."""

from __future__ import annotations

import warp as wp
from isaaclab_experimental.mdp2 import State, Term

from isaaclab_tasks.contrib.franka_pour.geometry import CUP_GRASP_HEIGHT, CUP_GRASP_TCP_QUAT_C

_GRASP_POINT = wp.constant(wp.vec3f(0.0, 0.0, CUP_GRASP_HEIGHT))
_GRASP_QUAT = wp.constant(wp.quatf(*CUP_GRASP_TCP_QUAT_C))


@wp.func
def _arm_delta(
    world: int,
    action: wp.array2d(dtype=float),
    joint_pos: wp.array2d(dtype=float),
    joint_pos_target: wp.array2d(dtype=float),
    joint_ids: wp.array(dtype=wp.int32),
    episode_length: wp.array(dtype=wp.int32),
    scale: float,
    alpha: float,
    delta: wp.array2d(dtype=float),
    filtered_step: wp.array(dtype=float),
) -> None:
    # Smooth once per control step, but apply the delta to the latest position at every physics step.
    step = float(episode_length[world])
    for i in range(joint_ids.shape[0]):
        if step != filtered_step[world]:
            delta[world, i] = wp.lerp(delta[world, i], scale * action[world, i], alpha)
        joint = joint_ids[i]
        joint_pos_target[world, joint] = joint_pos[world, joint] + delta[world, i]
    filtered_step[world] = step


arm_delta = Term(
    warp=_arm_delta,
    shape=("worlds", "joint_ids"),
    state={"delta": State(shape=("worlds", "joint_ids")), "filtered_step": State(initial=-1.0)},
)
"""Relative arm position commands [rad] with an exponential moving average."""


@wp.func
def _gripper(
    world: int,
    action: wp.array2d(dtype=float),
    joint_pos_target: wp.array2d(dtype=float),
    joint_ids: wp.array(dtype=wp.int32),
    open_position: float,
    close_position: float,
    alpha: float,
) -> None:
    # The reset event restores the finger command from the dataset, including any grasp preload.
    previous = joint_pos_target[world, joint_ids[0]]
    command = wp.where(action[world, 0] < 0.0, close_position, open_position)
    target = wp.lerp(previous, command, alpha)
    for i in range(joint_ids.shape[0]):
        joint_pos_target[world, joint_ids[i]] = target


gripper = Term(warp=_gripper, shape=("worlds", 1))
"""Symmetric finger target [m], filtered once per control step. Negative actions close the hand."""


@wp.func
def tcp_pose(hand_pose: wp.transformf, tcp_offset: wp.vec3f) -> wp.transformf:
    """Return the tool pose [m, xyzw] given a hand-frame offset [m]."""
    return wp.transformf(wp.transform_point(hand_pose, tcp_offset), wp.transform_get_rotation(hand_pose))


@wp.func
def _canonical(quat: wp.quatf) -> wp.quatf:
    return wp.where(quat[3] < 0.0, -quat, quat)


@wp.func
def grasp_error(cup_pose: wp.transformf, tcp_pose: wp.transformf) -> wp.quatf:
    """Return the TCP orientation relative to the nearest of four equivalent cup-side grasp frames."""
    relative = wp.quat_inverse(wp.transform_get_rotation(cup_pose)) * wp.transform_get_rotation(tcp_pose)
    nearest = wp.quat_inverse(_GRASP_QUAT) * relative
    for side in range(1, 4):
        turn = wp.quat_from_axis_angle(wp.vec3f(0.0, 0.0, 1.0), float(side) * 0.5 * wp.pi)
        error = wp.quat_inverse(turn * _GRASP_QUAT) * relative
        # The absolute scalar component is the cosine of half the angle to this grasp.
        if wp.abs(error[3]) > wp.abs(nearest[3]):
            nearest = error
    return _canonical(nearest)


@wp.func
def _pose_element(pose: wp.transformf, element: int) -> float:
    if element < 3:
        return wp.transform_get_translation(pose)[element]
    return _canonical(wp.transform_get_rotation(pose))[element - 3]


@wp.func
def _tool_pose(
    world: int,
    element: int,
    body_link_pose_w: wp.array2d(dtype=wp.transformf),
    body_ids: wp.array(dtype=wp.int32),
    root_link_pose_w: wp.array(dtype=wp.transformf),
    tcp_offset: wp.vec3f,
) -> float:
    hand = wp.transform_inverse(root_link_pose_w[world]) * body_link_pose_w[world, body_ids[0]]
    return _pose_element(tcp_pose(hand, tcp_offset), element)


tool_pose = Term(warp=_tool_pose, shape=("worlds", 7))
"""Tool pose [m, xyzw] in the robot base frame."""


@wp.func
def _cup_pose(
    world: int, element: int, pose_w: wp.array(dtype=wp.transformf), env_origins: wp.array(dtype=wp.vec3f)
) -> float:
    pose = pose_w[world]
    local = wp.transformf(
        wp.transform_get_translation(pose) - env_origins[world], wp.normalize(wp.transform_get_rotation(pose))
    )
    return _pose_element(local, element)


cup_pose = Term(warp=_cup_pose, shape=("worlds", 7))
"""Cup pose [m, xyzw] in the environment frame."""


@wp.func
def _tcp_to_grasp(
    world: int,
    element: int,
    body_link_pose_w: wp.array2d(dtype=wp.transformf),
    body_ids: wp.array(dtype=wp.int32),
    cup_pose_w: wp.array(dtype=wp.transformf),
    tcp_offset: wp.vec3f,
) -> float:
    tool = wp.transform_point(body_link_pose_w[world, body_ids[0]], tcp_offset)
    return (_GRASP_POINT - wp.transform_point(wp.transform_inverse(cup_pose_w[world]), tool))[element]


tcp_to_grasp = Term(warp=_tcp_to_grasp, shape=("worlds", 3))
"""Offset from the TCP to the grasp point in the source cup frame [m]."""


@wp.func
def _grasp_to_tcp_quat(
    world: int,
    element: int,
    body_link_pose_w: wp.array2d(dtype=wp.transformf),
    body_ids: wp.array(dtype=wp.int32),
    cup_pose_w: wp.array(dtype=wp.transformf),
) -> float:
    return grasp_error(cup_pose_w[world], body_link_pose_w[world, body_ids[0]])[element]


grasp_to_tcp_quat = Term(warp=_grasp_to_tcp_quat, shape=("worlds", 4))
"""Canonical orientation error of the tool relative to the nearest grasp."""


@wp.func
def _target_position(
    world: int, element: int, cup_pose_w: wp.array(dtype=wp.transformf), target_pose_w: wp.array(dtype=wp.transformf)
) -> float:
    return wp.transform_get_translation(wp.transform_inverse(cup_pose_w[world]) * target_pose_w[world])[element]


target_position = Term(warp=_target_position, shape=("worlds", 3))
"""Receiver position in the source cup frame [m]."""


@wp.func
def _contact(
    world: int,
    finger: int,
    joint_pos: wp.array2d(dtype=float),
    joint_pos_target: wp.array2d(dtype=float),
    joint_ids: wp.array(dtype=wp.int32),
) -> float:
    joint = joint_ids[finger]
    return wp.max(0.0, joint_pos[world, joint] - joint_pos_target[world, joint])


contact = Term(warp=_contact, shape=("worlds", "joint_ids"))
"""Finger deflection against the position command [m]."""


@wp.func
def _time_remaining(
    world: int, episode_length: wp.array(dtype=wp.int32), episode_length_s: float, step_dt: float
) -> float:
    return wp.max(0.0, 1.0 - float(episode_length[world]) * step_dt / episode_length_s)


time_remaining = Term(warp=_time_remaining)
"""Fraction of the episode remaining for an episode duration and step size in [s]."""
