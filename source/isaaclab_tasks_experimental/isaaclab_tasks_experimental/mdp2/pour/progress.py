# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Local curriculum outcomes and grasp-loss history for Franka pouring."""

from __future__ import annotations

import warp as wp
from isaaclab_experimental.mdp2 import Implementation, State, Term

from isaaclab.utils.warp.math import quat_error_magnitude

from isaaclab_tasks.contrib.franka_pour.geometry import CUP_GRASP_HEIGHT, SOURCE_CUP_GEOMETRY, TARGET_CUP_GEOMETRY

from .policy import grasp_error, tcp_pose

_GRASP_WIDTH = wp.constant(2.0 * SOURCE_CUP_GEOMETRY.outer_half_extents[1])
_MOUTH = wp.constant(wp.vec3f(0.0, 0.0, SOURCE_CUP_GEOMETRY.rim_height))
_RIM_HEIGHT = wp.constant(TARGET_CUP_GEOMETRY.rim_height)
_GRASP_POINT = wp.constant(wp.vec3f(0.0, 0.0, CUP_GRASP_HEIGHT))


@wp.func
def _proximity(distance: float, radius: float) -> float:
    x = wp.clamp(1.0 - distance / radius, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


@wp.func
def _potential(
    cup: wp.transformf,
    target: wp.transformf,
    tool: wp.transformf,
    distance: float,
    lift: float,
    width: float,
    command: float,
    contact: float,
) -> float:
    # Approach with an open hand. The opening bonus disappears at the grasp pose.
    angle = quat_error_magnitude(grasp_error(cup, tool), wp.quat_identity())
    pose = (1.0 - wp.tanh(distance / 0.2)) * (1.0 - 0.5 * wp.tanh(angle / 0.75))
    opening = wp.clamp((width - _GRASP_WIDTH) / (0.08 - _GRASP_WIDTH), 0.0, 1.0)
    approach = pose + 0.15 * (1.0 - pose) * opening

    # Both the measured closure and the commanded preload must support a physical grasp.
    preload = wp.clamp((0.04 - command) / (0.04 - 0.024), 0.0, 1.0)
    grasp = _proximity(distance, 0.025) * wp.min(1.0 - opening, preload) * contact
    grasp_lift = grasp * (0.4 + 0.6 * wp.clamp(lift / 0.1, 0.0, 1.0))

    # A tilted cup earns progress only with its mouth above and near the receiver.
    offset = wp.transform_point(cup, _MOUTH) - wp.transform_get_translation(target)
    radius = wp.length(wp.vec2f(offset[0], offset[1]))
    clearance = wp.clamp((offset[2] - _RIM_HEIGHT) / 0.15, 0.0, 1.0)
    alignment = 1.0 - wp.tanh(radius / 0.2)
    axis = wp.transform_vector(cup, wp.vec3f(0.0, 0.0, 1.0))
    tilt = wp.acos(wp.clamp(axis[2], -1.0, 1.0)) / wp.radians(140.0)
    aligned_tilt = _proximity(radius, 0.15) * wp.min(tilt, 1.0)
    return 0.20 * approach + grasp_lift * (0.30 + 0.25 * clearance * (alignment + aligned_tilt))


@wp.func
def _learning(
    world: int,
    success: wp.array(dtype=float),
    failure: wp.array(dtype=float),
    episode_length: wp.array(dtype=wp.int32),
    reset_info: wp.array2d(dtype=float),
    body_link_pose_w: wp.array2d(dtype=wp.transformf),
    body_ids: wp.array(dtype=wp.int32),
    cup_pose_w: wp.array(dtype=wp.transformf),
    target_pose_w: wp.array(dtype=wp.transformf),
    joint_pos: wp.array2d(dtype=float),
    joint_pos_target: wp.array2d(dtype=float),
    joint_ids: wp.array(dtype=wp.int32),
    env_origins: wp.array(dtype=wp.vec3f),
    tcp_offset: wp.vec3f,
    contact_min_deflection: float,
    step_dt: float,
    minimum_progress: float,
    minimum_episode_steps: int,
    dwell_time_s: float,
    baseline: wp.array(dtype=float),
    advanced: wp.array(dtype=float),
    lifted: wp.array(dtype=float),
    lost_grasp_dwell: wp.array(dtype=float),
) -> float:
    cup = cup_pose_w[world]
    tool = tcp_pose(body_link_pose_w[world, body_ids[0]], tcp_offset)
    lift = wp.transform_get_translation(cup)[2] - env_origins[world][2]
    distance = wp.length(wp.transform_get_translation(tool) - wp.transform_point(cup, _GRASP_POINT))
    left = joint_pos[world, joint_ids[0]]
    right = joint_pos[world, joint_ids[1]]
    width = left + right
    command = joint_pos_target[world, joint_ids[0]]
    deflection = wp.min(left - command, right - joint_pos_target[world, joint_ids[1]])
    contact = wp.clamp(deflection / contact_min_deflection, 0.0, 1.0)
    current = _potential(cup, target_pose_w[world], tool, distance, lift, width, command, contact)

    # The reset hook runs after restoring the scene, with the episode counter cleared.
    if episode_length[world] == 0:
        baseline[world] = current
        advanced[world] = 0.0
        lifted[world] = 0.0
        lost_grasp_dwell[world] = 0.0
        return 0.0

    # Grasp rows already demonstrate a lift. Losing contact for consecutive steps builds the critic's dwell signal.
    held = (
        distance <= 0.018
        and wp.abs(width - _GRASP_WIDTH) <= 0.006
        and command <= 0.027001
        and deflection >= contact_min_deflection
    )
    if reset_info[world, 1] > 0.0 or (held and lift >= 0.05):
        lifted[world] = 1.0
    if lifted[world] > 0.0 and not held:
        steps = wp.max(wp.ceil(dwell_time_s / step_dt), 1.0)
        lost_grasp_dwell[world] = wp.min(1.0, lost_grasp_dwell[world] + 1.0 / steps)
    else:
        lost_grasp_dwell[world] = 0.0

    # Require real progress from the measured baseline and the next milestone of the sampled row.
    # Only particle transfer can complete the last milestone, even on the first step.
    goal = wp.max(baseline[world] + minimum_progress, reset_info[world, 0])
    reached = goal < 1.0 - 1.0e-6 and current >= goal and episode_length[world] >= minimum_episode_steps
    if failure[world] == 0.0 and (reached or success[world] > 0.0):
        advanced[world] = 1.0
    return advanced[world]


learning = Term(
    warp=Implementation(compute=_learning, reset=_learning),
    params={"minimum_progress": 0.08, "minimum_episode_steps": 3, "dwell_time_s": 0.05},
    state={"baseline": State(), "advanced": State(), "lifted": State(), "lost_grasp_dwell": State()},
)
"""Latch safe advancement for reset sampling and track the normalized grasp-loss dwell over dwell_time_s [s].

The two columns of reset_info give the next milestone and whether the sampled state starts grasping.
"""
