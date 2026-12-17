# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Unsafe states take precedence over particle delivery in every reward and termination."""

from __future__ import annotations

import warp as wp
from isaaclab_experimental.mdp2 import Term

from isaaclab_tasks.contrib.franka_pour.geometry import SOURCE_CUP_GEOMETRY, TARGET_CUP_GEOMETRY

from .media import inside
from .policy import tcp_pose

_SOURCE = wp.constant(wp.vec3f(*SOURCE_CUP_GEOMETRY.outer_half_extents))
_TARGET = wp.constant(wp.vec3f(*TARGET_CUP_GEOMETRY.outer_half_extents))


@wp.func
def _overlap(source: wp.transformf, target: wp.transformf, clearance: float) -> bool:
    # Separating-axis test in the source frame. Both poses refer to the bases of the cups.
    relative = wp.transform_inverse(source) * target
    offset = wp.transform_point(relative, wp.vec3f(0.0, 0.0, _TARGET[2])) - wp.vec3f(0.0, 0.0, _SOURCE[2])
    rotation = wp.quat_to_matrix(wp.transform_get_rotation(relative))
    a = _SOURCE + wp.vec3f(0.5 * clearance)
    b = _TARGET + wp.vec3f(0.5 * clearance)
    absolute = wp.mat33f()
    for i in range(3):
        for j in range(3):
            absolute[i, j] = wp.abs(rotation[i, j]) + 1.0e-6
    for i in range(3):
        if wp.abs(offset[i]) > a[i] + wp.dot(absolute[i], b):
            return False
        if wp.abs(wp.dot(offset, wp.transpose(rotation)[i])) > b[i] + wp.dot(wp.transpose(absolute)[i], a):
            return False
    # Nine edge cross products complete the six face normals.
    for i in range(3):
        k = (i + 1) % 3
        last = (i + 2) % 3
        for j in range(3):
            m = (j + 1) % 3
            n = (j + 2) % 3
            distance = wp.abs(offset[last] * rotation[k, j] - offset[k] * rotation[last, j])
            radius_a = a[k] * absolute[last, j] + a[last] * absolute[k, j]
            radius_b = b[m] * absolute[i, n] + b[n] * absolute[i, m]
            if distance > radius_a + radius_b:
                return False
    return True


@wp.func
def _rigid_failure(
    world: int,
    joint_pos: wp.array2d(dtype=float),
    joint_vel: wp.array2d(dtype=float),
    limits: wp.array2d(dtype=wp.vec2f),
    body_link_pose_w: wp.array2d(dtype=wp.transformf),
    body_ids: wp.array(dtype=int),
    origins: wp.array(dtype=wp.vec3f),
    source: wp.array(dtype=wp.transformf),
    target: wp.array(dtype=wp.transformf),
    velocity: wp.array(dtype=wp.spatial_vectorf),
    tcp_offset: wp.vec3f,
    clearance: float,
    joint_margin: float,
    max_joint_speed: float,
    max_speed: float,
    max_spin: float,
    lower: wp.vec3f,
    upper: wp.vec3f,
) -> float:
    for j in range(joint_pos.shape[1]):
        q = joint_pos[world, j]
        bounds = limits[world, j]
        if not (
            q >= bounds[0] - joint_margin
            and q <= bounds[1] + joint_margin
            and wp.abs(joint_vel[world, j]) <= max_joint_speed
        ):
            return 1.0
    tool = tcp_pose(body_link_pose_w[world, body_ids[0]], tcp_offset)
    for i in range(3):
        pose = wp.where(i == 0, tool, wp.where(i == 1, source[world], target[world]))
        if not inside(wp.transform_get_translation(pose) - origins[world], lower, upper, 0.0):
            return 1.0
        if not (wp.abs(wp.length(wp.transform_get_rotation(pose)) - 1.0) <= 0.1):
            return 1.0
    if not (
        wp.length(wp.spatial_top(velocity[world])) <= max_speed
        and wp.length(wp.spatial_bottom(velocity[world])) <= max_spin
    ):
        return 1.0
    return float(_overlap(source[world], target[world], clearance))


@wp.func
def _failure(world: int, rigid: wp.array(dtype=float), summary: wp.array2d(dtype=float), max_spill: float) -> float:
    return float(rigid[world] > 0.0 or summary[world, 16] > 0.0 or summary[world, 2] > max_spill)


@wp.func
def _target_fraction(world: int, command: wp.array(dtype=float), fraction: float):
    command[world] = fraction


@wp.func
def _success(
    world: int, summary: wp.array2d(dtype=float), failure: wp.array(dtype=float), fraction: wp.array(dtype=float)
) -> float:
    return float(failure[world] == 0.0 and summary[world, 1] >= fraction[world])


@wp.func
def _pulse(world: int, value: wp.array(dtype=float), step_dt: float) -> float:
    # Rewards integrate over the control period. Terminal pulses have a fixed integral.
    return value[world] / step_dt


rigid_failure = Term(warp=_rigid_failure)
failure = Term(warp=_failure)
target_fraction = Term(warp=_target_fraction)
success = Term(warp=_success)
pulse = Term(warp=_pulse)
