# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Reduce the live MPM particles to cup occupancy, motion and workspace violations."""

from __future__ import annotations

import warp as wp
from isaaclab_experimental.mdp2 import Term

from isaaclab_tasks.contrib.franka_pour.geometry import MPM_COLLIDER_MARGIN, SOURCE_CUP_GEOMETRY, TARGET_CUP_GEOMETRY

_SOURCE_LO, _SOURCE_HI = (wp.constant(wp.vec3f(*v)) for v in SOURCE_CUP_GEOMETRY.inner_bounds)
_TARGET_LO, _TARGET_HI = (wp.constant(wp.vec3f(*v)) for v in TARGET_CUP_GEOMETRY.inner_bounds)
_SPILL_MARGIN = wp.constant(MPM_COLLIDER_MARGIN)


@wp.func
def inside(point: wp.vec3f, lower: wp.vec3f, upper: wp.vec3f, margin: float) -> bool:
    """Check inclusive box bounds with a margin [m] along each axis."""
    for axis in range(3):  # noqa: SIM110 - Warp does not support generator expressions.
        if not (lower[axis] - margin <= point[axis] and point[axis] <= upper[axis] + margin):
            return False
    return True


@wp.kernel
def _accumulate(
    positions: wp.array2d(dtype=wp.vec3f),
    velocities: wp.array2d(dtype=wp.vec3f),
    source: wp.array(dtype=wp.transformf),
    target: wp.array(dtype=wp.transformf),
    origins: wp.array(dtype=wp.vec3f),
    lower: wp.vec3f,
    upper: wp.vec3f,
    margin: float,
    table_height: float,
    sums: wp.array2d(dtype=float),
):
    world, particle = wp.tid()
    p = positions[world, particle]
    v = velocities[world, particle]
    local = p - origins[world]
    if not inside(local, lower, upper, 0.0) or not wp.isfinite(v):
        wp.atomic_add(sums, world, 16, 1.0)
        return

    # Source takes precedence even where the two expanded cavities overlap.
    in_source = inside(wp.transform_point(wp.transform_inverse(source[world]), p), _SOURCE_LO, _SOURCE_HI, margin)
    if in_source:
        wp.atomic_add(sums, world, 0, 1.0)
    elif inside(wp.transform_point(wp.transform_inverse(target[world]), p), _TARGET_LO, _TARGET_HI, margin):
        wp.atomic_add(sums, world, 1, 1.0)
        return
    elif local[2] <= table_height + wp.max(margin, _SPILL_MARGIN):
        wp.atomic_add(sums, world, 2, 1.0)
        return
    else:
        wp.atomic_add(sums, world, 15, 1.0)

    # Accumulate offsets, so distant worlds retain the same precision as world zero.
    start = wp.where(in_source, 3, 9)
    offset = p - wp.transform_get_translation(wp.where(in_source, source[world], target[world]))
    for axis in range(3):
        wp.atomic_add(sums, world, start + axis, offset[axis])
        wp.atomic_add(sums, world, start + 3 + axis, v[axis])


@wp.kernel
def _normalize(
    source: wp.array(dtype=wp.transformf),
    target: wp.array(dtype=wp.transformf),
    source_velocity: wp.array(dtype=wp.spatial_vectorf),
    count: int,
    sums: wp.array2d(dtype=float),
):
    w = wp.tid()
    for region in range(2):
        start = 3 + region * 6
        n = sums[w, wp.where(region == 0, 0, 15)]
        if n > 0.0:
            offset = wp.vec3f(sums[w, start], sums[w, start + 1], sums[w, start + 2]) / n
            vel = wp.vec3f(sums[w, start + 3], sums[w, start + 4], sums[w, start + 5]) / n
            if region == 0:
                twist = source_velocity[w]
                vel -= wp.spatial_top(twist) + wp.cross(wp.spatial_bottom(twist), offset)
            q = wp.transform_get_rotation(wp.where(region == 0, source[w], target[w]))
            x = wp.quat_rotate_inv(q, offset) / wp.where(region == 0, 0.12, 0.30)
            v = wp.quat_rotate_inv(q, vel) / 2.0
            for axis in range(3):
                sums[w, start + axis] = x[axis]
                sums[w, start + 3 + axis] = v[axis]
    for i in range(3):
        sums[w, i] /= float(count)
    sums[w, 15] /= float(count)


def _summarize(
    positions, velocities, source, target, source_velocity, origins, lower, upper, margin, table_height, out
):
    out.zero_()
    wp.launch(
        _accumulate,
        positions.shape,
        inputs=[
            positions,
            velocities,
            source,
            target,
            origins,
            wp.vec3f(*lower),
            wp.vec3f(*upper),
            margin,
            table_height,
        ],
        outputs=[out],
        device=out.device,
    )
    wp.launch(
        _normalize,
        positions.shape[0],
        inputs=[source, target, source_velocity, positions.shape[1], out],
        device=out.device,
    )


summary = Term(warp=_summarize, shape=("worlds", 17))
"""Source, delivered and spilled fractions, source and airborne moments, airborne fraction, and invalid count."""


@wp.func
def _features(world: int, column: int, summary: wp.array2d(dtype=float)) -> float:
    return summary[world, column]


@wp.func
def _cup_velocity(
    world: int, column: int, velocity: wp.array(dtype=wp.spatial_vectorf), radius: float, speed: float
) -> float:
    return velocity[world][column] * wp.where(column < 3, 1.0, radius) / speed


features = Term(warp=_features, shape=("worlds", 16))
cup_velocity = Term(warp=_cup_velocity, shape=("worlds", 6))
