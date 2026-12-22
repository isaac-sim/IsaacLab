# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Warp kernels that read and write the world selections and material parameters of MPM particles."""

from typing import Any

import warp as wp

from ..deformable_object.kernels import particle_env, vec6f


@wp.func
def _write_particle(value: wp.vec3f, index: int, dst: wp.array[wp.vec3f], velocity: wp.array[wp.vec3f]):
    dst[index] = value


@wp.func
def _write_particle(value: vec6f, index: int, dst: wp.array[wp.vec3f], velocity: wp.array[wp.vec3f]):  # noqa: F811
    dst[index] = wp.vec3f(value[0], value[1], value[2])
    velocity[index] = wp.vec3f(value[3], value[4], value[5])


@wp.kernel(enable_backward=False)
def scatter_mpm_state(
    src: wp.array2d(dtype=Any),
    selection: wp.array(dtype=Any),
    offsets: wp.array(dtype=wp.int32),
    full_data: bool,
    particle_world: wp.array(dtype=wp.int32),
    world_mask: wp.array(dtype=wp.bool),
    dst: wp.array(dtype=wp.vec3f),
    velocity: wp.array(dtype=wp.vec3f),
):
    """Scatter one field or packed state and mark each written world in the same launch."""
    row, node = wp.tid()
    env = particle_env(selection, row)
    if env < 0:
        return
    particle = offsets[env] + node
    value = src[env if full_data else row, node]
    _write_particle(value, particle, dst, velocity)
    if node == 0 and world_mask:
        world = particle_world[particle]
        if world >= 0:
            world_mask[world] = True


@wp.func
def particle_volume(radius: float) -> float:
    """Newton implicit MPM uses the cube of the particle diameter as its reference volume."""
    return 8.0 * radius * radius * radius


@wp.kernel
def gather_density(
    mass: wp.array(dtype=float),
    radius: wp.array(dtype=float),
    offsets: wp.array(dtype=int),
    dst: wp.array2d(dtype=float),
):
    i, j = wp.tid()
    particle = offsets[i] + j
    dst[i, j] = mass[particle] / particle_volume(radius[particle])


@wp.kernel
def scatter_density(
    src: wp.array2d(dtype=float),
    selection: wp.array(dtype=Any),
    offsets: wp.array(dtype=int),
    radius: wp.array(dtype=float),
    mass: wp.array(dtype=float),
    inv_mass: wp.array(dtype=float),
):
    i, j = wp.tid()
    env = particle_env(selection, i)
    if env < 0:
        return
    particle = offsets[env] + j
    density = src[i, wp.min(j, src.shape[1] - 1)]
    value = density * particle_volume(radius[particle])
    if mass[particle] > 0.0 and value > 0.0 and wp.isfinite(value):
        inverse = 1.0 / value
        if wp.isfinite(inverse):
            mass[particle] = value
            inv_mass[particle] = inverse
