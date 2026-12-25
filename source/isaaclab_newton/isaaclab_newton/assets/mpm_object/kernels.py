# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Warp kernels for MPM particle properties and resets."""

from typing import Any

import warp as wp

from ..deformable_object.kernels import particle_env


@wp.kernel
def select_worlds(
    selection: wp.array(dtype=Any),
    offsets: wp.array(dtype=wp.int32),
    particle_world: wp.array(dtype=wp.int32),
    density: wp.array2d(dtype=float),
    worlds: wp.array(dtype=wp.bool),
    pool_density: wp.array(dtype=float),
):
    """Map selected particle ranges to Newton worlds for resets and optional pool density changes."""
    row = wp.tid()
    env = particle_env(selection, row)
    if env >= 0:
        world = particle_world[offsets[env]]
        worlds[world if world >= 0 else worlds.shape[0] - 1] = True
        if pool_density:
            # A standalone pool maps unscoped particles (world -1) to its only window.
            world = wp.max(world, 0)
            worlds[world] = True
            if density:
                pool_density[world] = density[row, 0]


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
