# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Warp kernels that read and write the material parameters of MPM particles."""

import warp as wp


@wp.kernel
def gather_particles_float(
    src: wp.array(dtype=wp.float32),
    offsets: wp.array(dtype=wp.int32),
    dst: wp.array2d(dtype=wp.float32),
):
    """Read a per-particle value of each instance's particles."""
    i, j = wp.tid()
    dst[i, j] = src[offsets[i] + j]


@wp.kernel
def gather_particles_density(
    mass: wp.array(dtype=wp.float32),
    radius: wp.array(dtype=wp.float32),
    offsets: wp.array(dtype=wp.int32),
    dst: wp.array2d(dtype=wp.float32),
):
    """Read the density [kg/m^3] of each instance's particles: mass over the cube of twice the radius."""
    i, j = wp.tid()
    particle = offsets[i] + j
    r = radius[particle]
    dst[i, j] = mass[particle] / (8.0 * r * r * r)


@wp.kernel
def scatter_particles_float_index(
    src: wp.array2d(dtype=wp.float32),
    env_ids: wp.array(dtype=wp.int32),
    offsets: wp.array(dtype=wp.int32),
    dst: wp.array(dtype=wp.float32),
):
    """Write a per-particle value for the selected instances; a single column applies to all their particles."""
    i, j = wp.tid()
    dst[offsets[env_ids[i]] + j] = src[i, wp.min(j, src.shape[1] - 1)]


@wp.kernel
def scatter_particles_float_mask(
    src: wp.array2d(dtype=wp.float32),
    env_mask: wp.array(dtype=wp.bool),
    offsets: wp.array(dtype=wp.int32),
    dst: wp.array(dtype=wp.float32),
):
    """Write a per-particle value for the masked instances; a single column applies to all their particles."""
    i, j = wp.tid()
    if env_mask[i]:
        dst[offsets[i] + j] = src[i, wp.min(j, src.shape[1] - 1)]


@wp.kernel
def scatter_particles_density_index(
    src: wp.array2d(dtype=wp.float32),
    env_ids: wp.array(dtype=wp.int32),
    offsets: wp.array(dtype=wp.int32),
    radius: wp.array(dtype=wp.float32),
    mass: wp.array(dtype=wp.float32),
    inv_mass: wp.array(dtype=wp.float32),
):
    """Write the mass [kg] and inverse mass of the selected instances' particles from a density [kg/m^3].

    Particles without mass are kinematic and stay so. A density that is not positive and finite is not written.
    """
    i, j = wp.tid()
    particle = offsets[env_ids[i]] + j
    density = src[i, wp.min(j, src.shape[1] - 1)]
    if mass[particle] > 0.0 and density > 0.0 and wp.isfinite(density):
        r = radius[particle]
        m = density * 8.0 * r * r * r
        mass[particle] = m
        inv_mass[particle] = 1.0 / m


@wp.kernel
def scatter_particles_density_mask(
    src: wp.array2d(dtype=wp.float32),
    env_mask: wp.array(dtype=wp.bool),
    offsets: wp.array(dtype=wp.int32),
    radius: wp.array(dtype=wp.float32),
    mass: wp.array(dtype=wp.float32),
    inv_mass: wp.array(dtype=wp.float32),
):
    """Write the mass [kg] and inverse mass of the masked instances' particles from a density [kg/m^3].

    Particles without mass are kinematic and stay so. A density that is not positive and finite is not written.
    """
    i, j = wp.tid()
    particle = offsets[i] + j
    density = src[i, wp.min(j, src.shape[1] - 1)]
    if env_mask[i] and mass[particle] > 0.0 and density > 0.0 and wp.isfinite(density):
        r = radius[particle]
        m = density * 8.0 * r * r * r
        mass[particle] = m
        inv_mass[particle] = 1.0 / m
