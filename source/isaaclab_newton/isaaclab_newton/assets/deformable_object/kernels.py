# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Warp kernels for Newton deformable object gather/scatter operations."""

from typing import Any

import warp as wp

vec6f = wp.types.vector(length=6, dtype=wp.float32)


@wp.func
def particle_env(selection: wp.array(dtype=wp.int32), row: int) -> int:
    """Map a compact row to its environment."""
    return selection[row]


@wp.func
def particle_env(selection: wp.array(dtype=wp.bool), row: int) -> int:  # noqa: F811 - Warp overload
    """Skip unselected rows in a full environment mask."""
    return row if selection[row] else -1


@wp.kernel
def gather_particles(src: wp.array(dtype=Any), offsets: wp.array(dtype=wp.int32), dst: wp.array2d(dtype=Any)):
    """Gather a flat particle field into one row per instance."""
    i, j = wp.tid()
    dst[i, j] = src[offsets[i] + j]


@wp.kernel
def scatter_particles(
    src: wp.array2d(dtype=Any),
    selection: wp.array(dtype=Any),
    offsets: wp.array(dtype=wp.int32),
    full_data: bool,
    dst: wp.array(dtype=Any),
):
    """Scatter compact or full rows to flat particle storage, broadcasting single-column material values."""
    i, j = wp.tid()
    env = particle_env(selection, i)
    if env >= 0:
        row = env if full_data else i
        dst[offsets[env] + j] = src[row, wp.min(j, src.shape[1] - 1)]


@wp.kernel
def scatter_particle_state(
    src: wp.array2d(dtype=vec6f),
    selection: wp.array(dtype=Any),
    offsets: wp.array(dtype=wp.int32),
    full_data: bool,
    particle_q: wp.array(dtype=wp.vec3f),
    particle_qd: wp.array(dtype=wp.vec3f),
):
    """Scatter packed position and velocity rows to the two Newton state arrays."""
    i, j = wp.tid()
    env = particle_env(selection, i)
    if env >= 0:
        state = src[env if full_data else i, j]
        particle = offsets[env] + j
        particle_q[particle] = wp.vec3f(state[0], state[1], state[2])
        particle_qd[particle] = wp.vec3f(state[3], state[4], state[5])


@wp.kernel
def write_nodal_kinematic_target_mask(
    src: wp.array2d(dtype=wp.vec4f),
    env_mask: wp.array(dtype=wp.bool),
    dst: wp.array2d(dtype=wp.vec4f),
):
    """Write kinematic target data into the per-instance target buffer using a mask.

    Args:
        src: Input kinematic targets [m]. Shape is (num_instances, num_particles).
        env_mask: Environment mask. Shape is (num_instances,).
        dst: Destination kinematic target buffer [m]. Shape is (num_instances, num_particles).
    """
    i, j = wp.tid()
    if env_mask[i]:
        dst[i, j] = src[i, j]


@wp.kernel
def write_nodal_kinematic_target_index(
    src: wp.array2d(dtype=wp.vec4f),
    env_ids: wp.array(dtype=wp.int32),
    full_data: bool,
    dst: wp.array2d(dtype=wp.vec4f),
):
    """Write kinematic target data into the per-instance target buffer using indices.

    Args:
        src: Input kinematic targets [m]. Shape is (len(env_ids), num_particles)
            or (num_instances, num_particles).
        env_ids: Environment indices to write. Shape is (num_selected,).
        full_data: If True, index src with env_ids[i]; otherwise index src with i.
        dst: Destination kinematic target buffer [m]. Shape is (num_instances, num_particles).
    """
    i, j = wp.tid()
    env_id = env_ids[i]
    if full_data:
        dst[env_id, j] = src[env_id, j]
    else:
        dst[env_id, j] = src[i, j]


@wp.kernel
def gather_particle_state(
    positions: wp.array(dtype=wp.vec3f),
    velocities: wp.array(dtype=wp.vec3f),
    offsets: wp.array(dtype=wp.int32),
    state: wp.array2d(dtype=vec6f),
):
    """Gather both components directly from Newton's flat particle buffers."""
    i, j = wp.tid()
    index = offsets[i] + j
    p = positions[index]
    v = velocities[index]
    state[i, j] = vec6f(p[0], p[1], p[2], v[0], v[1], v[2])


@wp.kernel
def gather_deformable_defaults(
    offsets: wp.array(dtype=wp.int32),
    positions: wp.array(dtype=wp.vec3f),
    inv_mass: wp.array(dtype=float),
    flags: wp.array(dtype=wp.int32),
    state: wp.array2d(dtype=vec6f),
    default_inv_mass: wp.array2d(dtype=float),
    default_flags: wp.array2d(dtype=wp.int32),
):
    """Deformable bodies reset to their initial positions with zero velocity."""
    i, j = wp.tid()
    index = offsets[i] + j
    p = positions[index]
    state[i, j] = vec6f(p[0], p[1], p[2], 0.0, 0.0, 0.0)
    default_inv_mass[i, j] = inv_mass[index]
    default_flags[i, j] = flags[index]


@wp.kernel
def _particle_mean(
    data: wp.array(dtype=wp.vec3f), offsets: wp.array(dtype=wp.int32), count: int, result: wp.array(dtype=wp.vec3f)
):
    i = wp.tid()
    acc = wp.vec3f(0.0)
    for j in range(count):
        acc += data[offsets[i] + j]
    result[i] = acc / float(count)


@wp.func
def _reduce_particle_row(
    i: int,
    lane: int,
    data: wp.array(dtype=wp.vec3f),
    offsets: wp.array(dtype=wp.int32),
    count: int,
    result: wp.array(dtype=wp.vec3f),
):
    """Reduce one object per block, including a partial last group of particles."""
    acc = wp.vec3f(0.0)
    for j in range(lane, count, wp.block_dim()):
        acc += data[offsets[i] + j]
    x = wp.tile_sum(wp.tile(acc[0]))
    y = wp.tile_sum(wp.tile(acc[1]))
    z = wp.tile_sum(wp.tile(acc[2]))
    mean = wp.vec3f(x[0], y[0], z[0]) / float(count)
    if lane == 0:
        result[i] = mean


@wp.kernel
def _particle_mean_tiled(
    data: wp.array(dtype=wp.vec3f), offsets: wp.array(dtype=wp.int32), count: int, result: wp.array(dtype=wp.vec3f)
):
    i, lane = wp.tid()
    _reduce_particle_row(i, lane, data, offsets, count, result)


@wp.kernel
def particle_root_means(
    positions: wp.array(dtype=wp.vec3f),
    velocities: wp.array(dtype=wp.vec3f),
    offsets: wp.array(dtype=wp.int32),
    count: int,
    root_pos: wp.array(dtype=wp.vec3f),
    root_vel: wp.array(dtype=wp.vec3f),
):
    """Each block reduces one field of one object so all lanes take the same branch."""
    field, i, lane = wp.tid()
    if field == 0:
        _reduce_particle_row(i, lane, positions, offsets, count, root_pos)
    else:
        _reduce_particle_row(i, lane, velocities, offsets, count, root_vel)


_TILE_THRESHOLD = 64


def particle_mean(data: wp.array, offsets: wp.array, count: int, result: wp.array) -> None:
    """Use a block reduction on CUDA when there is enough work to share."""
    worlds = offsets.shape[0]
    if data.device.is_cuda and count >= _TILE_THRESHOLD:
        wp.launch_tiled(
            _particle_mean_tiled,
            dim=worlds,
            inputs=[data, offsets, count],
            outputs=[result],
            block_dim=256,
            device=data.device,
        )
    else:
        wp.launch(_particle_mean, dim=worlds, inputs=[data, offsets, count], outputs=[result], device=data.device)


@wp.kernel
def enforce_kinematic_targets(
    targets: wp.array2d(dtype=wp.vec4f),
    offsets: wp.array(dtype=wp.int32),
    default_inv_mass: wp.array2d(dtype=wp.float32),
    default_flags: wp.array2d(dtype=wp.int32),
    particle_q: wp.array(dtype=wp.vec3f),
    particle_qd: wp.array(dtype=wp.vec3f),
    particle_inv_mass: wp.array(dtype=wp.float32),
    particle_flags: wp.array(dtype=wp.int32),
):
    """Enforce kinematic targets on Newton particles.

    For each particle, reads the kinematic target flag (w-component):
    - flag == 0.0 (kinematic): set inv_mass to 0, particle_flags to 0, write target position, zero velocity.
    - flag != 0.0 (free): restore the default inv_mass and the default particle_flags.

    Args:
        targets: Per-instance kinematic targets. Shape is (num_instances, particles_per_body).
            Each vec4f contains (target_x, target_y, target_z, flag).
        offsets: Per-instance start offset into the flat particle array.
        default_inv_mass: Saved inverse masses [1/kg]. Shape is (num_instances, particles_per_body).
        default_flags: Saved particle flags. Shape is (num_instances, particles_per_body).
        particle_q: Flat particle positions to write. Shape is (total_particles,).
        particle_qd: Flat particle velocities to write. Shape is (total_particles,).
        particle_inv_mass: Flat particle inverse masses to write. Shape is (total_particles,).
        particle_flags: Flat particle flags to write. Shape is (total_particles,).
            0 = kinematic (solver skips integration), 1 = ACTIVE.
    """
    i, j = wp.tid()
    t = targets[i, j]
    flat_idx = offsets[i] + j
    flag = t[3]
    if flag == 0.0:
        particle_inv_mass[flat_idx] = 0.0
        particle_flags[flat_idx] = 0
        particle_q[flat_idx] = wp.vec3f(t[0], t[1], t[2])
        particle_qd[flat_idx] = wp.vec3f(0.0, 0.0, 0.0)
    else:
        particle_inv_mass[flat_idx] = default_inv_mass[i, j]
        particle_flags[flat_idx] = default_flags[i, j]
