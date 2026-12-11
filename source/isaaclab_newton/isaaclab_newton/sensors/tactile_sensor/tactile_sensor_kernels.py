# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Warp kernels for :class:`~isaaclab_newton.sensors.TactileSensor`."""

# pyright: reportOptionalSubscript=false

from functools import cache

import warp as wp


@cache
def make_copy_from_newton_kernel() -> wp.Kernel:
    """Build the kernel copying flat Newton tactile readings into ``(N, S, T)`` buffers."""

    @wp.kernel(enable_backward=False, module="unique")
    def copy_from_newton_kernel(
        env_mask: wp.array(dtype=wp.bool),
        num_sensors: int,
        invalid_status_mask: int,
        newton_deformation: wp.array2d(dtype=wp.float32),
        newton_status: wp.array2d(dtype=wp.int32),
        deformation: wp.array3d(dtype=wp.float32),
        status: wp.array3d(dtype=wp.int32),
        valid: wp.array3d(dtype=wp.bool),
    ) -> None:
        """Copy deformation and status from Newton's flat sensor view into ``(N, S, T)`` buffers."""
        env, sensor, taxel = wp.tid()
        if env_mask:
            if not env_mask[env]:
                return

        src_idx = env * num_sensors + sensor
        s = newton_status[src_idx, taxel]
        deformation[env, sensor, taxel] = newton_deformation[src_idx, taxel]
        status[env, sensor, taxel] = s
        valid[env, sensor, taxel] = (s & invalid_status_mask) == 0

    return copy_from_newton_kernel


@cache
def make_pool_deformation_map_kernel() -> wp.Kernel:
    """Build the kernel projecting valid taxel deformations onto a 2D max-pooled map."""

    @wp.kernel(enable_backward=False, module="unique")
    def pool_deformation_map_kernel(
        env_mask: wp.array(dtype=wp.bool),
        pool_size: int,
        grid_to_taxel: wp.array2d(dtype=wp.int32),
        deformation: wp.array3d(dtype=wp.float32),
        valid: wp.array3d(dtype=wp.bool),
        deformation_map: wp.array4d(dtype=wp.float32),
        valid_map: wp.array4d(dtype=wp.bool),
    ) -> None:
        """Project valid taxel deformations onto a 2D grid with deterministic ``pool_size x pool_size`` max pooling."""
        env, sensor, r_out, c_out = wp.tid()
        if env_mask:
            if not env_mask[env]:
                return

        r_base = r_out * pool_size
        c_base = c_out * pool_size
        max_val = float(0.0)
        any_valid = int(0)
        for dr in range(pool_size):
            for dc in range(pool_size):
                taxel = grid_to_taxel[r_base + dr, c_base + dc]
                if taxel >= 0:
                    if valid[env, sensor, taxel]:
                        any_valid = 1
                        val = deformation[env, sensor, taxel]
                        if val > max_val:
                            max_val = val

        deformation_map[env, sensor, r_out, c_out] = max_val
        valid_map[env, sensor, r_out, c_out] = any_valid != 0

    return pool_deformation_map_kernel


@cache
def make_reset_tactile_sensor_kernel() -> wp.Kernel:
    """Build the kernel clearing per-taxel deformation, status, and validity buffers."""

    @wp.kernel(enable_backward=False, module="unique")
    def reset_tactile_sensor_kernel(
        env_mask: wp.array(dtype=wp.bool),
        deformation: wp.array3d(dtype=wp.float32),
        status: wp.array3d(dtype=wp.int32),
        valid: wp.array3d(dtype=wp.bool),
    ) -> None:
        """Clear per-taxel deformation and status buffers for masked environments."""
        env, sensor, taxel = wp.tid()
        if env_mask:
            if not env_mask[env]:
                return

        deformation[env, sensor, taxel] = 0.0
        status[env, sensor, taxel] = 0
        valid[env, sensor, taxel] = True

    return reset_tactile_sensor_kernel


@cache
def make_reset_tactile_map_kernel() -> wp.Kernel:
    """Build the kernel clearing 2D tactile map buffers for masked environments."""

    @wp.kernel(enable_backward=False, module="unique")
    def reset_tactile_map_kernel(
        env_mask: wp.array(dtype=wp.bool),
        static_valid_map: wp.array2d(dtype=wp.bool),
        deformation_map: wp.array4d(dtype=wp.float32),
        valid_map: wp.array4d(dtype=wp.bool),
    ) -> None:
        """Clear 2D tactile map buffers for masked environments."""
        env, sensor, r_out, c_out = wp.tid()
        if env_mask:
            if not env_mask[env]:
                return

        deformation_map[env, sensor, r_out, c_out] = 0.0
        valid_map[env, sensor, r_out, c_out] = static_valid_map[r_out, c_out]

    return reset_tactile_map_kernel
