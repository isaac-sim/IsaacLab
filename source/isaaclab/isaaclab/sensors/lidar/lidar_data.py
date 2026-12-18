# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import numpy as np
import warp as wp

from isaaclab.utils.warp import ProxyArray


class LidarScanInfo:
    """Metadata of the last complete scan copied into each environment's return buffers.

    All fields are CPU :class:`~isaaclab.utils.warp.ProxyArray` buffers with one entry per environment.
    The three timestamps are signed 64-bit nanoseconds on the sensor's simulation clock. They are
    ``-1`` before the first scan and after reset. Only interpret a row when its end timestamp is
    nonnegative. A scan at time zero or with no hits is still a complete scan.
    """

    def __init__(self, num_envs: int):
        """Allocate metadata for ``num_envs`` environments."""
        self.timestamp_ns = ProxyArray(wp.full(num_envs, -1, dtype=wp.int64, device="cpu"))
        """Scan start [ns], the origin of per-return time offsets."""

        self.frame_start_timestamp_ns = ProxyArray(wp.full(num_envs, -1, dtype=wp.int64, device="cpu"))
        """Start of the first contributing frame [ns]."""

        self.frame_end_timestamp_ns = ProxyArray(wp.full(num_envs, -1, dtype=wp.int64, device="cpu"))
        """End of the last contributing frame [ns]. Compare with the previous end time to detect a new scan."""

        self.frame_of_reference = ProxyArray(wp.zeros(num_envs, dtype=wp.int32, device="cpu"))
        """Point reference frame: 0 for sensor, 1 for world, 2 for custom."""

        self.coords_type = ProxyArray(wp.zeros(num_envs, dtype=wp.int32, device="cpu"))
        """Native coordinates: 0 for Cartesian, 1 for spherical. :attr:`LidarData.points` is always Cartesian."""

        self.motion_compensation_state = ProxyArray(wp.zeros(num_envs, dtype=wp.int32, device="cpu"))
        """Sensor motion compensation: 0 for disabled, 1 for enabled."""

        self.frame_start_pos_w = ProxyArray(wp.zeros(num_envs, dtype=wp.vec3f, device="cpu"))
        """Sensor position in the world frame at the start of the frame window [m]."""

        self.frame_end_pos_w = ProxyArray(wp.zeros(num_envs, dtype=wp.vec3f, device="cpu"))
        """Sensor position in the world frame at the end of the frame window [m]."""

        self.frame_start_quat_w = ProxyArray(wp.zeros(num_envs, dtype=wp.quatf, device="cpu"))
        """Sensor orientation in the world frame at the start of the frame window (x, y, z, w)."""

        self.frame_end_quat_w = ProxyArray(wp.zeros(num_envs, dtype=wp.quatf, device="cpu"))
        """Sensor orientation in the world frame at the end of the frame window (x, y, z, w)."""

    def reset(self, env_mask: np.ndarray | None = None) -> None:
        """Clear selected rows using a CPU boolean mask, or all rows if omitted."""
        rows = slice(None) if env_mask is None else env_mask
        for field in (self.timestamp_ns, self.frame_start_timestamp_ns, self.frame_end_timestamp_ns):
            field.warp.numpy()[rows] = -1
        for field in (
            self.frame_of_reference,
            self.coords_type,
            self.motion_compensation_state,
            self.frame_start_pos_w,
            self.frame_end_pos_w,
            self.frame_start_quat_w,
            self.frame_end_quat_w,
        ):
            field.warp.numpy()[rows] = 0


class LidarData:
    """Batched lidar returns for one sensor.

    Returns live on the simulation device and scan metadata on the CPU.
    Ray ``r`` of environment ``i`` is ``points[i, r]``.
    A missed ray is non-finite, matching a ray-caster miss, and ``valid[i, r]`` is false.
    """

    def __init__(self, num_envs: int, num_rays: int, device: str):
        """Allocate one point slot for every ray in every environment.

        Args:
            num_envs: Number of environments.
            num_rays: Ray slots in each environment, including misses.
            device: Simulation device that stores the buffers.
        """
        self._points = ProxyArray(wp.full((num_envs, num_rays), wp.vec3f(wp.inf), dtype=wp.vec3f, device=device))
        self._intensity = ProxyArray(wp.zeros((num_envs, num_rays), dtype=wp.float32, device=device))
        self._valid = ProxyArray(wp.zeros((num_envs, num_rays), dtype=wp.bool, device=device))
        self.info = LidarScanInfo(num_envs)
        """Per-environment :class:`LidarScanInfo` matching the stored returns."""

    @property
    def points(self) -> ProxyArray:
        """Cartesian XYZ positions in meters in the configured output frame.

        See :attr:`LidarScanInfo.frame_of_reference` for the frame of each scan.
        The Warp array has shape ``(num_envs, num_rays)`` and dtype ``vec3f``. The Torch view has shape
        ``(num_envs, num_rays, 3)``. Misses are non-finite when invalid points are kept.
        """
        return self._points

    @property
    def intensity(self) -> ProxyArray:
        """Return intensity, shape ``(num_envs, num_rays)``. Misses are zero."""
        return self._intensity

    @property
    def valid(self) -> ProxyArray:
        """Whether each ray hit something, shape ``(num_envs, num_rays)``."""
        return self._valid
