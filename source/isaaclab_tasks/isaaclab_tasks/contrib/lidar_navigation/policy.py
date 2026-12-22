# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Reactive gap steering for a 360° horizontal lidar."""

import torch


class GapFollower:
    """Score straight corridors in the robot frame, without a map or localization."""

    def __init__(self, device: torch.device | str):
        self._headings = torch.deg2rad(torch.arange(-80, 81, 5, device=device))
        rays = torch.deg2rad(torch.arange(360, device=device))
        angle = rays - self._headings[:, None]
        # A ray crosses the side of a corridor at half_width / |sin(angle)|. Ignore hits behind
        # that heading and leave extra space around the 0.42 m base radius for turning.
        self._limits = torch.where(angle.cos() > 0, 0.65 / angle.sin().abs().clamp_min(1e-6), 0.0)

    def __call__(self, scan: torch.Tensor) -> torch.Tensor:
        """Map ranges [m] of shape (N, 360) to (forward speed [m/s], yaw rate [rad/s])."""
        ranges = scan[:, None, :]
        clearance = torch.where(ranges < self._limits, ranges, torch.inf).amin(dim=2)
        # A slightly longer opening far off-axis should not pull the robot out of its aisle.
        score = clearance.clamp_max(3.2) - self._headings.abs()
        heading = self._headings[score.argmax(dim=1)]
        front = clearance[:, self._headings.numel() // 2]
        speed = (front - 0.45).clamp(0.0, 1.6) * heading.cos()
        return torch.stack((speed, 3.5 * heading), dim=1)
