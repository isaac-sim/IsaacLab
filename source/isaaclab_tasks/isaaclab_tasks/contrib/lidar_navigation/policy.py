# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Reactive gap steering for a 360° horizontal lidar."""

import torch

from .navigation_env_cfg import LIDAR_OFFSET

# The leading tire edge is 0.37 m ahead of the scan. Leave another 0.18 m to brake.
_STOP_RANGE = 0.55
_TURN_RATE = 1.2


class GapFollower:
    """Score straight corridors in the robot frame, without a map or localization."""

    def __init__(self, device: torch.device | str) -> None:
        self._headings = torch.deg2rad(torch.arange(-80, 81, 5, device=device))
        self._heading_cost = self._headings.abs()
        rays = torch.deg2rad(torch.arange(360, device=device))
        angle = rays - self._headings[:, None]
        # Each corridor starts at the drive axle. Project the lidar offset into that heading's frame
        # and precompute where each forward ray first crosses the axle plane.
        along = angle.cos()
        self._start = torch.where(along > 0, -LIDAR_OFFSET[0] * self._headings[:, None].cos() / along, torch.inf)
        self._side_offset = -LIDAR_OFFSET[0] * self._headings[:, None].sin()
        self._across = angle.sin()

    def __call__(self, scan: torch.Tensor) -> torch.Tensor:
        """Map ranges [m] of shape (N, 360) to (forward speed [m/s], yaw rate [rad/s])."""
        # Near a corner leave 7 cm beyond the 0.25 m half-width and slow down.
        tight = scan.amin(dim=1, keepdim=True) < 0.65
        half_width = torch.where(tight, 0.32, 0.5)
        distance = scan[:, None, :]
        lateral = torch.addcmul(self._side_offset, distance, self._across).abs_()
        inside = (distance > self._start) & (lateral < half_width[:, :, None])
        clearance = torch.where(inside, distance, torch.inf).amin(dim=2)
        # Look through the next gap early enough to steer while the wheels are still accelerating.
        lookahead = torch.where(tight, 3.4, 4.0)
        score = clearance.minimum(lookahead) - self._heading_cost
        heading = self._headings[score.argmax(dim=1)]
        front = clearance[:, self._headings.numel() // 2]
        max_speed = torch.where(tight[:, 0], 0.8, 1.0)
        speed = (front - _STOP_RANGE).clamp_min(0.0).minimum(max_speed) * heading.cos()

        # A close frontal hit can block every corridor equally. Pivot toward the more open quadrant.
        blocked = (front <= _STOP_RANGE) & (heading == 0)
        turn_left = scan[:, 1:91].sum(dim=1) >= scan[:, -90:].sum(dim=1)
        pivot = torch.where(turn_left, _TURN_RATE, -_TURN_RATE)
        speed.masked_fill_(blocked, 0.0)
        turn = torch.where(blocked, pivot, _TURN_RATE * heading.clamp(-1.0, 1.0))
        return torch.stack((speed, turn), dim=1)
