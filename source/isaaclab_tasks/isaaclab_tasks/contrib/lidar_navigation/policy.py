# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Forward clearance and reactive gap steering for a 360° horizontal lidar."""

import torch

STOP_RANGE = 0.45
"""Minimum clearance from the drive axle [m]: 0.14 m for the tires and 0.31 m to brake."""

_TURN_RATE = 1.2


def escape_pivot(scan: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the turn toward the more open forward quadrant [rad/s] and whether either side has room."""
    left = scan[:, 1:91].mean(dim=1)
    right = scan[:, -90:].mean(dim=1)
    return torch.where(left >= right, _TURN_RATE, -_TURN_RATE), torch.maximum(left, right) > STOP_RANGE


class ForwardCorridors:
    """Measure open paths wide enough for Carter, in the robot's horizontal scan frame."""

    def __init__(self, device: torch.device | str) -> None:
        self.headings = torch.deg2rad(torch.arange(-80, 81, 5, device=device))
        rays = torch.deg2rad(torch.arange(360, device=device))
        angle = rays - self.headings[:, None]
        # Distance to the edge of a unit half-width corridor. Ignore hits behind each heading.
        self._limits = torch.where(angle.cos() > 0, 1.0 / angle.sin().abs().clamp_min(1e-6), 0.0)

    def measure(self, scan: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return clearance [m] per candidate heading and a per-robot tight-space mask."""
        # Near a corner leave 7 cm beyond the 0.25 m half-width and slow down.
        tight = scan.amin(dim=1, keepdim=True) < 0.55
        half_width = torch.where(tight, 0.32, 0.5)
        inside = (scan / half_width)[:, None, :] < self._limits
        clearance = torch.where(inside, scan[:, None, :], torch.inf).amin(dim=2)
        return clearance, tight


class GapFollower:
    """Score straight corridors in the robot frame, without a map or localization."""

    def __init__(self, device: torch.device | str) -> None:
        self._corridors = ForwardCorridors(device)
        self._heading_cost = self._corridors.headings.abs()

    def __call__(self, scan: torch.Tensor) -> torch.Tensor:
        """Map ranges [m] of shape (N, 360) to (forward speed [m/s], yaw rate [rad/s])."""
        clearance, tight = self._corridors.measure(scan)
        # Look through the next gap early enough to steer while the wheels are still accelerating.
        lookahead = torch.where(tight, 3.4, 4.0)
        score = clearance.minimum(lookahead) - self._heading_cost
        heading = self._corridors.headings[score.argmax(dim=1)]
        front = clearance[:, self._corridors.headings.numel() // 2]
        max_speed = torch.where(tight[:, 0], 0.8, 1.0)
        speed = (front - STOP_RANGE).clamp_min(0.0).minimum(max_speed) * heading.cos()

        # A close frontal hit can block every corridor equally. Pivot toward the more open quadrant.
        blocked = (front <= STOP_RANGE) & (heading == 0)
        pivot, _ = escape_pivot(scan)
        speed.masked_fill_(blocked, 0.0)
        turn = torch.where(blocked, pivot, _TURN_RATE * heading.clamp(-1.0, 1.0))
        return torch.stack((speed, turn), dim=1)
