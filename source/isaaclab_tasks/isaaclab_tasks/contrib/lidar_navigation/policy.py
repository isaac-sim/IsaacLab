# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Reactive gap steering for a 360° horizontal lidar."""

import torch

from .mdp import BASE_RADIUS, MAX_SPEED, MAX_YAW_RATE

_CORRIDOR_HALF_WIDTH = BASE_RADIUS + 0.23


class GapFollower:
    """Score straight corridors in the robot frame, without a map or localization."""

    def __init__(self, device: torch.device | str) -> None:
        self._headings = torch.deg2rad(torch.arange(-80, 81, 5, device=device))
        self._heading_cost = self._headings.abs()
        rays = torch.deg2rad(torch.arange(360, device=device))
        angle = rays - self._headings[:, None]
        # Distance to the edge of a unit half-width corridor. Ignore hits behind each heading.
        self._limits = torch.where(angle.cos() > 0, 1.0 / angle.sin().abs().clamp_min(1e-6), 0.0)

    def __call__(self, scan: torch.Tensor) -> torch.Tensor:
        """Map ranges [m] of shape (N, 360) to (forward speed [m/s], yaw rate [rad/s])."""
        # Inside the usual turning margin, pass at half speed with just the footprint plus 1 cm.
        tight = scan.amin(dim=1, keepdim=True) < _CORRIDOR_HALF_WIDTH
        half_width = torch.where(tight, BASE_RADIUS + 0.01, _CORRIDOR_HALF_WIDTH)
        inside = (scan / half_width)[:, None, :] < self._limits
        clearance = torch.where(inside, scan[:, None, :], torch.inf).amin(dim=2)
        # A shorter lookahead at a corner discourages a U-turn toward the open aisle behind.
        lookahead = torch.where(tight, 2.8, 3.2)
        score = clearance.minimum(lookahead) - self._heading_cost
        heading = self._headings[score.argmax(dim=1)]
        front = clearance[:, self._headings.numel() // 2]
        max_speed = torch.where(tight[:, 0], MAX_SPEED / 2, MAX_SPEED)
        speed = (front - (BASE_RADIUS + 0.03)).clamp_min(0.0).minimum(max_speed) * heading.cos()

        # A close frontal hit can block every corridor equally. Pivot toward the more open quadrant.
        blocked = (front < _CORRIDOR_HALF_WIDTH) & (heading == 0)
        turn_left = scan[:, 1:91].sum(dim=1) >= scan[:, -90:].sum(dim=1)
        pivot = torch.where(turn_left, MAX_YAW_RATE, -MAX_YAW_RATE)
        speed.masked_fill_(blocked, 0.0)
        turn = torch.where(blocked, pivot, 3.5 * heading)
        return torch.stack((speed, turn), dim=1)
