# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Lidar clearance and pivot targets for the warehouse corridor reward."""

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

    def measure(self, scan: torch.Tensor) -> torch.Tensor:
        """Return clearance [m] per candidate heading."""
        # Near a corner leave 7 cm beyond the 0.25 m half-width.
        tight = scan.amin(dim=1, keepdim=True) < 0.55
        half_width = torch.where(tight, 0.32, 0.5)
        inside = (scan / half_width)[:, None, :] < self._limits
        return torch.where(inside, scan[:, None, :], torch.inf).amin(dim=2)
