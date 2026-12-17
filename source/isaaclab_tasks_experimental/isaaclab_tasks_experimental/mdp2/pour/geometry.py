# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Shared geometry for Franka Pour runtime checks and reset generation."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class CupGeometry:
    """Dimensions of one base-origin rectangular cup [m]."""

    inner_width: float
    inner_depth: float
    cavity_depth: float
    wall_thickness: float
    bottom_thickness: float

    @property
    def rim_height(self) -> float:
        """Cup rim height above its base [m]."""
        return self.bottom_thickness + self.cavity_depth

    @property
    def outer_half_extents(self) -> tuple[float, float, float]:
        """Half extents of the complete outer envelope [m]."""
        return (
            0.5 * self.inner_width + self.wall_thickness,
            0.5 * self.inner_depth + self.wall_thickness,
            0.5 * self.rim_height,
        )

    @property
    def inner_bounds(self) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
        """Lower and upper cavity bounds in the cup frame [m]."""
        return (
            (-0.5 * self.inner_width, -0.5 * self.inner_depth, self.bottom_thickness),
            (0.5 * self.inner_width, 0.5 * self.inner_depth, self.rim_height),
        )


SOURCE_CUP_GEOMETRY = CupGeometry(0.042, 0.042, 0.110, 0.007, 0.009)
TARGET_CUP_GEOMETRY = CupGeometry(0.140, 0.140, 0.065, 0.009, 0.009)
CUP_GRASP_HEIGHT = 0.083
CUP_GRASP_TCP_QUAT_C = (0.0, 2.0**-0.5, 0.0, 2.0**-0.5)
MPM_COLLIDER_MARGIN = 0.004
