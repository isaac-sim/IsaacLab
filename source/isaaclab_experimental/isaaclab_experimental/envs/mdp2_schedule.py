# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""When the sensors of a captured control step refresh, decided while the step is captured."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

MAX_PHASES = 16
"""The most control steps that a schedule may take to repeat, as each is captured as graphs of its own."""


@dataclass(frozen=True)
class SensorSchedule:
    """The physics steps at which sensors refresh, counted from the start of the simulation and shared by all worlds.

    The sensors refresh together again after the least common multiple of their intervals and the control step. As
    actions enter at every control step, that hyper-period is not one CUDA graph but one per control step in it, its
    phases, which replay in turn. A sensor refreshes at the end of its interval, so that one whose interval divides
    the control step refreshes on the control step's last physics step, which the observations read.
    """

    physics_steps: int
    """Physics steps per control step."""
    intervals: Mapping[str, int]
    """Physics steps between the refreshes of each sensor."""

    def __post_init__(self) -> None:
        if self.num_phases > MAX_PHASES:
            raise ValueError(
                f"The sensors refresh together only every {self.num_phases} control steps, and each is captured as a"
                f" CUDA graph, of at most {MAX_PHASES}. Choose update periods with a smaller common multiple. Physics"
                f" steps per control step: {self.physics_steps}; per refresh: {dict(self.intervals)}."
            )

    @property
    def num_phases(self) -> int:
        """Control steps until the schedule repeats."""
        return num_phases(self.physics_steps, self.intervals.values())

    def is_due(self, sensor: str, phase: int, substep: int) -> bool:
        """Whether a sensor refreshes after a physics step of a control step, both counted from 0."""
        return (phase * self.physics_steps + substep + 1) % self.intervals[sensor] == 0

    def is_due_in(self, sensor: str, phase: int) -> bool:
        """Whether a sensor refreshes at any physics step of a control step."""
        return any(self.is_due(sensor, phase, substep) for substep in range(self.physics_steps))


def num_phases(physics_steps: int, intervals: Iterable[int]) -> int:
    """Return the control steps of ``physics_steps`` after which sensors with these intervals refresh together again."""
    return math.lcm(physics_steps, *intervals) // physics_steps


def interval_steps(period: float, dt: float) -> int:
    """Return the steps of ``dt`` [s] after which an update ``period`` [s] has elapsed, at least 1, with the tolerance
    of the sensors' own clocks."""
    return max(1, math.ceil((period - 1e-6) / dt))
