# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Configuration for scheduled observation faults."""

from __future__ import annotations

import math
from dataclasses import MISSING
from typing import TYPE_CHECKING, Literal

from .. import configclass

if TYPE_CHECKING:
    from .fault_model import FaultModel


@configclass
class FaultSpecCfg:
    """One fault window per episode. Times count control steps from the reset observation (step zero)."""

    kind: Literal["dropout", "freeze", "bias_drift"] = MISSING
    """Replace the reading, hold its value at onset, or add a deterministic linear bias."""

    magnitude: float = 0.0
    """Dropout replacement value or signed bias increment per control step. Unused for freeze.

    For ``bias_drift``, the offset at step ``t`` is ``(t - onset + 1) * magnitude`` during the
    fault window. Recovery fades the final offset linearly to zero. Without a duration, the
    offset grows until reset. There is no stochastic drift term.
    """

    index_range: tuple[int, int] | None = None
    """Half-open component range on the last axis. Defaults to the whole observation."""

    env_ids: list[int] | None = None
    """Environment indices to affect. Defaults to all environments."""

    onset: int | tuple[int, int] = 0
    """First affected step, or inclusive bounds for a uniform integer draw on reset."""

    duration: int | tuple[int, int] | None = None
    """Number of fully affected steps, or inclusive bounds. None keeps the fault until reset."""

    recovery: int = 0
    """Additional steps to blend linearly back to the live reading. Zero restores it immediately."""

    def validate_config(self) -> None:
        """Check the fault and its time and component ranges."""
        if self.kind not in ("dropout", "freeze", "bias_drift"):
            raise ValueError(f"Unknown observation fault: {self.kind}")
        if not math.isfinite(self.magnitude):
            raise ValueError("Fault magnitude must be finite.")
        if type(self.recovery) is not int or self.recovery < 0 or (self.recovery and self.duration is None):
            raise ValueError("Recovery requires a non-negative step count and a finite duration.")
        for name, value, minimum in (("onset", self.onset, 0), ("duration", self.duration, 1)):
            if name == "duration" and value is None:
                continue
            bounds = value if isinstance(value, (tuple, list)) else (value, value)
            if (
                len(bounds) != 2
                or any(type(v) is not int for v in bounds)
                or not minimum <= bounds[0] <= bounds[1] < 2**31 - 1
            ):
                raise ValueError(f"Invalid {name}: expected an integer or ordered inclusive bounds >= {minimum}.")
            if name == "duration" and bounds[1] + self.recovery >= 2**31:
                raise ValueError("Duration and recovery must fit in a signed 32-bit step count.")
        if self.index_range is not None and (
            len(self.index_range) != 2
            or any(type(i) is not int for i in self.index_range)
            or not 0 <= self.index_range[0] < self.index_range[1]
        ):
            raise ValueError("index_range must select a non-empty range of components.")


@configclass
class FaultModelCfg:
    """Configuration for a sequence of observation faults."""

    class_type: type[FaultModel] | str = "{DIR}.fault_model:FaultModel"
    """Implementation constructed by the environment."""

    faults: list[FaultSpecCfg] = []
    """Faults applied in order. An empty list is a matched control with no changes to observations."""
