# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Configuration of solver measurements reported from completed device work."""

from __future__ import annotations

from dataclasses import MISSING
from typing import TYPE_CHECKING, Literal

from isaaclab.utils import configclass

if TYPE_CHECKING:
    from .monitors import NewtonMonitor


@configclass
class NewtonMonitorCfg:
    """One solver measurement, sampled after every substep and reported every :attr:`interval` physics steps."""

    class_type: type[NewtonMonitor] | str = MISSING
    """Monitor implementation, rebuilt with every new native solver."""

    interval: int = 100
    """Minimum completed physics steps between reports.

    Every intervening substep is still sampled, and each report reads the device once. A report waits for the next
    host completion boundary, so a captured loop finishes before a warning or exception. Samples still pending when
    the backend closes, including on a hard reset, are reported then.
    """

    action: Literal["warn", "raise"] = "warn"
    """Whether a failed condition logs a warning or raises :class:`RuntimeError`."""

    def validate_config(self) -> None:
        """Reject reporting policies the monitor cannot follow."""
        if isinstance(self.interval, bool) or not isinstance(self.interval, int) or self.interval < 1:
            raise ValueError("Monitor interval must be a positive integer number of physics steps.")
        if self.action not in ("warn", "raise"):
            raise ValueError("Monitor action must be 'warn' or 'raise'.")


@configclass
class MJWarpOverflowMonitorCfg(NewtonMonitorCfg):
    """Report exhausted MJWarp capacities, naming each buffer once per solver when warning."""

    class_type: type[NewtonMonitor] | str = "{DIR}.monitors:MJWarpOverflowMonitor"


@configclass
class SteelOverflowMonitorCfg(NewtonMonitorCfg):
    """Report Steel constraint capacity losses. Rejected solver inputs require the native status check."""

    class_type: type[NewtonMonitor] | str = "{DIR}.monitors:SteelOverflowMonitor"
