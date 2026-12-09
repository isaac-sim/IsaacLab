# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Explicit consumers of native solver observables."""

from __future__ import annotations

from dataclasses import MISSING
from math import isfinite
from typing import TYPE_CHECKING, Literal

from isaaclab.utils import configclass

if TYPE_CHECKING:
    from .monitors import NewtonMonitor


@configclass
class NewtonMonitorCfg:
    """Construct a monitor with ``(cfg, solver, observables, step)`` before graph capture.

    ``sample(contacts, observables, state, dt)`` runs through the existing post-solve callback and must
    issue graph-safe device work. ``report(step)`` runs on the host after completed work. A monitor owns
    its accumulation, interpretation, and reporting; the solver only produces its requested outputs.
    """

    class_type: type[NewtonMonitor] | str = MISSING
    """Monitor implementation, rebuilt with every new native solver."""
    interval: int = 1
    """Minimum completed physics steps between reports, rounded up to the next host completion boundary.

    All intervening substeps are still sampled. An outer graph finishes before reporting, even when
    it advances more than this interval. Increasing the interval delays both reports and exceptions.
    """
    action: Literal["warn", "raise"] = "warn"
    """How the monitor reports a failed condition."""

    def validate_config(self) -> None:
        """Reject invalid reporting policies before allocating native resources."""
        if not isinstance(self.interval, int) or isinstance(self.interval, bool) or self.interval < 1:
            raise ValueError("Monitor interval must be a positive integer number of physics steps.")
        if self.action not in ("warn", "raise"):
            raise ValueError("Monitor action must be 'warn' or 'raise'.")


@configclass
class MJWarpOverflowMonitorCfg(NewtonMonitorCfg):
    """Report accumulated capacity overflow, excluding ordinary iteration limits.

    Warnings name each exhausted buffer once per solver lifetime. Exceptions report each failing batch.
    """

    class_type: type[NewtonMonitor] | str = "{DIR}.monitors:MJWarpOverflowMonitor"


@configclass
class SolverResidualMonitorCfg(NewtonMonitorCfg):
    """Report per-world residuals exceeding a solver-specific tolerance, or nonfinite residuals.

    Newton defines residuals as nonnegative; their units and scales depend on the selected solver.
    The tolerance must therefore be explicit. Every substep contributes to each world's maximum.
    """

    class_type: type[NewtonMonitor] | str = "{DIR}.monitors:SolverResidualMonitor"
    tolerance: float = MISSING
    """Largest acceptable residual in this solver's units."""

    def validate_config(self) -> None:
        super().validate_config()
        if not isfinite(self.tolerance) or self.tolerance < 0:
            raise ValueError("Residual tolerance must be finite and nonnegative.")


@configclass
class MJWarpConvergenceMonitorCfg(NewtonMonitorCfg):
    """Report peak iteration statistics and warn or raise when the solver reaches its iteration limit."""

    class_type: type[NewtonMonitor] | str = "{DIR}.monitors:MJWarpConvergenceMonitor"
    entry: str | None = None
    """Named coupled-solver entry to monitor, or ``None`` for a standalone MJWarp solver."""
