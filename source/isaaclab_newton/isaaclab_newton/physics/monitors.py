# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Device accumulation and host reporting of solver measurements."""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import ClassVar

import numpy as np
import warp as wp
from newton import Contacts, State
from newton.solvers import SolverBase, SolverMuJoCo

from .monitor_cfg import MJWarpConvergenceMonitorCfg, MJWarpOverflowMonitorCfg, NewtonMonitorCfg

logger = logging.getLogger(__name__)

_OVERFLOW_LABELS = {
    "SOLVER_NCONMAX": "solver contact buffer (nconmax)",
    "CONTACT_PIPELINE": "collision pipeline contact buffer (rigid_contact_max)",
    "NEFC": "constraint rows (njmax)",
}


class NewtonMonitor:
    """Accumulate one per-world ``int32`` measurement on the device and report it from the host.

    The backend builds each monitor with ``(cfg, solver, observables, step)`` before graph capture, where
    ``observables`` holds the :attr:`observable_kinds` it requested and ``step`` is the completed physics-step
    count. A subclass binds its source array and passes ``(cfg, source, step)`` to this constructor.
    """

    observable_kinds: ClassVar[frozenset[str]] = frozenset()
    """Solver outputs the monitor reads, allocated alongside every other consumer's."""

    accumulate: ClassVar[Callable]
    """Warp builtin folding each world's latest value into the accumulated value, such as :func:`warp.max`."""

    def __init__(self, cfg: NewtonMonitorCfg, source: wp.array, step: int) -> None:
        self.cfg = cfg
        self._source = source
        self.accumulated = wp.zeros_like(source)
        self.next_report_step = step + cfg.interval

    def sample(
        self, contacts: Contacts | None, observables: SolverBase.Observables | None, state: State, dt: float
    ) -> None:
        """Fold the latest solve into the accumulated values; safe inside graph capture."""
        wp.map(self.accumulate, self._source, self.accumulated, out=self.accumulated)

    def report(self, step: int) -> None:
        """Consume the batch once it is due, and warn or raise when :meth:`message` describes a failure."""
        if step < self.next_report_step:
            return
        self.next_report_step = step + self.cfg.interval
        message = self.message(self.accumulated.numpy())
        self.accumulated.zero_()
        if message is None:
            return
        if self.cfg.action == "raise":
            raise RuntimeError(message)
        logger.warning(message)

    def message(self, values: np.ndarray) -> str | None:
        """Describe a failure in one batch of per-world values, or return ``None``."""
        raise NotImplementedError


class MJWarpOverflowMonitor(NewtonMonitor):
    """Retain every substep's capacity-overflow bits, excluding ordinary iteration limits."""

    observable_kinds: ClassVar[frozenset[str]] = frozenset({SolverMuJoCo.ObservableKind.OVERFLOW})
    accumulate: ClassVar[Callable] = wp.bit_or

    def __init__(
        self, cfg: MJWarpOverflowMonitorCfg, solver: SolverMuJoCo, observables: SolverBase.Observables, step: int
    ) -> None:
        super().__init__(cfg, observables.overflow, step)
        _, mujoco_warp = solver.import_mujoco()
        self._ignored = int(mujoco_warp.OverflowType.ITERATIONS | mujoco_warp.OverflowType.LS_ITERATIONS)
        self._flags = (*solver.OverflowBits, *mujoco_warp.OverflowType)
        self._warned = 0

    def message(self, masks: np.ndarray) -> str | None:
        active = int(np.bitwise_or.reduce(masks)) & ~self._ignored
        reported = active if self.cfg.action == "raise" else active & ~self._warned
        if not reported:
            return None
        self._warned |= reported
        buffers = [_OVERFLOW_LABELS.get(flag.name, flag.name.lower()) for flag in self._flags if int(flag) & reported]
        return (
            f"MJWarp capacity overflow: {', '.join(buffers)} ({np.count_nonzero(masks[:-1] & reported)} local worlds;"
            f" global world: {bool(masks[-1] & reported)}). Increase the named capacity; dropped contacts or"
            " constraints invalidate the simulation."
        )


class MJWarpConvergenceMonitor(NewtonMonitor):
    """Retain each world's peak MJWarp iteration count, read from MuJoCo Warp's native solver data."""

    accumulate: ClassVar[Callable] = wp.max

    def __init__(
        self,
        cfg: MJWarpConvergenceMonitorCfg,
        solver: SolverMuJoCo,
        observables: SolverBase.Observables | None,
        step: int,
    ) -> None:
        super().__init__(cfg, solver.mjw_data.solver_niter.flatten(), step)
        self._limit = solver.mjw_model.opt.iterations

    def message(self, peaks: np.ndarray) -> str | None:
        limited = peaks >= self._limit
        if not limited.any():
            return None
        return (
            f"MJWarp reached its {self._limit}-iteration limit in {np.count_nonzero(limited)} worlds"
            f" (peak iterations: mean {peaks.mean():.1f}, min {peaks.min()}). Raise the iteration limit or"
            " tolerance, or check the scene for conflicting constraints."
        )
