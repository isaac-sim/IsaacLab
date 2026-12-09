# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Device accumulation and host reporting for selected Newton observables."""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from typing import Any, ClassVar

import numpy as np
import warp as wp
from newton import Contacts, State
from newton.solvers import SolverBase, SolverMuJoCo

from .monitor_cfg import (
    MJWarpConvergenceMonitorCfg,
    MJWarpOverflowMonitorCfg,
    NewtonMonitorCfg,
    SolverResidualMonitorCfg,
)

logger = logging.getLogger(__name__)

_OVERFLOW_LABELS = {
    "SOLVER_NCONMAX": "solver contact buffer (nconmax)",
    "CONTACT_PIPELINE": "collision pipeline contact buffer (rigid_contact_max)",
    "NEFC": "constraint rows (njmax)",
}


class NewtonMonitor(ABC):
    """One device measurement and its reporting policy, owned by the backend producing its data.

    Subclasses bind their source array on construction and interpret completed batches in :meth:`message`.
    The backend constructs them with ``(cfg, solver, observables, step)`` before capture. Required observable
    kinds share allocation with other consumers; native diagnostic arrays can be bound directly.
    """

    observable_kinds: ClassVar[frozenset[str]] = frozenset()

    def __init__(self, cfg: NewtonMonitorCfg, source: wp.array, kernel: wp.Kernel, dtype: type, step: int) -> None:
        self.cfg = cfg
        self._current = source
        self._kernel = kernel
        self.accumulated = wp.zeros(source.size, dtype=dtype, device=source.device)
        self.next_report_step = step + cfg.interval

    def sample(
        self, contacts: Contacts | None, observables: SolverBase.Observables | None, state: State, dt: float
    ) -> None:
        """Retain every native solve using graph-safe device work."""
        wp.launch(self._kernel, self._current.size, [self._current, self.accumulated], device=self._current.device)

    def report(self, step: int) -> None:
        """Consume a due batch once, advancing the deadline before a possible exception."""
        if step < self.next_report_step:
            return
        self.next_report_step = step + self.cfg.interval
        values = self.accumulated.numpy().copy()
        self.accumulated.zero_()
        message = self.message(values)
        if message is not None:
            if self.cfg.action == "raise":
                raise RuntimeError(message)
            logger.warning("%s", message)

    @abstractmethod
    def message(self, values: np.ndarray) -> str | None:
        """Describe a failed condition, or return ``None`` for a successful batch."""


class MJWarpOverflowMonitor(NewtonMonitor):
    """Keep capacity failures until host completion, including failures before a clean final substep."""

    observable_kinds: ClassVar[frozenset[str]] = frozenset({SolverMuJoCo.ObservableKind.OVERFLOW})

    def __init__(
        self, cfg: MJWarpOverflowMonitorCfg, solver: SolverMuJoCo, observables: SolverBase.Observables, step: int
    ) -> None:
        super().__init__(cfg, observables.overflow, _accumulate_overflow, wp.int32, step)
        self._warned_bits = 0
        _, mujoco_warp = solver.import_mujoco()
        self._ignored_bits = int(mujoco_warp.OverflowType.ITERATIONS | mujoco_warp.OverflowType.LS_ITERATIONS)
        self._flags = (*solver.OverflowBits, *mujoco_warp.OverflowType)

    def message(self, masks: np.ndarray) -> str | None:
        """Name each exhausted buffer once for warnings, or on every failing batch for exceptions."""
        active = int(np.bitwise_or.reduce(masks)) & ~self._ignored_bits
        reported = active if self.cfg.action == "raise" else active & ~self._warned_bits
        if not reported:
            return None
        buffers = [_OVERFLOW_LABELS.get(flag.name, flag.name.lower()) for flag in self._flags if int(flag) & reported]
        self._warned_bits |= reported
        return (
            f"MJWarp capacity overflow: {', '.join(buffers)} "
            f"({np.count_nonzero(masks[:-1] & reported)} local worlds; "
            f"global world: {bool(int(masks[-1]) & reported)}). "
            "Increase the named capacity; dropped contacts or constraints invalidate the simulation."
        )


class SolverResidualMonitor(NewtonMonitor):
    """Retain each world's worst residual, independently of the solver producing the observable."""

    observable_kinds: ClassVar[frozenset[str]] = frozenset({SolverBase.ObservableKind.SOLVER_RESIDUAL})

    def __init__(
        self, cfg: SolverResidualMonitorCfg, solver: SolverBase, observables: SolverBase.Observables, step: int
    ) -> None:
        super().__init__(cfg, observables.solver_residual, _accumulate_max, wp.float32, step)

    def message(self, peaks: np.ndarray) -> str | None:
        """Report worlds exceeding the configured tolerance."""
        failed = peaks > self.cfg.tolerance
        if not failed.any():
            return None
        return (
            f"Solver residual exceeded {self.cfg.tolerance}: maximum {peaks.max()} "
            f"({np.count_nonzero(failed[:-1])} local worlds; global world: {bool(failed[-1])})."
        )


class MJWarpConvergenceMonitor(NewtonMonitor):
    """Retain peak iteration counts from MuJoCo's native diagnostics, including coupled entries."""

    def __init__(
        self,
        cfg: MJWarpConvergenceMonitorCfg,
        solver: SolverBase,
        observables: SolverBase.Observables | None,
        step: int,
    ) -> None:
        solver = solver if cfg.entry is None else solver.solver(cfg.entry)
        if solver.use_mujoco_cpu:
            source = wp.array(solver.mj_data.solver_niter, copy=False, device="cpu")
            self._limit = solver.mj_model.opt.iterations
        else:
            source = solver.mjw_data.solver_niter.flatten()
            self._limit = solver.mjw_model.opt.iterations
        super().__init__(cfg, source, _accumulate_max, wp.float32, step)

    def message(self, peaks: np.ndarray) -> str | None:
        """Log convergence statistics and report iteration exhaustion."""
        data = {"max": peaks.max(), "mean": peaks.mean(), "min": peaks.min(), "std": peaks.std()}
        logger.info("Solver convergence data%s: %s", "" if self.cfg.entry is None else f" ({self.cfg.entry})", data)
        label = "MuJoCo" if self.cfg.entry is None else f"MuJoCo entry {self.cfg.entry!r}"
        return f"{label} iteration limit reached: max_iter={peaks.max()}" if peaks.max() >= self._limit else None


@wp.kernel(enable_backward=False)
def _accumulate_overflow(current: wp.array(dtype=wp.int32), accumulated: wp.array(dtype=wp.int32)):
    world = wp.tid()
    accumulated[world] = accumulated[world] | current[world]


@wp.kernel(enable_backward=False)
def _accumulate_max(current: wp.array(dtype=Any), accumulated: wp.array(dtype=wp.float32)):
    world = wp.tid()
    value = wp.float32(current[world])
    if not wp.isfinite(value):
        value = wp.inf
    accumulated[world] = wp.max(accumulated[world], value)
