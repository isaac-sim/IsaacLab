# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Device accumulation and host reporting for selected Newton observables."""

from __future__ import annotations

import logging
from typing import ClassVar, Protocol

import numpy as np
import warp as wp
from newton import Contacts, State
from newton.solvers import SolverBase, SolverMuJoCo

from .monitor_cfg import MJWarpOverflowMonitorCfg, NewtonMonitorCfg, SolverResidualMonitorCfg

logger = logging.getLogger(__name__)

_OVERFLOW_LABELS = {
    "SOLVER_NCONMAX": "solver contact buffer (nconmax)",
    "CONTACT_PIPELINE": "collision pipeline contact buffer (rigid_contact_max)",
    "NEFC": "constraint rows (njmax)",
}


@wp.kernel(enable_backward=False)
def _accumulate_overflow(current: wp.array(dtype=wp.int32), accumulated: wp.array(dtype=wp.int32)):
    world = wp.tid()
    accumulated[world] = accumulated[world] | current[world]


@wp.kernel(enable_backward=False)
def _accumulate_residual(current: wp.array(dtype=wp.float32), accumulated: wp.array(dtype=wp.float32)):
    world = wp.tid()
    value = current[world]
    if not wp.isfinite(value):
        value = wp.inf
    accumulated[world] = wp.max(accumulated[world], value)


class NewtonMonitor(Protocol):
    """One observable consumer, owned by the backend that produces its data.

    The backend constructs it with ``(cfg, solver, observables)`` before capture. Monitors declare
    their required kinds once; the native solver validates support when allocating the shared outputs.
    """

    observable_kinds: ClassVar[frozenset[str]]
    cfg: NewtonMonitorCfg

    def sample(self, contacts: Contacts | None, observables: SolverBase.Observables, state: State, dt: float) -> None:
        """Accumulate device data after every native solve, without host reads."""
        ...

    def report(self) -> None:
        """Consume accumulated work on the host at the configured reporting boundary."""
        ...


class MJWarpOverflowMonitor:
    """Keep capacity failures until host completion, including failures before a clean final substep."""

    observable_kinds = frozenset({SolverMuJoCo.ObservableKind.OVERFLOW})

    def __init__(self, cfg: MJWarpOverflowMonitorCfg, solver: SolverMuJoCo, observables: SolverBase.Observables):
        self.cfg = cfg
        self._current = observables.overflow
        self.accumulated = wp.zeros_like(self._current)
        self._warned_bits = 0
        _, mujoco_warp = solver.import_mujoco()
        self._ignored_bits = int(mujoco_warp.OverflowType.ITERATIONS | mujoco_warp.OverflowType.LS_ITERATIONS)
        self._flags = (*solver.OverflowBits, *mujoco_warp.OverflowType)

    def sample(self, contacts, observables, state, dt) -> None:
        """Accumulate on the device after each native solve; no host reads or Python data decisions."""
        wp.launch(
            _accumulate_overflow,
            self.accumulated.size,
            [self._current, self.accumulated],
            device=self.accumulated.device,
        )

    def report(self) -> None:
        """Consume the completed batch and warn once per buffer, or raise for each failing batch."""
        masks = self.accumulated.numpy().copy()
        self.accumulated.zero_()
        active = int(np.bitwise_or.reduce(masks)) & ~self._ignored_bits
        reported = active if self.cfg.action == "raise" else active & ~self._warned_bits
        if not reported:
            return
        buffers = [_OVERFLOW_LABELS.get(flag.name, flag.name.lower()) for flag in self._flags if int(flag) & reported]
        message = (
            f"MJWarp capacity overflow: {', '.join(buffers)} "
            f"({np.count_nonzero(masks[:-1] & reported)} local worlds; "
            f"global world: {bool(int(masks[-1]) & reported)}). "
            "Increase the named capacity; dropped contacts or constraints invalidate the simulation."
        )
        if self.cfg.action == "raise":
            raise RuntimeError(message)
        self._warned_bits |= reported
        logger.warning("%s", message)


class SolverResidualMonitor:
    """Retain each world's worst residual, independently of the solver producing the observable."""

    observable_kinds = frozenset({SolverBase.ObservableKind.SOLVER_RESIDUAL})

    def __init__(self, cfg: SolverResidualMonitorCfg, solver: SolverBase, observables: SolverBase.Observables):
        self.cfg = cfg
        self._current = observables.solver_residual
        self.accumulated = wp.zeros_like(self._current)

    def sample(self, contacts, observables, state, dt) -> None:
        """Accumulate each world's maximum, retaining nonfinite results as failures."""
        wp.launch(
            _accumulate_residual,
            self.accumulated.size,
            [self._current, self.accumulated],
            device=self.accumulated.device,
        )

    def report(self) -> None:
        """Consume the batch and report worlds exceeding the configured tolerance."""
        peaks = self.accumulated.numpy().copy()
        self.accumulated.zero_()
        failed = peaks > self.cfg.tolerance
        if not failed.any():
            return
        message = (
            f"Solver residual exceeded {self.cfg.tolerance}: maximum {peaks.max()} "
            f"({np.count_nonzero(failed[:-1])} local worlds; global world: {bool(failed[-1])})."
        )
        if self.cfg.action == "raise":
            raise RuntimeError(message)
        logger.warning("%s", message)
