# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""MuJoCo Warp solver implementation."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

import numpy as np
import warp as wp
from newton import CollisionPipeline, Contacts, Control, Model, State
from newton.solvers import SolverBase, SolverMuJoCo

from .newton_solver import NewtonSolver, solver_kwargs

if TYPE_CHECKING:
    from .mjwarp_solver_cfg import MJWarpSolverCfg
    from .mjwarp_tendon_control import MjWarpTendonControl

logger = logging.getLogger(__name__)

_OVERFLOW_LABELS = {
    "SOLVER_NCONMAX": "solver contact buffer (nconmax)",
    "CONTACT_PIPELINE": "collision pipeline contact buffer (rigid_contact_max)",
    "NEFC": "constraint rows (njmax)",
}


@wp.func
def _nonfinite(values: wp.array2d(dtype=Any), world: int, column: int) -> bool:
    return column < values.shape[1] and not wp.isfinite(values[world, column])


@wp.kernel(enable_backward=False)
def _find_nonfinite_solver_worlds(
    qpos: wp.array2d(dtype=wp.float32),
    qvel: wp.array2d(dtype=wp.float32),
    qacc: wp.array2d(dtype=wp.float32),
    qfrc_actuator: wp.array2d(dtype=wp.float32),
    qacc_warmstart: wp.array2d(dtype=wp.float32),
    qfrc_applied: wp.array2d(dtype=wp.float32),
    ctrl: wp.array2d(dtype=wp.float32),
    act: wp.array2d(dtype=wp.float32),
    xfrc_applied: wp.array2d(dtype=wp.spatial_vector),
    invalid_worlds: wp.array(dtype=wp.bool),
):
    world, column = wp.tid()
    if (
        _nonfinite(qpos, world, column)
        or _nonfinite(qvel, world, column)
        or _nonfinite(qacc, world, column)
        or _nonfinite(qfrc_actuator, world, column)
        or _nonfinite(qacc_warmstart, world, column)
        or _nonfinite(qfrc_applied, world, column)
        or _nonfinite(ctrl, world, column)
        or _nonfinite(act, world, column)
        or _nonfinite(xfrc_applied, world, column)
    ):
        invalid_worlds[world] = True


@wp.kernel(enable_backward=False)
def _accumulate_overflow(current: wp.array(dtype=wp.int32), accumulated: wp.array(dtype=wp.int32)):
    world = wp.tid()
    accumulated[world] = accumulated[world] | current[world]


class MJWarpSolver(NewtonSolver):
    """Newton's MuJoCo Warp solver, which steps in place on one state."""

    cfg: MJWarpSolverCfg

    solver_class = SolverMuJoCo
    single_state = True
    diagnostic_kinds = frozenset({SolverMuJoCo.ObservableKind.OVERFLOW})
    max_deterministic_mode = wp.DeterministicMode.RUN_TO_RUN

    @classmethod
    def applied_deterministic_mode(cls, cfg: MJWarpSolverCfg, mode: wp.DeterministicMode) -> wp.DeterministicMode:
        """MuJoCo on the CPU is reproducible on its own and Warp's mode does not reach it, so none applies."""
        if not cfg.use_mujoco_cpu:
            return mode
        if mode != wp.DeterministicMode.NOT_GUARANTEED:
            logger.info("MuJoCo CPU backend is already reproducible; Newton's deterministic mode is not applied.")
        return wp.DeterministicMode.NOT_GUARANTEED

    @classmethod
    def coupling_error(cls, cfg: MJWarpSolverCfg, in_place: bool) -> str | None:
        """MuJoCo on the CPU resets one global state, which a coupled entry cannot mask per world."""
        if cfg.use_mujoco_cpu:
            return (
                "enables MJWarpSolverCfg.use_mujoco_cpu, whose global reset state cannot yet preserve the per-world"
                " reset-mask lifecycle inside a coupled entry"
            )
        return None

    def __init__(
        self,
        cfg: MJWarpSolverCfg,
        model: Model,
        mode: wp.DeterministicMode,
        env_template: str | None = None,
        collision_args: dict[str, Any] | None = None,
    ):
        self._overflow: wp.array | None = None
        self._warned_overflow_bits = 0
        super().__init__(cfg, model, mode, env_template, collision_args)

    def build(self, model: Model, mode: wp.DeterministicMode, env_template: str | None) -> SolverMuJoCo:
        """Construct MuJoCo Warp; a determinism guarantee disables its sensor stage, which cannot honor it."""
        deterministic = mode != wp.DeterministicMode.NOT_GUARANTEED
        kwargs = solver_kwargs(self.solver_class, self.cfg, mode)
        if deterministic:
            kwargs["disable_sensors"] = True
        return self.solver_class(model, **kwargs)

    def init_diagnostics(self, observables: SolverBase.Observables) -> None:
        """Allocate a private accumulator for the overflow output supplied on every substep."""
        self._overflow = wp.zeros_like(observables.overflow)

    def supports_capture(self) -> bool:
        return not self.cfg.use_mujoco_cpu

    def uses_collision_pipeline(self) -> bool:
        return not self.cfg.use_mujoco_contacts

    def create_collision_pipeline(self, **kwargs) -> CollisionPipeline:
        """Size the pipeline once for MuJoCo's contacts, preserving a larger model capacity."""
        # The backend writes an explicit collision_cfg.rigid_contact_max to the model before building the solver.
        kwargs["rigid_contact_max"] = max(self.native.model.rigid_contact_max or 0, self.native.get_max_contact_count())
        return super().create_collision_pipeline(**kwargs)

    def create_contacts(self) -> Contacts:
        """Allocate contacts sized to MuJoCo's contact buffer for sensor contact indexing."""
        solver = self.native
        model = solver.model
        return Contacts(
            rigid_contact_max=solver.get_max_contact_count(),
            soft_contact_max=0,
            device=model.device,
        )

    def mark_non_finite_worlds(self, state: State, faults: wp.array) -> None:
        """Include MuJoCo's persistent solver buffers.

        CPU MuJoCo uses one global simulation and clears its history globally on reset, so a fault in
        its private buffers invalidates every environment. MJWarp checks each world's buffers separately.
        """
        super().mark_non_finite_worlds(state, faults)
        data = self.native.mj_data if self.cfg.use_mujoco_cpu else self.native.mjw_data
        arrays = (
            data.qpos,
            data.qvel,
            data.qacc,
            data.qfrc_actuator,
            data.qacc_warmstart,
            data.qfrc_applied,
            data.ctrl,
            data.act,
            data.xfrc_applied,
        )
        if self.cfg.use_mujoco_cpu:
            if any(not np.isfinite(array).all() for array in arrays):
                faults.fill_(True)
        else:
            wp.launch(
                _find_nonfinite_solver_worlds,
                dim=(data.qpos.shape[0], max(array.shape[1] for array in arrays)),
                inputs=arrays,
                outputs=[faults],
                device=faults.device,
            )

    def reset(self, state: State, world_mask: wp.array) -> None:
        """Clear solver history for masked worlds, preserving authored joint state.

        With ``flags=0`` MuJoCo zeroes only solver-owned buffers that persist across steps, leaving the authored joint
        state untouched; otherwise a NaN from one solve persists across resets through the warm start
        (https://github.com/newton-physics/newton/issues/1266). Newton imports the authored state on every step.
        """
        self.native.reset(state, world_mask=world_mask, flags=0)

    def step(
        self,
        state_in: State,
        state_out: State,
        control: Control,
        contacts: Contacts | None,
        dt: float,
        *,
        observables: SolverBase.Observables | None = None,
    ) -> None:
        """Retain every substep's overflow until the host checks the completed work."""
        super().step(state_in, state_out, control, contacts, dt, observables=observables)
        if self._overflow is not None:
            wp.launch(
                _accumulate_overflow,
                dim=self._overflow.size,
                inputs=[observables.overflow, self._overflow],
                device=self._overflow.device,
            )

    def check_step(self, debug: bool) -> None:
        """Report newly exhausted buffers and MuJoCo convergence statistics in debug mode."""
        if not debug:
            return
        if self._overflow is not None:
            _, mujoco_warp = SolverMuJoCo.import_mujoco()
            masks = self._overflow.numpy().copy()
            self._overflow.zero_()
            ignored = int(mujoco_warp.OverflowType.ITERATIONS | mujoco_warp.OverflowType.LS_ITERATIONS)
            new_bits = int(np.bitwise_or.reduce(masks)) & ~ignored & ~self._warned_overflow_bits
            if new_bits:
                self._warned_overflow_bits |= new_bits
                buffers = [
                    _OVERFLOW_LABELS.get(flag.name, flag.name.lower())
                    for flag in (*SolverMuJoCo.OverflowBits, *mujoco_warp.OverflowType)
                    if int(flag) & new_bits
                ]
                logger.warning(
                    "MJWarp capacity overflow: %s (%d local worlds; global world: %s). "
                    "Increase the named capacity; dropped contacts or constraints invalidate the simulation.",
                    ", ".join(buffers),
                    np.count_nonzero(masks[:-1] & new_bits),
                    bool(int(masks[-1]) & new_bits),
                )
        solver = self.native
        niter = solver.mjw_data.solver_niter.numpy()
        data = {"max": np.max(niter), "mean": np.mean(niter), "min": np.min(niter), "std": np.std(niter)}
        logger.info(f"Solver convergence data: {data}")
        if np.max(niter) == solver.mjw_model.opt.iterations:
            logger.warning(f"Solver didn't converge! max_iter={np.max(niter)}")

    @classmethod
    def fixed_tendon_control(cls, cfg: MJWarpSolverCfg, articulation, model: Model) -> MjWarpTendonControl | None:
        """Build the MuJoCo tendon adapter, or ``None`` when no MuJoCo actuator drives the articulation's tendons."""
        from .mjwarp_tendon_control import create_mjwarp_tendon_control

        return create_mjwarp_tendon_control(articulation, model)
