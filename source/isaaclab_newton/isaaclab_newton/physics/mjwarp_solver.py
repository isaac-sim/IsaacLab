# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""MuJoCo Warp solver implementation."""

from __future__ import annotations

import inspect
import logging
from typing import TYPE_CHECKING, Any

import numpy as np
import warp as wp
from newton import CollisionPipeline, Contacts, Model, State
from newton.solvers import SolverMuJoCo

from .newton_solver import NewtonSolver, solver_kwargs

if TYPE_CHECKING:
    from newton.solvers import SolverBase

    from .mjwarp_solver_cfg import MJWarpSolverCfg
    from .mjwarp_tendon_control import MjWarpTendonControl

logger = logging.getLogger(__name__)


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


class MJWarpSolver(NewtonSolver):
    """Newton's MuJoCo Warp solver, which steps in place on one state."""

    cfg: MJWarpSolverCfg

    solver_class = SolverMuJoCo
    single_state = True
    max_deterministic_mode = wp.DeterministicMode.RUN_TO_RUN

    _overflow: wp.array | None = None
    """Overflow bits accumulated since the last check; allocated with the debug observables."""

    _warned_overflow_bits: int = 0
    """Overflow bits already reported."""

    _supports_substep_state_flags: bool | None = None
    """Cached capability check for Newton's ``state_in_flags`` / ``state_out_flags`` support."""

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

    def build(self, model: Model, mode: wp.DeterministicMode, env_template: str | None) -> SolverMuJoCo:
        """Construct MuJoCo Warp; a determinism guarantee disables its sensor stage, which cannot honor it."""
        deterministic = mode != wp.DeterministicMode.NOT_GUARANTEED
        kwargs = solver_kwargs(self.solver_class, self.cfg, mode)
        if deterministic:
            kwargs["disable_sensors"] = True
        return self.solver_class(model, **kwargs)

    def supports_capture(self) -> bool:
        return not self.cfg.use_mujoco_cpu

    def supports_substep_state_flags(self) -> bool:
        """Skip inner-substep state sync on GPU MuJoCo Warp with MuJoCo contacts when Newton supports step flags.

        A subclass that overrides :meth:`step` keeps the old signature unless it opts in by overriding this method.
        """
        if self.cfg.use_mujoco_cpu or not self.cfg.use_mujoco_contacts:
            return False
        if type(self).step is not NewtonSolver.step and type(self).supports_substep_state_flags is (
            MJWarpSolver.supports_substep_state_flags
        ):
            return False
        if self._supports_substep_state_flags is None:
            params = inspect.signature(self.native.step).parameters
            self._supports_substep_state_flags = "state_in_flags" in params and "state_out_flags" in params
        return self._supports_substep_state_flags

    def substep_state_flags_support_observables(self, *observables: SolverBase.Observables | None) -> bool:
        """MuJoCo converts ``QACC_SMOOTH`` from the input joint state, which inner substeps must keep synchronized."""
        # Older pinned Newton releases do not declare QACC_SMOOTH; its name is stable.
        kind = getattr(SolverMuJoCo.ObservableKind, "QACC_SMOOTH", "qacc_smooth")
        return not any(obs is not None and obs.is_requested(kind) for obs in observables)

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

    @classmethod
    def fixed_tendon_control(cls, cfg: MJWarpSolverCfg, articulation, model: Model) -> MjWarpTendonControl | None:
        """Build the MuJoCo tendon adapter, or ``None`` when no MuJoCo actuator drives the articulation's tendons."""
        from .mjwarp_tendon_control import create_mjwarp_tendon_control

        return create_mjwarp_tendon_control(articulation, model)
