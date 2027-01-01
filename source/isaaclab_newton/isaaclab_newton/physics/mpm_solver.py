# Copyright (c) 2022-2027, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Implicit MPM solver implementation and reset helpers."""

from __future__ import annotations

import re
import warnings
from typing import TYPE_CHECKING

import warp as wp
from newton import BodyFlags, Contacts, Control, Model, ModelBuilder, ModelFlags, State, StateFlags
from newton.solvers import SolverBase, SolverImplicitMPM
from warp.fem import TemporaryStore

from isaaclab.sim import SimulationContext

from .mpm_solver_cfg import MPMSolverCfg
from .newton_solver import NewtonSolver

if TYPE_CHECKING:
    from pxr import Usd

    from .newton_backend import NewtonBackend


def _canonical_collider_velocity_mode(solver_cfg: MPMSolverCfg) -> str:
    """Resolve deprecated collider-velocity aliases used by older configurations."""
    collider_velocity_mode = solver_cfg.collider_velocity_mode
    deprecated_velocity_modes = {
        "instantaneous": "forward",
        "finite_difference": "backward",
    }
    if replacement := deprecated_velocity_modes.get(collider_velocity_mode):
        warnings.warn(
            f"collider_velocity_mode={collider_velocity_mode!r} is deprecated; use {replacement!r} instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        collider_velocity_mode = replacement
    return collider_velocity_mode


def _make_solver_config(solver_cfg: MPMSolverCfg, scene_prim: Usd.Prim | None = None) -> SolverImplicitMPM.Config:
    """Build Newton's implicit MPM config, consuming authored USD when available."""
    collider_velocity_mode = _canonical_collider_velocity_mode(solver_cfg)
    values = {
        "max_iterations": solver_cfg.max_iterations,
        "tolerance": solver_cfg.tolerance,
        "solver": solver_cfg.solver,
        "warmstart_mode": solver_cfg.warmstart_mode,
        "collider_velocity_mode": collider_velocity_mode,
        "voxel_size": solver_cfg.voxel_size,
        "grid_type": solver_cfg.grid_type,
        "grid_padding": solver_cfg.grid_padding,
        "max_active_cell_count": solver_cfg.max_active_cell_count,
        "max_leaf_node_count": solver_cfg.max_leaf_node_count,
        "max_lower_node_count": solver_cfg.max_lower_node_count,
        "max_upper_node_count": solver_cfg.max_upper_node_count,
        "separate_worlds": solver_cfg.separate_worlds,
        "transfer_scheme": solver_cfg.transfer_scheme,
        "integration_scheme": solver_cfg.integration_scheme,
        "critical_fraction": solver_cfg.critical_fraction,
        "air_drag": solver_cfg.air_drag,
        "collider_normal_from_sdf_gradient": solver_cfg.collider_normal_from_sdf_gradient,
        "collider_basis": solver_cfg.collider_basis,
        "strain_basis": solver_cfg.strain_basis,
        "velocity_basis": solver_cfg.velocity_basis,
    }
    if solver_cfg.max_active_particle_count != -1:
        if not hasattr(SolverImplicitMPM.Config, "max_active_particle_count"):
            raise RuntimeError(
                "Bounded evaluation requires newton-physics/newton#6042 (Config.max_active_particle_count)."
            )
        values["max_active_particle_count"] = solver_cfg.max_active_particle_count
    if scene_prim is None:
        return SolverImplicitMPM.Config(**values)

    config = SolverImplicitMPM.Config.create_from_usd(scene_prim)
    # Retain the cfg's Python values after validating the authored schema. USD
    # float attributes otherwise quantize grid-sensitive values to float32.
    for name, value in values.items():
        setattr(config, name, value)
    return config


def _author_mpm_scene_config(scene_prim: Usd.Prim, solver_cfg: MPMSolverCfg) -> None:
    """Author schema-representable MPM solver settings on a physics scene."""
    from pxr import Sdf, Vt  # noqa: PLC0415

    if not scene_prim.AddAppliedSchema("NewtonMPMSceneAPI"):
        raise RuntimeError(f"Failed to apply NewtonMPMSceneAPI to '{scene_prim.GetPath()}'.")

    rheology_solvers = (solver_cfg.solver,) if isinstance(solver_cfg.solver, str) else solver_cfg.solver

    attributes = {
        "newton:maxSolverIterations": solver_cfg.max_iterations,
        "newton:mpm:tolerance": solver_cfg.tolerance,
        "newton:mpm:rheologySolvers": Vt.TokenArray(rheology_solvers),
        "newton:mpm:voxelSize": solver_cfg.voxel_size,
        "newton:mpm:gridType": solver_cfg.grid_type,
        "newton:mpm:gridPadding": solver_cfg.grid_padding,
        "newton:mpm:maxActiveCellCount": solver_cfg.max_active_cell_count,
        "newton:mpm:transferScheme": solver_cfg.transfer_scheme,
        "newton:mpm:integrationScheme": solver_cfg.integration_scheme,
        "newton:mpm:criticalFraction": solver_cfg.critical_fraction,
        "newton:mpm:airDrag": solver_cfg.air_drag,
    }
    attributes.update(_basis_attributes("collider", solver_cfg.collider_basis))
    attributes.update(_basis_attributes("strain", solver_cfg.strain_basis))
    attributes.update(_basis_attributes("velocity", solver_cfg.velocity_basis))
    for name, value in attributes.items():
        if name == "newton:mpm:rheologySolvers":
            type_name = Sdf.ValueTypeNames.TokenArray
        elif isinstance(value, bool):
            type_name = Sdf.ValueTypeNames.Bool
        elif isinstance(value, int):
            type_name = Sdf.ValueTypeNames.Int
        elif isinstance(value, str):
            type_name = Sdf.ValueTypeNames.Token
        else:
            type_name = Sdf.ValueTypeNames.Float
        scene_prim.CreateAttribute(name, type_name, custom=False, variability=Sdf.VariabilityUniform).Set(value)


def _basis_attributes(prefix: str, basis: str) -> dict[str, object]:
    """Expand a compact Newton basis name into newton-usd-schemas attributes."""
    if basis.startswith("pic"):
        if prefix == "velocity":
            raise ValueError("The MPM velocity basis cannot use a particle basis.")
        basis_type, order, discontinuous = "particle", 0, False
    else:
        matched = re.fullmatch(r"([PQBS])([0-9]+)(d?)", basis)
        if matched is None:
            raise ValueError(f"Unsupported MPM {prefix} basis {basis!r}.")
        basis_prefix = matched.group(1)
        order = int(matched.group(2))
        discontinuous = order == 0 or bool(matched.group(3))
        if basis_prefix == "P" and order > 0 and not discontinuous:
            raise ValueError(f"Unsupported MPM {prefix} basis {basis!r}: positive-order P bases must be discontinuous.")
        if (prefix == "strain" and basis_prefix in "BS") or (
            prefix == "velocity" and (basis_prefix not in "QB" or not 1 <= order <= 3)
        ):
            return {}
        if basis_prefix in "BS" and not 1 <= order <= 3:
            return {}
        basis_type = {
            "P": "linear",
            "Q": "trilinear",
            "B": "bspline",
            "S": "serendipity",
        }[basis_prefix]

    namespace = f"newton:mpm:{prefix}"
    attributes: dict[str, object] = {
        f"{namespace}BasisType": basis_type,
        f"{namespace}BasisOrder": order,
    }
    if prefix != "velocity":
        attributes[f"{namespace}DiscontinuousBasis"] = discontinuous
    return attributes


def implicit_mpm_solvers(solver: SolverBase | None) -> tuple[SolverImplicitMPM, ...]:
    """Return a direct implicit-MPM solver, or the implicit-MPM entries of a coupled solver."""
    if isinstance(solver, SolverImplicitMPM):
        return (solver,)
    if solver is None or not hasattr(solver, "entry_names") or not hasattr(solver, "solver"):
        return ()
    return tuple(
        entry_solver
        for name in solver.entry_names()
        if isinstance((entry_solver := solver.solver(name)), SolverImplicitMPM)
    )


def mpm_supports_graph_capture(solver: SolverImplicitMPM) -> bool:
    """Return whether an implicit-MPM solver satisfies Newton's capture contract."""
    if solver.grid_type == "fixed":
        # An unbounded active partition reads its cell count back to the CPU on every step.
        return solver.max_active_cell_count > 0
    if solver.grid_type != "sparse":
        return False
    strain_rebuild_safe = solver.strain_basis.startswith("pic") or solver.strain_basis in ("P0", "P1d", "Q1d", "Q1")
    collider_rebuild_safe = solver.collider_basis.startswith("pic") or solver.collider_basis in ("Q1", "S2", "S3")
    return (
        solver.max_active_cell_count > 0
        and solver.grid_padding == 0
        and solver.velocity_basis in ("Q1", "B2")
        and strain_rebuild_safe
        and collider_rebuild_safe
    )


def mpm_solver_config(cfg: MPMSolverCfg) -> SolverImplicitMPM.Config:
    """Return Newton's implicit MPM configuration, authored on the current stage's physics scene first."""
    scene_prim = None
    sim = SimulationContext.from_stage()
    if sim is not None:
        scene_prim = sim.stage.GetPrimAtPath(sim.cfg.physics_prim_path)
        _author_mpm_scene_config(scene_prim, cfg)
    return _make_solver_config(cfg, scene_prim)


class MPMSolver(NewtonSolver):
    """Newton's implicit MPM solver, which steps particle materials in place on one state."""

    cfg: MPMSolverCfg

    particle_wake: wp.array | None = None
    """Per-particle boolean requests when sleeping is enabled. Update in place before stepping."""

    native_config: SolverImplicitMPM.Config
    """Resolved configuration shared by the native solver and its streaming pool."""

    streaming_pool = None
    """Optional particle pool whose device-side errors must be checked after replay."""

    solver_class = SolverImplicitMPM
    single_state = True
    contact_sensors = False

    @classmethod
    def prepare_builder(cls, cfg: MPMSolverCfg, builder: ModelBuilder) -> None:
        """Normalize rigid colliders before solver construction.

        Newton's implicit MPM treats positive-mass body colliders as finite-mass colliders, so kinematic bodies lose
        their mass and inertia, matching Newton's MPM examples.
        """
        kinematic_flag = int(BodyFlags.KINEMATIC)
        for body_id, flags in enumerate(builder.body_flags):
            if int(flags) & kinematic_flag:
                builder.body_mass[body_id] = 0.0
                builder.body_inv_mass[body_id] = 0.0
                builder.body_inertia[body_id] = wp.mat33()
                builder.body_inv_inertia[body_id] = wp.mat33()

    @classmethod
    def coupling_error(cls, cfg: MPMSolverCfg, in_place: bool) -> str | None:
        """Coupled MPM requires in-place stepping without sleeping or collider projection."""
        if cfg.sleeping:
            return "enables MPMSolverCfg.sleeping, which requires exclusive ownership of particle flags and masses"
        if cfg.project_outside_colliders:
            return (
                "enables MPMSolverCfg.project_outside_colliders, whose per-substep projection cannot yet run inside a"
                " coupled-solver entry"
            )
        if not in_place:
            return "uses MPMSolverCfg and must set in_place=True"
        return None

    def build(self, model: Model, mode: wp.DeterministicMode, env_template: str | None) -> SolverImplicitMPM:
        """Construct implicit MPM from the configuration authored on the active physics scene."""
        config = self.native_config = mpm_solver_config(self.cfg)
        initial = None
        if self.cfg.sleeping:
            if self.cfg.project_outside_colliders:
                raise ValueError("Sleeping requires project_outside_colliders=False to preserve inactive particles.")
            from newton.solvers.experimental.mpm_activity import ParticleSleeping

            self._sleeping = ParticleSleeping(
                model, config, velocity_threshold=self.cfg.sleep_velocity_threshold, sleep_time=self.cfg.sleep_time
            )
            self.particle_wake = wp.zeros(model.particle_count, dtype=wp.bool, device=model.device)
            if 0 < self.cfg.max_active_particle_count < model.particle_count:
                # Newton sizes the initial grid from the flags. Timers start fully settled,
                # so the initial classification is independent of the positive step duration.
                initial = model.state()
                self._sleeping.pre_step(initial, dt=1.0)
        try:
            solver = self.solver_class(model, config, temporary_store=TemporaryStore())
        finally:
            if initial is not None:
                self._sleeping.post_step(initial)
        if initial is not None:
            solver.notify_model_changed(ModelFlags.PARTICLE_PROPERTIES)
        return solver

    def applies_body_forces(self) -> bool:
        return False

    def supports_capture(self) -> bool:
        """Whether the solver can be captured: on CUDA only, and only for grids with static topology.

        On the CPU, the solver reads its rheology residual on the host and rebuilds sparse grids through
        :meth:`warp.Volume.rebuild`, neither of which Warp's CPU graph capture replays.
        """
        return self.native.model.device.is_cuda and mpm_supports_graph_capture(self.native)

    def uses_collision_pipeline(self) -> bool:
        return False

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
        """Step MPM in place with the temporary sleep mask or optional collider projection."""
        if self.cfg.sleeping:
            self._sleeping.pre_step(state_in, dt, wake=self.particle_wake)
            try:
                self.native.notify_model_changed(ModelFlags.PARTICLE_PROPERTIES)
                self.native.step(state_in, state_out, control, contacts, dt)
            finally:
                self._sleeping.post_step(state_in)
                self.native.notify_model_changed(ModelFlags.PARTICLE_PROPERTIES)
            return

        self.native.step(state_in, state_out, control, contacts, dt)
        if self.cfg.project_outside_colliders:
            self.native.project_outside(state_out, state_out, dt)

    def reset(self, state: State, world_mask: wp.array) -> None:
        """Keep particle history and sleep timers across rigid-body and articulation writes."""

    def reset_sleep_timers(self, world_mask: wp.array | None) -> None:
        """Mark selected MPM worlds as settled without resetting shared grid history."""
        if self.cfg.sleeping:
            self._sleeping.reset(world_mask)

    def check_step(self) -> None:
        """Report grid and particle capacity failures after eager or captured steps."""
        self.native.check_sparse_grid_rebuild_status()
        if self.streaming_pool is not None:
            self.streaming_pool.check_status()


def reset_mpm_solver_state(
    backend: NewtonBackend,
    state: State | None = None,
    world_mask: wp.array(dtype=wp.bool) | None = None,
    flags: StateFlags | int | None = None,
) -> None:
    """Reset solver history and mark selected sleeping worlds as settled after rewriting particle state.

    When :paramref:`state` is omitted, both distinct backend state buffers are reset so a later buffer swap cannot
    restore stale history. A mask follows Newton's canonical ``world_count + 1`` contract, where the last entry
    selects global entities in world -1. A selected single local world is promoted to a full reset because a
    one-world MPM grid has no environment offsets.

    Args:
        backend: Backend whose solver to reset, e.g. :attr:`NewtonManager.backend`.
        state: State whose solver-owned history should be reset. If omitted, reset both backend states.
        world_mask: Canonical per-world mask, including the final global-world entry.
        flags: State components whose solver-owned history should reset.

    Raises:
        RuntimeError: If the MPM solver or a usable state is not initialized.
        ValueError: If :paramref:`world_mask` does not use Newton's canonical shape.
    """
    solver = backend.solver
    if not implicit_mpm_solvers(solver):
        raise RuntimeError("An implicit MPM solver is not initialized; cannot reset solver state.")
    model = backend.model

    reset_mask = world_mask
    if world_mask is not None:
        expected_shape = (model.world_count + 1,)
        if world_mask.shape != expected_shape:
            raise ValueError(f"world_mask must have shape {expected_shape}; got {world_mask.shape}.")
        if model.world_count == 1:
            selected = world_mask.numpy()
            if not selected.any():
                return
            if selected[0] and not selected[-1]:
                reset_mask = None

    candidates = (state,) if state is not None else (backend.state_1, backend.state_0)
    states = list({id(candidate): candidate for candidate in candidates if candidate is not None}.values())
    if not states:
        raise RuntimeError("Newton state is not initialized; provide an explicit state to reset.")
    for candidate in states:
        solver.reset(candidate, world_mask=reset_mask, flags=flags)
    if isinstance(backend.solver_ops, MPMSolver):
        backend.solver_ops.reset_sleep_timers(world_mask)
