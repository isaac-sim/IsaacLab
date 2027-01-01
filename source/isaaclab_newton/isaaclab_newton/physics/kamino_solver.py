# Copyright (c) 2022-2027, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Kamino solver implementation."""

from __future__ import annotations

import logging

import warp as wp
from newton import CollisionPipeline, Model, State
from newton._src.solvers.kamino import config as kamino
from newton.solvers import SolverKamino

from isaaclab.utils import to_dict

from .kamino_solver_cfg import KaminoPADMMSolverCfg, KaminoSCCSolverCfg
from .newton_solver import NewtonSolver

logger = logging.getLogger(__name__)


def kamino_solver_config(cfg: KaminoPADMMSolverCfg | KaminoSCCSolverCfg, model: Model) -> SolverKamino.Config:
    """Build native settings for the model. Only loop-closing articulations need FK by default."""
    use_fk_solver = cfg.use_fk_solver
    if use_fk_solver is None:
        # Loop-closing joints follow the tree joints of each articulation.
        use_fk_solver = model.articulation_count > 0 and bool(
            (model.articulation_start.numpy()[1:] > model.articulation_end.numpy()).any()
        )
    if use_fk_solver and model.articulation_count != model.world_count:
        raise RuntimeError(
            "The Kamino FK solver requires exactly one articulation per environment, but the model"
            f" has {model.articulation_count} articulations across {model.world_count} environments."
            " Multiple articulations per environment are not yet supported in Kamino's FK solver."
        )

    if isinstance(cfg, KaminoSCCSolverCfg):
        name, solver = "scc", kamino.SCCSolverConfig(**to_dict(cfg.dynamics_solver_cfg))
    else:
        name, solver = "padmm", kamino.PADMMSolverConfig(**to_dict(cfg.dynamics_solver_cfg))
    return SolverKamino.Config(
        dynamics_solver=name,
        integrator=cfg.integrator,
        use_fk_solver=use_fk_solver,
        sparse_jacobian=cfg.sparse_jacobian,
        sparse_dynamics=cfg.sparse_dynamics,
        rotation_correction=cfg.rotation_correction,
        angular_velocity_damping=cfg.angular_velocity_damping,
        collect_solver_info=cfg.collect_solver_info,
        compute_solution_metrics=cfg.compute_solution_metrics,
        fk=kamino.ForwardKinematicsSolverConfig(**vars(cfg.fk)),
        constraints=kamino.ConstraintStabilizationConfig(**vars(cfg.constraints)),
        materials=kamino.MaterialManagerConfig(**vars(cfg.materials)),
        dynamics=kamino.ConstrainedDynamicsConfig(**to_dict(cfg.dynamics)) if cfg.dynamics is not None else None,
        **{name: solver},
    )


class KaminoSolver(NewtonSolver):
    """Newton's Kamino solver, which resets its internals through forward kinematics."""

    cfg: KaminoPADMMSolverCfg | KaminoSCCSolverCfg

    solver_class = SolverKamino

    @classmethod
    def coupling_error(cls, cfg: KaminoPADMMSolverCfg | KaminoSCCSolverCfg, in_place: bool) -> str | None:
        return (
            "uses a Kamino solver config, whose FK/reset lifecycle cannot yet be preserved inside Newton's"
            " coupled-solver entry API"
        )

    def build(self, model: Model, mode: wp.DeterministicMode, env_template: str | None) -> SolverKamino:
        """Size the contact buffer before constructing Kamino and its optional Moreau pipeline."""
        cfg = self.cfg
        config = kamino_solver_config(cfg, model)
        if cfg.max_contacts_per_world is not None:
            contact_max = int(cfg.max_contacts_per_world) * model.world_count
            if model.rigid_contact_max is not None and model.rigid_contact_max != contact_max:
                raise ValueError(
                    f"Kamino max_contacts_per_world requests {contact_max} contacts, but the model already"
                    f" requests {model.rigid_contact_max}. Set one consistent contact capacity."
                )
            model.rigid_contact_max = contact_max
            logger.info(
                "[KAMINO] Capping rigid_contact_max to %d (%d/world * %d worlds)",
                model.rigid_contact_max,
                cfg.max_contacts_per_world,
                model.world_count,
            )
        # Moreau detects contacts at the mid-point of every step, so Kamino owns and drives the pipeline.
        pipeline = CollisionPipeline(model, **self.collision_args) if cfg.integrator == "moreau" else None
        return self.solver_class(model, config, collision_pipeline=pipeline)

    def init_state(self, state: State) -> None:
        """Initialize the output state's persistent Kamino buffers; FK initializes the input state."""
        self.native.reset(state, config=self.native.ResetConfig.preserve())

    def supports_capture(self) -> bool:
        """On the CPU, P-ADMM captures only with a direct linear solver.

        Kamino's iterative linear solvers (selected explicitly or by sparse dynamics) copy strided views on the CPU,
        which Warp's CPU graph capture rejects.
        """
        config = self.native._config
        if self.native.model.device.is_cuda or config.dynamics_solver != "padmm":
            return True
        return not config.sparse_dynamics and config.dynamics.linear_solver_type in ("LLTB", "LLTBRCM", "LLTS")

    def supports_reset_capture(self) -> bool:
        """True with the FK solver on CUDA, where its Gauss-Newton loop otherwise syncs with the host every iteration.

        Replaying the loop needs conditional graph nodes, which CUDA supports from 12.4.
        """
        device = self.native.model.device
        return self.native._config.use_fk_solver and device.is_cuda and wp.is_conditional_graph_supported()

    def reset(self, state: State, world_mask: wp.array) -> None:
        """Skip the generic reset; :meth:`eval_fk` performs the masked Kamino reset."""

    def eval_fk(self, state: State, world_mask: wp.array | None, fk_mask: wp.array | None) -> None:
        """Update body state from joint coordinates and reset Kamino's internals for masked worlds.

        With the FK solver enabled, Kamino's loop-closure forward kinematics writes a consistent
        joint and body state. Otherwise Newton's articulated ``eval_fk`` runs over ``fk_mask``, and the caller is
        responsible for constraint-consistent joint values. The solver's own configuration holds the resolved choice.
        """
        solver = self.native
        if solver._config.use_fk_solver:
            solver.reset(state, world_mask=world_mask, config=solver.ResetConfig.from_joints())
            return
        super().eval_fk(state, world_mask, fk_mask)
        solver.reset(state, world_mask=world_mask, config=solver.ResetConfig.preserve())
