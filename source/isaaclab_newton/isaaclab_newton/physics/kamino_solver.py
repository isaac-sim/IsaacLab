# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Kamino solver implementation."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import warp as wp
from newton import CollisionPipeline, Model, State
from newton.solvers import SolverKamino

from .newton_solver import NewtonSolver

if TYPE_CHECKING:
    from .kamino_solver_cfg import _KaminoSolverCfgBase

logger = logging.getLogger(__name__)


class KaminoSolver(NewtonSolver):
    """Newton's Kamino solver, which resets its internals through forward kinematics."""

    cfg: _KaminoSolverCfgBase

    solver_class = SolverKamino

    @classmethod
    def coupling_error(cls, cfg: _KaminoSolverCfgBase, in_place: bool) -> str | None:
        return (
            "uses a Kamino solver config, whose FK/reset lifecycle cannot yet be preserved inside Newton's"
            " coupled-solver entry API"
        )

    def build(self, model: Model, mode: wp.DeterministicMode, env_template: str | None) -> SolverKamino:
        """Construct Kamino; the FK solver requires one articulation per environment.

        Unless :attr:`~_KaminoSolverCfgBase.use_fk_solver` chose explicitly, the FK solver is enabled for
        loop-closing articulations. An integer or list :attr:`~_KaminoSolverCfgBase.max_contacts_per_world`
        also sizes the collision pipeline: ``model.rigid_contact_max`` is set to the sum of the world capacities.
        """
        cfg = self.cfg
        if cfg.use_fk_solver is None:
            start, end = model.articulation_start, model.articulation_end
            loop_closing = start is not None and end is not None and bool(end.shape[0])
            # Loop-closing joints are stored after an articulation's tree joints.
            loop_closing = loop_closing and bool((start.numpy()[1:] > end.numpy()).any())
            cfg = cfg.replace(use_fk_solver=loop_closing)
        # Size the pipeline for explicit capacities; Kamino reads its per-world capacities from the config.
        capacity = cfg.max_contacts_per_world
        if capacity is not None and not isinstance(capacity, str):
            contact_max = capacity * model.world_count if isinstance(capacity, int) else sum(capacity)
            if model.rigid_contact_max is not None and model.rigid_contact_max != contact_max:
                raise ValueError(
                    f"Kamino max_contacts_per_world requests {contact_max} contacts, but the model already"
                    f" requests {model.rigid_contact_max}. Set one consistent contact capacity."
                )
            model.rigid_contact_max = contact_max
            logger.info(
                "[KAMINO] Sizing rigid_contact_max to %d for max_contacts_per_world=%s over %d worlds",
                model.rigid_contact_max,
                capacity,
                model.world_count,
            )
        if cfg.use_fk_solver and model.articulation_count != model.world_count:
            raise RuntimeError(
                "The Kamino FK solver requires exactly one articulation per environment, but the model"
                f" has {model.articulation_count} articulations across {model.world_count} environments."
                " Multiple articulations per environment are not yet supported in Kamino's FK solver."
            )
        # Moreau detects contacts at the mid-point of every step, so Kamino owns and drives the pipeline.
        pipeline = CollisionPipeline(model, **self.collision_args) if cfg.integrator == "moreau" else None
        return self.solver_class(model, cfg.to_solver_config(), collision_pipeline=pipeline)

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

    def reset(self, state: State, world_mask: wp.array) -> None:
        """Skip the generic reset; :meth:`eval_fk` performs the masked Kamino reset."""

    def eval_fk(self, state: State, world_mask: wp.array | None, fk_mask: wp.array | None) -> None:
        """Update body state from joint coordinates and reset Kamino's internals for masked worlds.

        With :attr:`~_KaminoSolverCfgBase.use_fk_solver`, Kamino's loop-closure forward kinematics writes a consistent
        joint and body state. Otherwise Newton's articulated ``eval_fk`` runs over ``fk_mask``, and the caller is
        responsible for constraint-consistent joint values. The solver's own configuration holds the resolved choice.
        """
        solver = self.native
        if solver._config.use_fk_solver:
            solver.reset(state, world_mask=world_mask, config=solver.ResetConfig.from_joints())
            return
        super().eval_fk(state, world_mask, fk_mask)
        solver.reset(state, world_mask=world_mask, config=solver.ResetConfig.preserve())
