# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Configuration for Newton Kamino physics manager."""

from __future__ import annotations

from dataclasses import field
from typing import TYPE_CHECKING, Any, Literal

from typing_extensions import deprecated

from isaaclab.utils import configclass

from .newton_manager_cfg import NewtonSolverCfg

if TYPE_CHECKING:
    from newton.solvers import SolverKamino


@configclass
class KaminoPADMMCfg:
    """P-ADMM forward-dynamics solver parameters for Kamino."""

    max_iterations: int = 100
    """Maximum number of P-ADMM solver iterations."""

    primal_tolerance: float = 1e-4
    """Primal residual convergence tolerance."""

    dual_tolerance: float = 1e-4
    """Dual residual convergence tolerance."""

    restart_tolerance: float = 0.999
    """Combined primal-dual residual tolerance for acceleration restarts."""

    rho_0: float = 0.05
    """Initial penalty parameter."""

    rho_min: float = 1e-5
    """Lower bound on the penalty parameter."""

    a_0: float = 1.0
    """Initial acceleration parameter."""

    alpha: float = 10.0
    """Primal-dual residual threshold for penalty updates."""

    tau: float = 1.5
    """Penalty increase/decrease factor."""

    eta: float = 1e-5
    """Proximal regularization parameter. Must be greater than zero."""

    penalty_update_freq: int = 1
    """Frequency of penalty updates. Zero disables updates."""

    penalty_update_method: Literal["fixed", "balanced"] = "fixed"
    """Penalty update method."""

    linear_solver_tolerance: float = 0.0
    """Absolute tolerance for the iterative linear solver. Zero leaves it unchanged."""

    linear_solver_tolerance_ratio: float = 0.0
    """Ratio adapting the linear solver tolerance from the ADMM primal residual."""

    use_acceleration: bool = True
    """Whether to use Nesterov-type acceleration (APADMM)."""

    use_graph_conditionals: bool = True
    """Whether to use CUDA graph conditional nodes in the iterative solver."""

    warmstart_mode: Literal["none", "internal", "containers"] = "containers"
    """Warmstart mode."""

    contact_warmstart_method: Literal[
        "key_and_position",
        "geom_pair_net_force",
        "geom_pair_net_wrench",
        "key_and_position_with_net_force_backup",
        "key_and_position_with_net_wrench_backup",
    ] = "geom_pair_net_force"
    """Contact warm-start method."""


@configclass
class KaminoSCCCfg:
    """Split Constraint Coupling (SCC) forward-dynamics solver parameters for Kamino."""

    tolerance: float = 1e-5
    """Convergence tolerance on the projected update size."""

    regularization: float = 1e-6
    """Diagonal regularization added to each projected update denominator."""

    omega: float = 1.0
    """Relaxation factor applied to projected Gauss-Seidel updates."""

    max_alternating_iterations: int = 20
    """Maximum outer SCC iterations."""

    inequality_sweeps_per_iteration: int = 1
    """Projected Gauss-Seidel sweeps per SCC iteration."""

    bilateral_solve_interval: int = 1
    """SCC iterations between repeated direct bilateral solves. Ignored with Schur elimination."""

    bilateral_solver_type: Literal["LLTB", "LLTBRCM"] = "LLTBRCM"
    """Direct linear solver for the bilateral constraint block."""

    bilateral_solver_kwargs: dict[str, Any] = field(default_factory=dict)
    """Additional keyword arguments for the bilateral linear solver."""

    warmstart_mode: Literal["none", "internal", "containers"] = "containers"
    """Warmstart mode."""

    contact_warmstart_method: Literal[
        "key_and_position",
        "geom_pair_net_force",
        "key_and_position_with_net_force_backup",
    ] = "key_and_position_with_net_force_backup"
    """Contact warm-start method when ``warmstart_mode`` is ``containers``."""

    use_schur_complement: bool | None = None
    """Whether to eliminate the bilateral rows from the unilateral solve through a Schur complement.

    ``None`` enables it only for models with bounded implicit-PD drives.
    """


KaminoDVICfg = KaminoSCCCfg
"""Compatibility alias for :class:`KaminoSCCCfg`."""


@configclass
class KaminoDynamicsCfg:
    """Constrained forward-dynamics problem parameters for Kamino."""

    preconditioning: bool = True
    """Whether to precondition the dual problem. Must be ``False`` when using SCC."""

    linear_solver_type: Literal["LLTB", "LLTBRCM", "CR", "CRF"] = "LLTB"
    """Linear solver for the dynamics problem."""

    linear_solver_kwargs: dict[str, Any] = field(default_factory=dict)
    """Additional keyword arguments for the linear solver."""


@configclass
class KaminoConstraintsCfg:
    """Global constraint stabilization parameters for Kamino."""

    alpha: float = 0.1
    """Baumgarte stabilization for bilateral joint constraints. Valid range is [0, 1]."""

    beta: float = 0.01
    """Baumgarte stabilization for unilateral joint-limit constraints. Valid range is [0, 1]."""

    gamma: float = 0.01
    """Baumgarte stabilization for unilateral contact constraints. Valid range is [0, 1]."""

    delta: float = 1.0e-6
    """Contact penetration margin [m]."""


@configclass
class KaminoFKCfg:
    """Forward-kinematics reset solver parameters for Kamino."""

    use_regularization: bool = True
    """Whether to regularize the FK reset solve (Tikhonov term on body poses)."""

    regularization_weight: float = 1e-5
    """Weight of the FK reset regularizer when :attr:`use_regularization` is ``True``."""

    tolerance: float = 1e-5
    """Convergence tolerance of the FK reset solve."""


@configclass
class KaminoMaterialsCfg:
    """Material mixing parameters for Kamino contacts."""

    friction_mix_mode: Literal["average", "multiply", "max", "min"] = "average"
    """How friction coefficients are mixed for a contact pair."""

    restitution_mix_mode: Literal["average", "multiply", "max", "min"] = "min"
    """How restitution coefficients are mixed for a contact pair."""


@configclass
class _KaminoSolverCfgBase(NewtonSolverCfg):
    """Common configuration for Kamino solver-related parameters.

    Kamino simulates constrained rigid multi-body systems in maximal coordinates with
    hard frictional contacts.

    .. note::

        This solver is currently in **Beta**. Its API and behavior may change in future releases.

    For more information, see the `Newton Kamino documentation`_.

    .. _Newton Kamino documentation: https://newton-physics.github.io/newton/latest/
    """

    class_type: type | str = "{DIR}.kamino_solver:KaminoSolver"

    solver_type: str = "kamino"
    """Solver type. Can be "kamino"."""

    integrator: Literal["euler", "moreau"] = "euler"
    """Integrator type.

    ``"moreau"`` detects contacts at the mid-point of every step, so the solver owns and drives the collision
    pipeline built from :attr:`~isaaclab_newton.physics.NewtonCfg.collision_cfg`, and
    :attr:`~isaaclab_newton.physics.NewtonCfg.collision_decimation` does not apply.
    """

    use_fk_solver: bool | None = None
    """Whether to enable the forward kinematics solver for state resets.

    When ``None``, Kamino will automatically determine whether to use the FK solver based on the model's
    articulation structure. If the model has loop-closing joints, the FK solver will be used.

    When ``True``, :meth:`eval_fk` reconciles body state via
    :meth:`SolverKamino.reset` with :class:`SolverKamino.ResetConfig.from_joints`. Kamino's FK
    solver computes consistent body poses/velocities from the joint coordinates (including the
    base joint for floating bases), resolves passive / loop-closure joints, and writes back a
    consistent full joint state. Environment resets only need to write actuated DOFs in
    ``joint_q``; passive values are filled in by FK. This is required for closed-loop systems.

    When ``False``, Newton's articulated ``eval_fk`` is used instead over the full
    ``joint_q`` / ``joint_qd``. It is then up to the user to specify constraint-consistent
    values. This is the faster option for purely articulated (tree-structured) systems.
    """

    sparse_jacobian: bool | None = None
    """Whether to use sparse Jacobian computation. ``None`` lets Newton pick per backend."""

    sparse_dynamics: bool = False
    """Whether to use sparse dynamics computation."""

    rotation_correction: Literal["twopi", "continuous", "none"] = "twopi"
    """Rotation correction mode."""

    angular_velocity_damping: float = 0.0
    """Angular velocity damping factor. Valid range is [0.0, 1.0]."""

    collect_solver_info: bool = False
    """Whether to collect solver convergence and performance info at each step.

    .. warning::

        Enabling this significantly increases solver runtime and should only be used for debugging.
    """

    compute_solution_metrics: bool = False
    """Whether to compute solution metrics at each step.

    .. warning::

        Enabling this significantly increases solver runtime and should only be used for debugging.
    """

    dynamics: KaminoDynamicsCfg | None = None
    """Constrained dynamics problem parameters.

    When ``None``, Newton selects defaults appropriate to the selected dynamics solver and
    sparsity settings.
    """

    constraints: KaminoConstraintsCfg = field(default_factory=KaminoConstraintsCfg)
    """Constraint stabilization parameters."""

    fk: KaminoFKCfg = field(default_factory=KaminoFKCfg)
    """Forward-kinematics reset solver parameters."""

    materials: KaminoMaterialsCfg = field(default_factory=KaminoMaterialsCfg)
    """Material mixing parameters."""

    max_contacts_per_world: int | None = None
    """Cap the per-world contact pre-allocation handed to Kamino.

    When ``None``, Kamino falls back to ``geoms.world_minimum_contacts`` derived from the
    collision pipeline, which over-allocates dramatically for contact-rich assets. Set this
    to bound GPU memory for multi-env training of contact-heavy tasks (e.g. legged
    locomotion or manipulation). The total ``model.rigid_contact_max`` is computed as
    ``max_contacts_per_world * model.world_count`` before solver construction.

    This field is applied by :meth:`build` and is not forwarded to Newton.
    """

    def to_solver_config(self) -> SolverKamino.Config:
        """Build the selected solver's settings. Newton supplies inactive defaults and validates the result."""
        from newton._src.solvers.kamino import config as kamino
        from newton.solvers import SolverKamino

        from .newton_solver import solver_kwargs

        if isinstance(self, KaminoSCCSolverCfg):
            solver, solver_type = "scc", kamino.SCCSolverConfig
        else:
            solver, solver_type = "padmm", kamino.PADMMSolverConfig

        # Only the selected solver has Isaac Lab overrides. Newton constructs the other defaults.
        settings = vars(self).copy()
        settings[solver] = settings.pop("dynamics_solver_cfg")
        values = solver_kwargs(SolverKamino.Config, settings)
        if self.use_fk_solver is None:
            # Standalone conversion has no model to inspect for loop-closing joints.
            values["use_fk_solver"] = True
        values["fk"] = kamino.ForwardKinematicsSolverConfig(**values["fk"])
        values["constraints"] = kamino.ConstraintStabilizationConfig(**values["constraints"])
        values["materials"] = kamino.MaterialManagerConfig(**values["materials"])
        if self.dynamics is not None:
            values["dynamics"] = kamino.ConstrainedDynamicsConfig(**values["dynamics"])

        values[solver] = solver_type(**values[solver])
        return SolverKamino.Config(dynamics_solver=solver, **values)


@configclass
class KaminoPADMMSolverCfg(_KaminoSolverCfgBase):
    """Configuration for Kamino with the P-ADMM forward-dynamics solver."""

    dynamics_solver_cfg: KaminoPADMMCfg = field(default_factory=KaminoPADMMCfg)
    """P-ADMM forward-dynamics solver parameters."""


@configclass
class KaminoSCCSolverCfg(_KaminoSolverCfgBase):
    """Configuration for Kamino with the Split Constraint Coupling (SCC) forward-dynamics solver."""

    dynamics_solver_cfg: KaminoSCCCfg = field(default_factory=KaminoSCCCfg)
    """SCC forward-dynamics solver parameters."""


class KaminoDVISolverCfg(KaminoSCCSolverCfg):
    """Deprecated name for :class:`KaminoSCCSolverCfg`."""

    __init__ = deprecated(
        "KaminoDVISolverCfg is deprecated and will be removed in a future release. Use KaminoSCCSolverCfg instead."
    )(KaminoSCCSolverCfg.__init__)
