# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for the Newton solver configurations and the Isaac Lab solvers they select."""

from __future__ import annotations

import functools
import logging
from types import SimpleNamespace

import isaaclab_newton.physics.mjwarp_solver as mjwarp_solver_module
import isaaclab_newton.physics.monitors as monitors_module
import newton
import numpy as np
import pytest
import warp as wp
from isaaclab_newton.cloner import newton_physics_replicate
from isaaclab_newton.physics import (
    FeatherstoneSolverCfg,
    KaminoDVICfg,
    KaminoDVISolverCfg,
    KaminoDynamicsCfg,
    KaminoPADMMCfg,
    KaminoPADMMSolverCfg,
    KaminoSCCCfg,
    KaminoSCCSolverCfg,
    MJWarpOverflowMonitorCfg,
    MJWarpSolver,
    MJWarpSolverCfg,
    MPMSolver,
    MPMSolverCfg,
    NewtonBackend,
    NewtonBackendCfg,
    NewtonCfg,
    NewtonManager,
    SteelSolverCfg,
    VBDSolver,
    VBDSolverCfg,
    XPBDSolverCfg,
)
from isaaclab_newton.physics.monitors import MJWarpOverflowMonitor
from isaaclab_newton.physics.mpm_solver import _make_solver_config, implicit_mpm_solvers, mpm_supports_graph_capture
from isaaclab_newton.physics.newton_builder import register_builder_attributes
from isaaclab_newton.physics.newton_solver import solver_kwargs
from isaaclab_newton.test.fixtures.mock_newton import solver_driver
from newton import ModelBuilder
from newton.solvers import SolverImplicitMPM, SolverMuJoCo, SolverXPBD

from isaaclab.sim import SimulationContext
from isaaclab.test.utils import DeviceScope, test_devices


def test_solver_kwargs_include_configured_options_and_newton_deterministic_mode():
    """Solver construction receives the selected options and outer Newton determinism mode."""
    kwargs = solver_kwargs(SolverXPBD, XPBDSolverCfg(), wp.DeterministicMode.GPU_TO_GPU)

    assert kwargs["deterministic"] == wp.DeterministicMode.GPU_TO_GPU
    steel_kwargs = solver_kwargs(newton.solvers.SolverSteel, SteelSolverCfg(), wp.DeterministicMode.GPU_TO_GPU)
    assert steel_kwargs["friction_anchor_beta"] == 0.0
    assert steel_kwargs["use_parallel_streams"] is False
    assert steel_kwargs["contact_gap_gate"] is None
    gated_kwargs = solver_kwargs(
        newton.solvers.SolverSteel, SteelSolverCfg(contact_gap_gate=0.0), wp.DeterministicMode.GPU_TO_GPU
    )
    assert gated_kwargs["contact_gap_gate"] == 0.0
    parallel_kwargs = solver_kwargs(
        newton.solvers.SolverSteel,
        SteelSolverCfg(use_parallel_streams=True, parallel_tree=True),
        wp.DeterministicMode.GPU_TO_GPU,
    )
    assert parallel_kwargs["use_parallel_streams"] is True
    assert parallel_kwargs["parallel_tree"] is True
    assert steel_kwargs["parallel_tree"] is False
    mjwarp_kwargs = solver_kwargs(SolverMuJoCo, MJWarpSolverCfg(), wp.DeterministicMode.GPU_TO_GPU)
    assert mjwarp_kwargs["kinematic_root_mode"] == "mocap"


@pytest.mark.parametrize(
    ("solver_cfg", "active", "inactive"),
    [
        (MJWarpSolverCfg(), "mujoco:condim", ("kamino:max_solver_iterations", "mpm:young_modulus")),
        (KaminoPADMMSolverCfg(), "kamino:max_solver_iterations", ("mujoco:condim", "mpm:young_modulus")),
        (MPMSolverCfg(), "mpm:young_modulus", ("mujoco:condim", "kamino:max_solver_iterations")),
        (SteelSolverCfg(), "steel:min_torsional_patch_radius", ("mujoco:condim", "kamino:max_solver_iterations")),
    ],
)
def test_solver_registers_only_its_builder_attributes(solver_cfg, active, inactive):
    """A solver declares its own builder schema once and no inactive solver schema."""
    builder = ModelBuilder()

    register_builder_attributes(builder, solver_cfg)
    register_builder_attributes(builder, solver_cfg)

    assert builder.has_custom_attribute(active)
    assert all(not builder.has_custom_attribute(name) for name in inactive)
    if isinstance(solver_cfg, MJWarpSolverCfg):
        assert {"mujoco:actuator", "mujoco:tendon"} <= set(builder.custom_frequencies)


# ----- USD import --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("solver_cfg", "expected_damping"),
    [pytest.param(MJWarpSolverCfg(), 0.23, id="mjwarp"), pytest.param(FeatherstoneSolverCfg(), 0.0, id="featherstone")],
)
def test_replicated_joint_properties_follow_schema_precedence(monkeypatch, solver_cfg, expected_damping):
    """Newton attributes win over PhysX, PhysX over MuJoCo, and only MJWarp imports the MuJoCo fallback."""
    from pxr import Sdf, Usd, UsdGeom, UsdPhysics

    root_path = "/Sources/robot"
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdPhysics.Scene.Define(stage, "/physicsScene")
    root = UsdGeom.Cube.Define(stage, root_path).GetPrim()
    UsdPhysics.RigidBodyAPI.Apply(root)
    UsdPhysics.ArticulationRootAPI.Apply(root)
    joints = []
    for child in ("child_a", "child_b"):
        UsdPhysics.RigidBodyAPI.Apply(UsdGeom.Cube.Define(stage, f"{root_path}/{child}").GetPrim())
        joint = UsdPhysics.RevoluteJoint.Define(stage, f"{root_path}/{child}/joint")
        joint.CreateAxisAttr().Set("Z")
        joint.CreateBody0Rel().SetTargets([root_path])
        joint.CreateBody1Rel().SetTargets([f"{root_path}/{child}"])
        for name, value in (("mjc:frictionloss", 0.11), ("mjc:damping", 0.23), ("mjc:armature", 0.12)):
            joint.GetPrim().CreateAttribute(name, Sdf.ValueTypeNames.Double, True).Set(value)
        joint.GetPrim().CreateAttribute("physxJoint:armature", Sdf.ValueTypeNames.Float, True).Set(0.21)
        joints.append(joint.GetPrim())
    # Joint a sets every schema; joint b leaves Newton unset so PhysX competes with MuJoCo.
    joints[0].CreateAttribute("newton:friction", Sdf.ValueTypeNames.Double, True).Set(0.31)
    joints[0].CreateAttribute("newton:armature", Sdf.ValueTypeNames.Double, True).Set(0.41)

    physics_cfg = NewtonCfg(solver_cfg=solver_cfg, load_visual_shapes=False)
    sim = object.__new__(SimulationContext)
    sim.cfg = SimpleNamespace(physics=physics_cfg, physics_prim_path="/physicsScene", device="cpu")
    sim.stage = stage
    sim.backend_manager, sim._backend_registry = NewtonManager(physics_cfg), []
    sim.backend_manager._sim, sim.backend_manager._device = sim, "cpu"
    monkeypatch.setattr(SimulationContext, "instance", lambda: sim)

    builder, _ = newton_physics_replicate(
        sim=sim,
        sources=(root_path,),
        destinations=("/World/envs/env_{}/robot",),
        env_ids=np.array([0], dtype=np.int64),
        mapping=np.ones((1, 1), dtype=np.bool_),
    )
    model = builder.finalize(device="cpu")

    joint_qd_start = model.joint_qd_start.numpy()
    joint_a, joint_b = (
        joint_qd_start[model.joint_label.index(f"/World/envs/env_0/robot/{child}/joint")]
        for child in ("child_a", "child_b")
    )
    assert model.joint_friction.numpy()[joint_a] == pytest.approx(0.31)
    assert model.joint_damping.numpy()[joint_a] == pytest.approx(expected_damping)
    assert model.joint_armature.numpy()[joint_a] == pytest.approx(0.41)
    assert model.joint_armature.numpy()[joint_b] == pytest.approx(0.21)


# ----- MuJoCo Warp -------------------------------------------------------------------------


@pytest.mark.parametrize("device", test_devices())
def test_mjwarp_reset_preserves_authored_state_and_clears_only_selected_history(device):
    """Masked resets preserve joint writes for the next step, including during CUDA graph replay."""
    cfg = MJWarpSolverCfg(use_mujoco_cpu=device == "cpu")
    world_count = 1 if cfg.use_mujoco_cpu else 2
    builder = ModelBuilder(gravity=(0.0, 0.0, 0.0))
    for _ in range(world_count):
        builder.begin_world()
        body = builder.add_link(mass=1.0, inertia=wp.mat33(np.eye(3)))
        joint = builder.add_joint_revolute(parent=-1, child=body, axis=(0, 0, 1))
        builder.add_articulation([joint])
        builder.end_world()
    model = builder.finalize(device=device)
    driver = MJWarpSolver(cfg, model, wp.DeterministicMode.NOT_GUARANTEED)
    solver = driver.native
    state = model.state()
    control = model.control()
    world_mask = wp.zeros(world_count + 1, dtype=wp.bool, device=device)
    data = solver.mj_data if cfg.use_mujoco_cpu else solver.mjw_data
    # Zero-copy views give native NumPy and Warp buffers the same fill/read interface.
    warmstart = wp.array(data.qacc_warmstart, copy=False, device=device)
    state.joint_q.fill_(1.25)
    state.joint_qd.fill_(-0.75)
    reset = functools.partial(driver.reset, state, world_mask)
    reset()  # Warm the reset kernels with an empty mask before capture.
    if not cfg.use_mujoco_cpu:
        with wp.ScopedCapture(device=device) as capture:
            reset()
        reset = functools.partial(wp.capture_launch, capture.graph)

    expected_q = np.full(world_count, 1.25)
    expected_qd = np.full(world_count, -0.75)
    for world in reversed(range(world_count)):
        expected_q[world] = 0.25 if world else -0.25
        expected_qd[world] = 0.5 if world else -0.5
        state.joint_q[world : world + 1].fill_(expected_q[world])
        state.joint_qd[world : world + 1].fill_(expected_qd[world])
        warmstart.fill_(3.0)
        world_mask.zero_()
        world_mask[world : world + 1].fill_(True)
        reset()
        expected_history = np.full(world_count, 3.0)
        expected_history[world] = 0.0
        np.testing.assert_allclose(warmstart.numpy().ravel(), expected_history)
        np.testing.assert_allclose(state.joint_q.numpy(), expected_q, rtol=1e-5)
        np.testing.assert_allclose(state.joint_qd.numpy(), expected_qd, rtol=1e-5)
        solver.step(state, state, control, None, 0.01)
        expected_q += 0.01 * expected_qd
        np.testing.assert_allclose(state.joint_q.numpy(), expected_q, rtol=1e-5)
        np.testing.assert_allclose(state.joint_qd.numpy(), expected_qd, rtol=1e-5)


@pytest.mark.parametrize("option", ["ls_parallel", "update_data_interval"])
def test_mjwarp_removed_options_are_rejected(option):
    """Removed solver options fail at configuration rather than being silently ignored."""
    with pytest.raises(TypeError, match=option):
        MJWarpSolverCfg(**{option: 1})


@pytest.fixture
def recorded_mujoco_kwargs(monkeypatch) -> list[dict]:
    """Replace Newton's MuJoCo solver with one recording its constructor arguments."""
    constructed = []
    record = functools.wraps(SolverMuJoCo.__init__)(lambda self, model, **kwargs: constructed.append(kwargs))
    monkeypatch.setattr(MJWarpSolver, "solver_class", type("RecordingSolver", (), {"__init__": record}))
    return constructed


def test_mjwarp_determinism_disables_mujoco_sensor_stage(recorded_mujoco_kwargs):
    """A guarantee disables MuJoCo sensors without changing the caller's solver configuration."""
    solver_cfg = MJWarpSolverCfg()
    model = object()

    MJWarpSolver(solver_cfg, model, wp.DeterministicMode.NOT_GUARANTEED)
    MJWarpSolver(solver_cfg, model, wp.DeterministicMode.RUN_TO_RUN)
    assert [kwargs["disable_sensors"] for kwargs in recorded_mujoco_kwargs] == [False, True]
    assert solver_cfg.disable_sensors is False


def test_mujoco_cpu_reports_an_explicit_mode_instead_of_applying_it(caplog):
    """MuJoCo on the CPU is reproducible on its own, so a requested mode is reported and not applied."""
    with caplog.at_level(logging.INFO, logger=mjwarp_solver_module.__name__):
        mode = MJWarpSolver.applied_deterministic_mode(
            MJWarpSolverCfg(use_mujoco_cpu=True), wp.DeterministicMode.RUN_TO_RUN
        )

    assert mode == wp.DeterministicMode.NOT_GUARANTEED
    assert any("already reproducible" in record.getMessage() for record in caplog.records)


def test_monitor_configs_validate_policies_and_translate_debug_mode():
    """Invalid policies and unsupported solvers fail validation; deprecated debug mode becomes default monitors."""
    for invalid in (
        MJWarpOverflowMonitorCfg(interval=0),
        MJWarpOverflowMonitorCfg(action="ignore"),
        NewtonCfg(solver_cfg=XPBDSolverCfg(), monitors=[MJWarpOverflowMonitorCfg()]),
        NewtonCfg(solver_cfg=MJWarpSolverCfg(use_mujoco_cpu=True), monitors=[MJWarpOverflowMonitorCfg()]),
    ):
        with pytest.raises(ValueError):
            invalid.validate()
    for solver_cfg, expected in ((MJWarpSolverCfg(), 1), (XPBDSolverCfg(), 0)):
        cfg = NewtonCfg(solver_cfg=solver_cfg, debug_mode=True)
        with pytest.warns(FutureWarning, match="debug_mode is deprecated"):
            cfg.validate()
        assert len(cfg.monitors) == expected
    explicit = [MJWarpOverflowMonitorCfg(action="raise")]
    cfg = NewtonCfg(debug_mode=True, monitors=explicit)
    with pytest.warns(FutureWarning):
        cfg.validate()
    assert cfg.monitors == explicit


def test_mjwarp_overflow_monitor_reports_only_new_capacity_overflows(caplog) -> None:
    """Name exhausted buffers once, count only newly affected worlds, and exclude iteration limits."""
    _, mujoco_warp = SolverMuJoCo.import_mujoco()
    limits = int(mujoco_warp.OverflowType.ITERATIONS | mujoco_warp.OverflowType.LS_ITERATIONS)
    nconmax = int(SolverMuJoCo.OverflowBits.SOLVER_NCONMAX)
    pipeline = int(SolverMuJoCo.OverflowBits.CONTACT_PIPELINE)
    constraints = int(mujoco_warp.OverflowType.NEFC | mujoco_warp.OverflowType.NJMAX_NNZ)
    masks = wp.zeros(3, dtype=wp.int32, device="cpu")
    monitor = MJWarpOverflowMonitor(
        MJWarpOverflowMonitorCfg(interval=1), SolverMuJoCo, SimpleNamespace(overflow=masks), 0
    )
    with caplog.at_level(logging.WARNING, logger=monitors_module.__name__):
        for step, values in enumerate(
            ([limits, 0, 0], [nconmax | limits, constraints, 0], [nconmax | limits, constraints, 0]), start=1
        ):
            masks.assign(np.array(values, dtype=np.int32))
            monitor.sample(None, None, None, 0.01)
            monitor.report(step)
        assert len(caplog.records) == 1
        first = caplog.records[0].getMessage()
        assert "nconmax" in first and "constraint rows (njmax)" in first and "njmax_nnz" in first
        assert "2 local worlds; global world: False" in first
        assert "iterations" not in first
        masks.assign(np.array([nconmax, pipeline, pipeline], dtype=np.int32))
        monitor.sample(None, None, None, 0.01)
        monitor.report(4)
    assert len(caplog.records) == 2
    second = caplog.records[1].getMessage()
    assert "rigid_contact_max" in second and "nconmax" not in second
    assert "1 local worlds; global world: True" in second


def test_raising_monitor_reports_on_its_interval_and_when_flushed() -> None:
    """A due report consumes the batch once, and a flush reports samples pending before the deadline."""
    nconmax = int(SolverMuJoCo.OverflowBits.SOLVER_NCONMAX)
    masks = wp.array([nconmax, 0], dtype=wp.int32, device="cpu")
    cfg = MJWarpOverflowMonitorCfg(action="raise", interval=2)
    monitor = MJWarpOverflowMonitor(cfg, SolverMuJoCo, SimpleNamespace(overflow=masks), 17)
    monitor.sample(None, None, None, 0.01)
    masks.zero_()
    monitor.sample(None, None, None, 0.01)
    monitor.report(18)
    with pytest.raises(RuntimeError, match="nconmax"):
        monitor.report(19)
    monitor.report(21)
    masks.fill_(nconmax)
    monitor.sample(None, None, None, 0.01)
    monitor.report(22)
    with pytest.raises(RuntimeError, match="nconmax"):
        monitor.flush()


# ----- Kamino ------------------------------------------------------------------------------

_KAMINO_PADMM_FIELD_VALUES = [
    ("max_iterations", 13),
    ("primal_tolerance", 1.0e-5),
    ("dual_tolerance", 1.0e-5),
    ("restart_tolerance", 0.5),
    ("rho_0", 0.5),
    ("rho_min", 1.0e-4),
    ("a_0", 0.5),
    ("alpha", 11.0),
    ("tau", 1.6),
    ("eta", 1.0e-4),
    ("penalty_update_freq", 2),
    ("penalty_update_method", "balanced"),
    ("linear_solver_tolerance", 1.0e-3),
    ("linear_solver_tolerance_ratio", 0.1),
    ("use_acceleration", False),
    ("use_graph_conditionals", False),
    ("warmstart_mode", "none"),
    ("contact_warmstart_method", "geom_pair_net_force"),
]

_KAMINO_SCC_FIELD_VALUES = [
    ("tolerance", 1.0e-4),
    ("regularization", 1.0e-5),
    ("omega", 1.5),
    ("max_alternating_iterations", 15),
    ("inequality_sweeps_per_iteration", 2),
    ("bilateral_solve_interval", 2),
    ("bilateral_solver_type", "LLTB"),
    ("bilateral_solver_kwargs", {"block_size": 32}),
    ("warmstart_mode", "internal"),
    ("contact_warmstart_method", "geom_pair_net_force"),
]

_KAMINO_DYNAMICS_FIELD_VALUES = [
    ("preconditioning", False),
    ("linear_solver_type", "LLTBRCM"),
    ("linear_solver_kwargs", {"maxiter": 9}),
]


def _assert_forwarded(config, field_values: list[tuple[str, object]]) -> None:
    for field_name, value in field_values:
        assert hasattr(config, field_name), f"{field_name!r} disappeared from {type(config).__name__}."
        assert getattr(config, field_name) == value


def test_kamino_padmm_cfg_forwards_its_fields_and_not_isaac_lab_metadata():
    """Every tunable P-ADMM and dynamics field reaches Newton's config; Isaac Lab-only fields do not."""
    with pytest.raises(TypeError, match="compl_tolerance"):
        KaminoPADMMCfg(compl_tolerance=1.0e-5)

    solver_cfg = KaminoPADMMSolverCfg(
        sparse_jacobian=True,
        sparse_dynamics=True,
        dynamics=KaminoDynamicsCfg(**dict(_KAMINO_DYNAMICS_FIELD_VALUES[1:])),
        dynamics_solver_cfg=KaminoPADMMCfg(**dict(_KAMINO_PADMM_FIELD_VALUES)),
        solver_type="isaaclab_metadata_should_not_forward",
        max_contacts_per_world=32,
    )

    newton_cfg = solver_cfg.to_solver_config()

    assert newton_cfg.dynamics_solver == "padmm"
    _assert_forwarded(newton_cfg.padmm, _KAMINO_PADMM_FIELD_VALUES)
    _assert_forwarded(newton_cfg.dynamics, _KAMINO_DYNAMICS_FIELD_VALUES[1:])
    assert not any(hasattr(newton_cfg, name) for name in ("class_type", "solver_type", "max_contacts_per_world"))


def test_kamino_scc_cfg_forwards_its_fields():
    """Every tunable SCC field, and disabled preconditioning, reaches Newton's config."""
    solver_cfg = KaminoSCCSolverCfg(
        dynamics=KaminoDynamicsCfg(preconditioning=False),
        dynamics_solver_cfg=KaminoSCCCfg(**dict(_KAMINO_SCC_FIELD_VALUES)),
    )

    newton_cfg = solver_cfg.to_solver_config()

    assert newton_cfg.dynamics_solver == "scc"
    _assert_forwarded(newton_cfg.scc, _KAMINO_SCC_FIELD_VALUES)
    _assert_forwarded(newton_cfg.dynamics, _KAMINO_DYNAMICS_FIELD_VALUES[:1])


def test_kamino_dvi_cfg_warns_and_builds_scc() -> None:
    """The legacy solver config warns with its replacement and still accepts DVI settings."""
    with pytest.warns(
        DeprecationWarning,
        match=r"KaminoDVISolverCfg is deprecated and will be removed in a future release\. Use KaminoSCCSolverCfg",
    ):
        solver_cfg = KaminoDVISolverCfg(dynamics_solver_cfg=KaminoDVICfg(max_alternating_iterations=7))

    newton_cfg = solver_cfg.to_solver_config()

    assert newton_cfg.dynamics_solver == "scc"
    assert newton_cfg.scc.max_alternating_iterations == 7


@pytest.mark.parametrize(
    ("solver_cfg", "match"),
    [
        pytest.param(
            KaminoPADMMSolverCfg(dynamics_solver_cfg=KaminoPADMMCfg(penalty_update_method="balanced")),
            "sparse_dynamics=True",
            id="padmm_adaptive_penalties_dense",
        ),
        pytest.param(
            KaminoSCCSolverCfg(dynamics=KaminoDynamicsCfg(preconditioning=True)), "preconditioning", id="scc_precond"
        ),
    ],
)
def test_kamino_rejects_incompatible_settings(solver_cfg, match):
    with pytest.raises(ValueError, match=match):
        solver_cfg.to_solver_config()


# ----- Implicit MPM ------------------------------------------------------------------------

_MPM_FIELD_VALUES = [
    ("max_iterations", 13),
    ("tolerance", 5.0e-5),
    ("solver", "gauss-seidel"),
    ("warmstart_mode", "particles"),
    ("collider_velocity_mode", "backward"),
    ("voxel_size", 0.0375),
    ("grid_type", "dense"),
    ("grid_padding", 4),
    ("max_active_cell_count", 1024),
    ("max_leaf_node_count", 512),
    ("max_lower_node_count", 128),
    ("max_upper_node_count", 32),
    ("separate_worlds", True),
    ("transfer_scheme", "pic"),
    ("integration_scheme", "gimp"),
    ("critical_fraction", 0.25),
    ("air_drag", 0.5),
    ("collider_normal_from_sdf_gradient", True),
    ("collider_basis", "Q1"),
    ("strain_basis", "P1d"),
    ("velocity_basis", "B2"),
]

_MPM_PARTICLE_ATTRIBUTES = {
    "mpm:viscosity": 50.0,
    "mpm:friction": 0.0,
    "mpm:tensile_yield_ratio": 1.0,
    "mpm:yield_pressure": 1.0e15,
    "mpm:yield_stress": 0.0,
    "mpm:young_modulus": 1.0e15,
    "mpm:damping": 0.0,
}


def test_mpm_cfg_forwards_every_solver_field_and_not_isaac_lab_metadata():
    """Every tunable MPM field reaches ``SolverImplicitMPM.Config``; Isaac Lab-only fields do not."""
    newton_cfg = _make_solver_config(MPMSolverCfg(**dict(_MPM_FIELD_VALUES)))

    _assert_forwarded(newton_cfg, _MPM_FIELD_VALUES)
    assert not any(hasattr(newton_cfg, name) for name in ("class_type", "solver_type", "project_outside_colliders"))


@pytest.mark.parametrize(
    "mode, expected, deprecated",
    [("instantaneous", "forward", True), ("finite_difference", "backward", True), ("forward", "forward", False)],
)
def test_mpm_cfg_translates_deprecated_collider_velocity_modes(mode, expected, deprecated, recwarn):
    """Deprecated collider velocity modes warn and map to Newton's values; canonical modes pass through silently."""
    newton_cfg = _make_solver_config(MPMSolverCfg(collider_velocity_mode=mode))

    assert newton_cfg.collider_velocity_mode == expected
    deprecations = [str(w.message) for w in recwarn if issubclass(w.category, DeprecationWarning)]
    assert any(f"use {expected!r}" in message for message in deprecations) is deprecated


def test_mpm_preserves_kinematic_collider_inertia_across_worlds():
    """A massive global collider can serve independent grids without changing the shared model."""
    cfg = MPMSolverCfg(grid_type="dense", grid_padding=1, separate_worlds=True, solver="jacobi")
    builder = ModelBuilder()
    register_builder_attributes(builder, cfg)
    body = builder.add_body(mass=0.35, inertia=wp.mat33(np.eye(3)), lock_inertia=True, is_kinematic=True)
    builder.add_shape_box(body, cfg=ModelBuilder.ShapeConfig(density=0.0))
    world = ModelBuilder()
    register_builder_attributes(world, cfg)
    world.add_particle(pos=(0.0, 0.0, 1.0), vel=(0.0, 0.0, 0.0), mass=0.01, radius=0.02)
    builder.add_world(world)
    builder.add_world(world)

    MPMSolver.prepare_builder(cfg, builder)
    model = builder.finalize(device="cpu")
    solver = MPMSolver(cfg, model, wp.DeterministicMode.NOT_GUARANTEED).native

    np.testing.assert_array_equal(solver.collider_body_index.numpy(), [body])
    assert model.body_mass.numpy()[body] == pytest.approx(0.35)
    np.testing.assert_allclose(model.body_inertia.numpy()[body], np.eye(3))


@pytest.mark.parametrize("device", test_devices(DeviceScope.CUDA))
@pytest.mark.parametrize(
    ("grid", "velocity", "strain", "collider", "capture"),
    [("sparse", "B3", "P0", "pic8", True), ("fixed", "Q1", "pic", "Q1", False), ("sparse", "Q1", "P0", "pic", False)],
)
def test_mpm_steps_with_capturable_or_uncapped_particle_bases(device, grid, velocity, strain, collider, capture):
    """Bounded B3 can replay, while uncapped particle bases must run eagerly for the host cell count."""
    cfg = MPMSolverCfg(
        grid_type=grid,
        velocity_basis=velocity,
        strain_basis=strain,
        collider_basis=collider,
        max_active_cell_count=16,
        max_iterations=2,
        solver="jacobi",
        warmstart_mode="none",
    )
    builder = ModelBuilder(gravity=(0.0, 0.0, 0.0))
    register_builder_attributes(builder, cfg)
    builder.add_particle(pos=(0.01, 0.01, 0.01), vel=(0.1, 0.0, 0.0), mass=0.01, radius=0.02)
    physics = NewtonCfg(solver_cfg=cfg, use_cuda_graph=True)
    backend = NewtonBackend(NewtonBackendCfg(physics_cfg=physics, device=device), builder, dt=0.001)
    try:
        backend.init_solver()
        backend.step()
        first = backend.state_0.particle_q.numpy()[0, 0]
        backend.step()
        backend.solver_ops.check_step()
        assert first > 0.01
        assert backend.state_0.particle_q.numpy()[0, 0] > first
        assert bool(backend.graphs) is capture
    finally:
        backend.close()


@pytest.mark.skipif(not wp.get_cuda_device_count(), reason="CUDA is unavailable")
def test_mpm_solver_accepts_convex_hull_colliders():
    """Convex hulls keep their geometry type, and implicit MPM is constructed with them as colliders."""
    builder = ModelBuilder()
    register_builder_attributes(builder, MPMSolverCfg())
    mesh = newton.Mesh.create_box(1.0, 1.0, 0.05)
    shape = builder.add_shape_convex_hull(builder.add_body(), mesh=mesh)
    builder.add_particles(
        pos=[(0.0, 0.0, 0.1)],
        vel=[(0.0, 0.0, 0.0)],
        mass=[0.01],
        radius=[0.02],
        custom_attributes=_MPM_PARTICLE_ATTRIBUTES,
    )

    MPMSolver.prepare_builder(MPMSolverCfg(), builder)
    solver_cfg = MPMSolverCfg(max_iterations=2, voxel_size=0.05)
    solver = MPMSolver(solver_cfg, builder.finalize(device="cuda:0"), wp.DeterministicMode.NOT_GUARANTEED).native

    assert builder.shape_type[shape] == newton.GeoType.CONVEX_MESH
    assert isinstance(solver, SolverImplicitMPM)


@pytest.mark.parametrize("device", test_devices(DeviceScope.CUDA))
def test_mpm_collision_properties_survive_import_and_replication(monkeypatch, device):
    """Collision fragments reach every cloned shape before solver preparation; rigid contacts stay independent."""
    from isaaclab_newton.sim.schemas import MPMCollisionCfg, NewtonCollisionCfg

    from pxr import Usd, UsdGeom, UsdPhysics

    from isaaclab.sim.schemas import apply_collision_properties

    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdPhysics.Scene.Define(stage, "/physicsScene")
    root_path = "/Sources/Robot"
    for body, shapes in (("foot", ("sole", "toe")), ("shin", ("shape",))):
        body_path = f"{root_path}/{body}"
        UsdPhysics.RigidBodyAPI.Apply(UsdGeom.Xform.Define(stage, body_path).GetPrim())
        for shape in shapes:
            prim = UsdGeom.Cube.Define(stage, f"{body_path}/{shape}")
            prim.CreateSizeAttr(0.1)
            UsdPhysics.CollisionAPI.Apply(prim.GetPrim())
    apply_collision_properties(
        f"{root_path}/.*/.*", [NewtonCollisionCfg(contact_margin=0.013, contact_gap=0.017)], stage=stage
    )
    foot_cfg = MPMCollisionCfg(margin=0.02, friction=0.3, adhesion=250.0, projection_threshold=0.004)
    apply_collision_properties(f"{root_path}/foot/.*", [foot_cfg], stage=stage)
    toe_cfg = MPMCollisionCfg(margin=0.0, friction=0.0)
    apply_collision_properties(f"{root_path}/foot/toe", [toe_cfg], stage=stage)
    # Unset fields must preserve the authored values and the shin's fallbacks to its rigid shape and Newton.
    apply_collision_properties(f"{root_path}/.*/.*", [MPMCollisionCfg()], stage=stage)

    solver_cfg = MPMSolverCfg(max_iterations=2, voxel_size=0.05)
    physics_cfg = NewtonCfg(solver_cfg=solver_cfg, load_visual_shapes=False)
    sim = object.__new__(SimulationContext)
    sim.stage = stage
    sim.cfg = SimpleNamespace(physics=physics_cfg, physics_prim_path="/physicsScene", device=device)
    sim.backend_manager, sim._backend_registry = NewtonManager(physics_cfg), []
    sim.backend_manager._sim, sim.backend_manager._device = sim, device
    monkeypatch.setattr(SimulationContext, "instance", lambda: sim)
    builder, _ = newton_physics_replicate(
        sim=sim,
        sources=(root_path,),
        destinations=("/World/envs/env_{}/Robot",),
        env_ids=np.array([0, 1], dtype=np.int64),
        mapping=np.ones((1, 2), dtype=np.bool_),
    )
    # Replication must produce complete collision properties, without any solver preparation.
    names = ("margin", "friction", "adhesion", "projection_threshold")
    for env_id in (0, 1):
        for shape, expected in (("sole", (0.02, 0.3, 250.0, 0.004)), ("toe", (0.0, 0.0, 250.0, 0.004))):
            index = builder.shape_label.index(f"/World/envs/env_{env_id}/Robot/foot/{shape}")
            for name, value in zip(names, expected):
                assert builder.custom_attributes[f"mpm:collider_{name}"].values[index].value == pytest.approx(value)
    builder.add_particles(
        pos=[(0.0, 0.0, 0.1)],
        vel=[(0.0, 0.0, 0.0)],
        mass=[0.01],
        radius=[0.02],
        custom_attributes=_MPM_PARTICLE_ATTRIBUTES,
    )
    model = builder.finalize(device=device)
    solver = MPMSolver(solver_cfg, model, wp.DeterministicMode.NOT_GUARANTEED).native
    assert len(solver.collider_body_index) == 4
    shin_mu = model.shape_material_mu.numpy()[model.shape_label.index("/World/envs/env_0/Robot/shin/shape")]
    for collider, body in enumerate(solver.collider_body_index.numpy()):
        materials = {name: np.sort(values.numpy()) for name, values in solver.collider_materials(collider).items()}
        if model.body_label[body].endswith("/foot"):
            expected = {"margin": [0.0, 0.02], "friction": [0.0, 0.3], "adhesion": [250.0] * 2}
            np.testing.assert_allclose(materials["projection_threshold"], [0.004] * 2)
        else:
            expected = {"margin": [0.013], "friction": [shin_mu], "adhesion": [0.0]}
            assert materials["projection_threshold"][0] != pytest.approx(0.004)
        for name, values in expected.items():
            np.testing.assert_allclose(materials[name], values, err_msg=name)
    np.testing.assert_allclose(model.shape_margin.numpy(), 0.013)
    np.testing.assert_allclose(model.shape_gap.numpy(), 0.017)
    for name in names:
        for invalid in (-1.0, float("nan"), float("inf")):
            # A direct call validates the fragment before writing, so the value never reaches USD.
            with pytest.raises(ValueError, match=f"{name} must be finite and non-negative"):
                apply_collision_properties(f"{root_path}/shin/shape", [MPMCollisionCfg(**{name: invalid})], stage=stage)


@pytest.mark.parametrize("project_outside", [True, False])
def test_mpm_step_projects_particles_out_of_colliders_only_when_configured(project_outside):
    calls = []
    solver = SimpleNamespace(
        step=lambda *args: calls.append("step"), project_outside=lambda *args: calls.append("project")
    )

    solver_driver(MPMSolver, MPMSolverCfg(project_outside_colliders=project_outside), solver).step(
        None, None, None, None, 0.01, observables=None
    )

    assert calls == (["step", "project"] if project_outside else ["step"])


def test_mpm_keeps_solver_history_on_automatic_resets():
    """Automatic world resets must not clear shared-grid MPM history; tasks reset it explicitly."""

    def reject_reset(*args, **kwargs):
        raise AssertionError("automatic resets must not clear implicit-MPM history")

    solver_driver(MPMSolver, MPMSolverCfg(), SimpleNamespace(reset=reject_reset)).reset(None, None)


@pytest.mark.parametrize(
    ("overrides", "expected"),
    [
        pytest.param({"grid_type": "fixed"}, True, id="bounded_fixed"),
        pytest.param({"grid_type": "fixed", "max_active_cell_count": -1}, False, id="unbounded_fixed"),
        pytest.param({}, True, id="bounded_sparse"),
        pytest.param({"max_active_cell_count": -1}, False, id="unbounded_sparse"),
        pytest.param({"grid_type": "dense"}, False, id="dense"),
        pytest.param({"grid_padding": 1}, False, id="padded_sparse"),
        pytest.param({"velocity_basis": "P0"}, False, id="velocity_basis"),
        pytest.param({"strain_basis": "GIMP"}, False, id="strain_basis"),
        pytest.param({"collider_basis": "GIMP"}, False, id="collider_basis"),
    ],
)
def test_mpm_capture_supports_only_static_topology(overrides, expected):
    """Only fixed and capacity-bounded rebuildable sparse grids support CUDA graph capture."""
    values = {
        "grid_type": "sparse",
        "max_active_cell_count": 1024,
        "grid_padding": 0,
        "velocity_basis": "Q1",
        "strain_basis": "P0",
        "collider_basis": "S2",
    }

    assert mpm_supports_graph_capture(SimpleNamespace(**(values | overrides))) is expected


def test_mpm_custom_build_receives_scaled_capacity_and_resets_particle_history():
    """A custom build can run initial FK and reset the selected worlds without calling the default build."""
    resets = []

    class CustomMPM(MPMSolver):
        def build(self, model, mode, env_template):
            return SimpleNamespace(
                model=model,
                capacity=self.cfg.max_active_cell_count,
                reset=lambda state, world_mask, flags: resets.append((world_mask.numpy().tolist(), flags)),
            )

    builder = ModelBuilder()
    builder.replicate(ModelBuilder(), copy_count=2)
    model = builder.finalize(device="cpu")
    cfg = MPMSolverCfg(max_active_cells_per_world=256, separate_worlds=True)
    driver = CustomMPM(cfg, model, wp.DeterministicMode.NOT_GUARANTEED)
    state = model.state()
    driver.eval_fk(state, None, None)
    mask = wp.array([False, True, False], dtype=wp.bool, device="cpu")
    driver.reset_particle_history(state, mask)

    assert driver.native.capacity == 2 * 256
    assert cfg.max_active_cell_count == -1
    assert resets == [([False, True, False], newton.StateFlags.PARTICLE)]


@pytest.mark.parametrize(
    ("per_world", "total"), [(0, -1), (-5, -1), (True, -1), (2.5, -1), (float("nan"), -1), (256, 512)]
)
def test_mpm_rejects_invalid_or_conflicting_per_world_capacity(per_world, total):
    """Reject ambiguous or invalid capacity before creating a Newton solver."""
    cfg = MPMSolverCfg(max_active_cells_per_world=per_world, max_active_cell_count=total)
    with pytest.raises(ValueError, match="max_active_cells_per_world"):
        MPMSolver(cfg, SimpleNamespace(world_count=4), wp.DeterministicMode.NOT_GUARANTEED)


def test_mpm_checks_sparse_grid_status():
    calls = []
    solver = object.__new__(SolverImplicitMPM)
    solver.check_sparse_grid_rebuild_status = lambda: calls.append("check")

    driver = solver_driver(MPMSolver, MPMSolverCfg(), solver)
    driver.check_step()

    assert calls == ["check"]


def test_implicit_mpm_solvers_finds_mpm_entries_of_a_coupled_solver():
    mpm_solver = object.__new__(SolverImplicitMPM)
    coupled = SimpleNamespace(
        entry_names=lambda: ("media", "rigid"), solver=lambda name: mpm_solver if name == "media" else object()
    )

    assert implicit_mpm_solvers(coupled) == (mpm_solver,)
    assert implicit_mpm_solvers(mpm_solver) == (mpm_solver,)
    assert implicit_mpm_solvers(None) == ()


# ----- VBD ---------------------------------------------------------------------------------


@pytest.mark.parametrize("particle_count", [0, 1])
def test_vbd_rebuilds_its_particle_bvh_before_each_physics_step(particle_count):
    rebuilt = []
    solver = SimpleNamespace(model=SimpleNamespace(particle_count=particle_count), rebuild_bvh=rebuilt.append)

    solver_driver(VBDSolver, VBDSolverCfg(), solver).pre_step("state")

    assert rebuilt == ["state"] * particle_count
