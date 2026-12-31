# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for :class:`NewtonManager` and its :class:`NewtonBackend`: lifecycle, the step, capture, reset masks and
queries."""

from __future__ import annotations

import gc
import logging
import threading
import weakref
from functools import partial as P
from pathlib import Path
from types import SimpleNamespace

import newton
import numpy as np
import pytest
import torch
import warp as wp
from isaaclab_newton.envs.mdp import solver_fault
from isaaclab_newton.physics import (
    FeatherstoneSolverCfg,
    HydroelasticSDFCfg,
    KaminoPADMMSolverCfg,
    MJWarpOverflowMonitorCfg,
    MJWarpSolver,
    MJWarpSolverCfg,
    MPMSolverCfg,
    NewtonBackend,
    NewtonBackendCfg,
    NewtonBuilderCfg,
    NewtonCfg,
    NewtonCollisionPipelineCfg,
    NewtonManager,
    NewtonShapeCfg,
    NewtonSolver,
    NewtonSolverCfg,
    SteelSolverCfg,
    VBDSolverCfg,
    XPBDSolverCfg,
    create_builder,
    newton_backend,
)
from isaaclab_newton.physics.newton_scene_data import NewtonSceneDataBackend
from isaaclab_newton.renderers.newton_warp_renderer import NewtonWarpRenderer
from isaaclab_newton.test.fixtures.mock_newton import backend_stub
from newton import ModelFlags, StateFlags
from newton.actuators import ActuatorControlPID
from newton.geometry import HydroelasticSDF
from newton.sensors import SensorContact
from newton.solvers import SolverBase, SolverImplicitMPM, SolverKamino, SolverMuJoCo, SolverVBD

import isaaclab.sim as sim_utils
from isaaclab.actuators import IdealPDActuatorCfg, ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg, RigidObjectCfg, RigidObjectCollectionCfg
from isaaclab.managers import (
    EventManager,
    EventTermCfg,
    ObservationGroupCfg,
    ObservationManager,
    ObservationTermCfg,
    RewardManager,
    RewardTermCfg,
)
from isaaclab.physics import PhysicsEvent
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
from isaaclab.scene_data import SceneDataFormat, SceneDataProvider
from isaaclab.sensors import ContactSensorCfg, FrameTransformerCfg, ImuCfg, JointWrenchSensorCfg, PvaCfg, RayCasterCfg
from isaaclab.sensors.ray_caster.patterns import GridPatternCfg
from isaaclab.sim import SimulationCfg, SimulationContext, build_simulation_context
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.test.utils import DeviceScope, test_devices
from isaaclab.utils import configclass, instantiate

# ----- Configuration and lifecycle -------------------------------------------------------


@pytest.mark.kitless
@pytest.mark.parametrize(
    "binding, expected, use_authored_scales",
    [
        pytest.param(
            ([2, 0, 1], False),
            [[13, 17, 16], [7, 9.5, 12], [3, 4.5, 6.5], [5, 7, 13]],
            False,
            id="open",
        ),
        pytest.param(
            ([2, 0, 1], True),
            [[9, 12, 14.5], [7, 9.5, 12], [3, 4.5, 6.5]],
            True,
            id="closed_with_authored_scales",
        ),
    ],
)
def test_cable_geometry_preserves_open_ends_and_closes_periodic_seam(
    binding: tuple[list[int], bool], expected: list[list[float]], use_authored_scales: bool
) -> None:
    """Open cables retain their endpoints and periodic cables use the authored capsule lengths."""
    poses = wp.array(
        [[1, 2, 3, 0, 0, 0, 1], [5, 7, 11, 0, 0, 0, 1], [13, 17, 19, 0, 0, 0, 1]],
        dtype=wp.transformf,
        device="cpu",
    )
    authored_scales = [(0.1, 1, 0.1), (0.1, 2, 0.1), (0.1, 3, 0.1)]
    model_scales = [(1.0, 1.0, 1.0)] * 3 if use_authored_scales else authored_scales
    model = SimpleNamespace(
        device=wp.get_device("cpu"),
        shape_body=wp.array([0, 1, 2], dtype=wp.int32, device="cpu"),
        shape_transform=wp.array([wp.transform_identity()] * 3, dtype=wp.transformf, device="cpu"),
        shape_scale=wp.array(model_scales, dtype=wp.vec3f, device="cpu"),
    )
    manager = SimpleNamespace(
        backend=SimpleNamespace(
            model=model, state_0=SimpleNamespace(body_q=poses), solver=None, transforms_may_change_on_graph_replay=False
        )
    )
    backend = NewtonSceneDataBackend(manager)
    cable_scales = (
        {index: wp.vec3(*scale) for index, scale in enumerate(authored_scales)} if use_authored_scales else None
    )
    backend.initialize_geometry([], {"/Cable": binding}, cable_scales)
    points = SceneDataProvider(backend).get_geometry_points()
    np.testing.assert_allclose(points["/Cable"].numpy(), expected)


@pytest.mark.parametrize(
    "num_substeps, collision_decimation, should_warn",
    [(8, 0, False), (8, 7, False), (8, 8, True), (8, 16, True)],
)
def test_newton_cfg_warns_when_collision_decimation_never_fires(
    num_substeps, collision_decimation, should_warn, caplog
):
    with caplog.at_level(logging.WARNING, logger="isaaclab_newton.physics.newton_manager_cfg"):
        NewtonCfg(num_substeps=num_substeps, collision_decimation=collision_decimation)

    assert any("collision_decimation" in record.getMessage() for record in caplog.records) is should_warn


def test_newton_shape_cfg_defaults_match_newton():
    """Applying the default shape settings never overrides the materials Newton authors."""
    upstream = newton.ModelBuilder().default_shape_cfg
    shape_cfg = NewtonShapeCfg()

    assert (shape_cfg.ke, shape_cfg.kd, shape_cfg.mu) == (upstream.ke, upstream.kd, upstream.mu)


def test_collision_cfg_leaves_max_triangle_pairs_to_newton():
    """The default must not override Newton's estimate, which grows with the world count."""
    args = newton_backend.collision_pipeline_args(NewtonCollisionPipelineCfg())
    assert args["max_triangle_pairs"] is None
    assert args["include_static_kinematic_pairs"] is True


def test_hydroelastic_sdf_cfg_matches_newton_config():
    """HydroelasticSDFCfg must match Newton's HydroelasticSDF.Config fields and defaults."""
    assert vars(HydroelasticSDFCfg()) == vars(HydroelasticSDF.Config())

    # Original positional order must remain backward-compatible.
    pos_cfg = HydroelasticSDFCfg(False, 0.5, False, True, True)
    assert pos_cfg.reduce_contacts is False
    assert pos_cfg.buffer_fraction == 0.5
    assert pos_cfg.normal_matching is False
    assert pos_cfg.anchor_contact is True
    assert pos_cfg.output_contact_surface is True

    cfg = NewtonCollisionPipelineCfg(
        sdf_hydroelastic_config=HydroelasticSDFCfg(output_contact_surface=True, mc_edge_clamp_min=0.0)
    )
    hydro_cfg = newton_backend.collision_pipeline_args(cfg)["sdf_hydroelastic_config"]
    assert isinstance(hydro_cfg, HydroelasticSDF.Config)
    assert hydro_cfg.output_contact_surface is True
    assert hydro_cfg.mc_edge_clamp_min == 0.0


@pytest.mark.parametrize("device", test_devices(DeviceScope.CUDA))
def test_collision_cfg_filters_static_and_kinematic_pairs(device):
    """Disabling static/kinematic pairs drops immovable-immovable contacts while keeping dynamic contacts."""

    def _run_collision(include_static_kinematic_pairs: bool) -> list[tuple[int, int]]:
        cfg = NewtonCfg(
            solver_cfg=XPBDSolverCfg(),
            collision_cfg=NewtonCollisionPipelineCfg(
                broad_phase="sap",
                include_static_kinematic_pairs=include_static_kinematic_pairs,
            ),
            use_cuda_graph=False,
        )
        builder = create_builder(cfg)
        builder.add_ground_plane()
        builder.begin_world()
        kin_a = builder.add_body(
            xform=wp.transform(wp.vec3(0.0, 0.0, 0.05), wp.quat_identity()), mass=1.0, is_kinematic=True
        )
        builder.add_shape_box(body=kin_a, hx=0.1, hy=0.1, hz=0.1)
        kin_b = builder.add_body(
            xform=wp.transform(wp.vec3(0.05, 0.0, 0.05), wp.quat_identity()), mass=1.0, is_kinematic=True
        )
        builder.add_shape_box(body=kin_b, hx=0.1, hy=0.1, hz=0.1)
        dyn = builder.add_body(
            xform=wp.transform(wp.vec3(0.0, 0.0, 0.24), wp.quat_identity()), mass=1.0, is_kinematic=False
        )
        builder.add_shape_box(body=dyn, hx=0.1, hy=0.1, hz=0.1)
        builder.end_world()

        backend = NewtonBackend(NewtonBackendCfg(physics_cfg=cfg, device=device), builder=builder, dt=0.01)
        backend.init_solver()
        backend.collision_pipeline.collide(backend.state_0, backend.contacts)
        n = int(backend.contacts.rigid_contact_count.numpy()[0])
        s0 = backend.contacts.rigid_contact_shape0.numpy()[:n]
        s1 = backend.contacts.rigid_contact_shape1.numpy()[:n]
        shape_body = backend.model.shape_body.numpy()
        return [tuple(sorted((int(shape_body[a]), int(shape_body[b])))) for a, b in zip(s0, s1)]

    with_immovable = set(_run_collision(True))
    without_immovable = set(_run_collision(False))

    # Static (-1) vs kinematic (0, 1) and kinematic (0) vs kinematic (1) are present by default and filtered when False.
    assert (-1, 0) in with_immovable or (0, 1) in with_immovable
    assert all(a == 2 or b == 2 for a, b in without_immovable), f"Unexpected immovable pair: {without_immovable}"
    assert (0, 2) in without_immovable and (0, 2) in with_immovable


def test_explicit_collision_capacity_reaches_the_solver_before_construction():
    """A configured pipeline capacity must also size solver scratch allocated at construction."""

    class CapacitySeen(Exception):
        pass

    class RecordingSolver(NewtonSolver):
        def build(self, model, mode, env_template):
            assert model.rigid_contact_max == 48
            raise CapacitySeen

    cfg = NewtonCfg(
        solver_cfg=NewtonSolverCfg(class_type=RecordingSolver),
        collision_cfg=NewtonCollisionPipelineCfg(rigid_contact_max=48),
    )
    backend = backend_stub(
        cfg=cfg, model=SimpleNamespace(rigid_contact_max=None), deterministic_mode=wp.DeterministicMode.NOT_GUARANTEED
    )

    with pytest.raises(CapacitySeen):
        backend.init_solver()


def test_kamino_rejects_conflicting_contact_capacities():
    cfg = KaminoPADMMSolverCfg(max_contacts_per_world=32, use_fk_solver=False)
    model = SimpleNamespace(rigid_contact_max=128, world_count=2)

    with pytest.raises(ValueError, match="one consistent contact capacity"):
        instantiate(cfg, model, wp.DeterministicMode.NOT_GUARANTEED)


def test_all_shapes_sdf_config_validates_after_update():
    cfg = NewtonCollisionPipelineCfg.SDFAllShapesCfg()
    cfg.sdf_max_resolution = 7
    with pytest.raises(ValueError, match="divisible by 8"):
        cfg.validate()
    cfg.sdf_target_voxel_size = 0.01
    cfg.validate()


@pytest.mark.parametrize("device", test_devices(DeviceScope.CUDA))
def test_all_shapes_sdf_provisions_analytic_colliders(device):
    """Ordinary and variant colliders have SDFs without overriding authored settings."""
    collision = NewtonCollisionPipelineCfg(
        speculative_contact_gap_max=0.01,
        sdf_all_shapes=NewtonCollisionPipelineCfg.SDFAllShapesCfg(sdf_max_resolution=32),
    )
    cfg = NewtonCfg(
        solver_cfg=XPBDSolverCfg(),
        collision_cfg=collision,
        num_substeps=2,
        collision_decimation=1,
        use_cuda_graph=False,
    )
    builder = create_builder(cfg)
    builder.begin_world()
    body = builder.add_body(mass=1.0)
    builder.add_shape_box(body=body, hx=0.1, hy=0.1, hz=0.1)
    builder.add_shape_sphere(body=body, radius=0.05)
    cable = builder.add_shape_capsule(body=body, radius=0.02, half_height=0.13)
    cable_scale = builder.shape_scale[cable]
    barrel = builder.add_shape_cylinder(body=body, radius=0.05, half_height=0.04, barrel_radius=0.08)
    mesh = newton.Mesh.create_box(0.05, 0.05, 0.05, compute_inertia=False)
    authored_sdf = builder.add_shape_mesh(body=body, mesh=mesh)
    builder.shape_sdf_max_resolution[authored_sdf] = 16
    builder.shape_sdf_narrow_band_range[authored_sdf] = (-0.02, 0.03)
    builder.shape_sdf_texture_format[authored_sdf] = "float32"
    builder.shape_sdf_padding[authored_sdf] = 0.02
    force_only = builder.add_shape_mesh(body=body, mesh=mesh)
    builder.shape_force_sdf[force_only] = True
    builder.shape_sdf_narrow_band_range[force_only] = (-0.03, 0.04)
    variants = []
    for shape in ("box", "sphere"):
        variant = newton.ModelBuilder(up_axis=builder.up_axis)
        variant_body = variant.add_body(mass=0.1)
        if shape == "box":
            variant.add_shape_box(body=variant_body, hx=0.04, hy=0.04, hz=0.04)
        else:
            variant.add_shape_sphere(body=variant_body, radius=0.04)
        variants.append(variant)
    builder.add_body_variants(body, variants)
    builder.end_world()
    plain_cfg = NewtonCfg(solver_cfg=XPBDSolverCfg(), use_cuda_graph=False)
    plain_builder = create_builder(plain_cfg)
    plain_builder.begin_world()
    plain_builder.add_builder(builder)
    plain_builder.end_world()

    backend = NewtonBackend(NewtonBackendCfg(physics_cfg=cfg, device=device), builder, dt=0.01)
    assert builder.shape_sdf_max_resolution[authored_sdf] == 16
    assert builder.shape_sdf_narrow_band_range[authored_sdf] == (-0.02, 0.03)
    assert builder.shape_sdf_texture_format[authored_sdf] == "float32"
    assert builder.shape_sdf_padding[authored_sdf] == 0.02
    assert builder.shape_sdf_max_resolution[force_only] == 32
    assert builder.shape_sdf_narrow_band_range[force_only] == (-0.03, 0.04)
    assert newton_backend.collision_pipeline_args(collision)["speculative_contact_gap_max"] == 0.01
    assert backend.model.shape_count == 7
    barrel_vertices = builder.shape_source[barrel].vertices
    assert np.hypot(barrel_vertices[:, 0], barrel_vertices[:, 1]).max() > 0.055
    assert (backend.model._shape_sdf_index.numpy() >= 0).all()
    assert (backend.model._shape_edge_range.numpy()[:, 1] > 0).all()
    assert (backend.model._variant_shape_geometry["_shape_sdf_index"].numpy() >= 0).all()
    backend.model.select_body_variants(
        wp.array([1], dtype=wp.int32, device=device), bodies=wp.array([body], dtype=wp.int32, device=device)
    )
    assert (backend.model._shape_sdf_index.numpy() >= 0).all()
    scene_data = NewtonSceneDataBackend(SimpleNamespace(backend=backend))
    scene_data.initialize_geometry([], {"cable": ([cable], False)}, {cable: cable_scale})
    source, _ = scene_data.get_geometry_batches()[0]
    assert backend.model.shape_scale.numpy()[cable, 1] == 1.0
    assert source.shape_scale.numpy()[cable, 1] == pytest.approx(0.13)
    plain_backend = NewtonBackend(NewtonBackendCfg(physics_cfg=plain_cfg, device=device), plain_builder, dt=0.01)
    assert newton.GeoType.SPHERE in plain_backend.model._variant_shape_geometry["shape_type"].numpy()


def test_reset_lets_consumers_bind_each_new_backend_before_the_solver_exists(monkeypatch):
    """Each hard reset finalizes a new backend, dispatches ``PHYSICS_READY``, then builds the solver.

    Graph-replay invalidation from before a hard reset belongs to the discarded graph, so the new model's consumers
    can read transforms before the solver is rebuilt.
    """
    events, backends = [], []
    sim_cfg = SimulationCfg(
        dt=1.0 / 120.0, device="cpu", physics=NewtonCfg(solver_cfg=MJWarpSolverCfg(), use_cuda_graph=False)
    )

    with build_simulation_context(sim_cfg=sim_cfg) as sim:

        def on_physics_ready(_):
            events.append("ready")
            backend = sim.get_or_create_backend(NewtonBackendCfg(physics_cfg=sim.cfg.physics, device=sim.device))
            assert backend is sim.backend_manager.backend
            assert backend.solver is None
            backends.append(backend)
            sim.get_scene_data_provider().get_transforms(SceneDataFormat.Transform())
            # Asset pose reads resolve pending FK through the manager.
            sim.backend_manager.forward()

        builder = sim.get_or_create_backend(NewtonBuilderCfg(physics_cfg=sim.cfg.physics))
        builder.add_joint_revolute(parent=-1, child=builder.add_body(mass=1.0), axis=(0, 0, 1))
        monkeypatch.setattr(sim, "_prepare_newton_visualizer_for_capture", lambda: events.append("prepare"))
        sim.backend_manager.register_callback(on_physics_ready, PhysicsEvent.PHYSICS_READY)

        sim.reset()
        assert isinstance(sim.backend_manager.backend.solver, SolverMuJoCo)
        # as a write during graph capture does
        sim.backend_manager.backend.transforms_may_change_on_graph_replay = True
        sim.reset()

    assert events == ["ready", "prepare"] * 2
    assert backends[0] is not backends[1]


@pytest.mark.parametrize(
    ("solver_cfg_factory", "solver_cls", "collision_pipeline"),
    [
        pytest.param(P(MJWarpSolverCfg, use_mujoco_cpu=True), SolverMuJoCo, False, id="mujoco_cpu"),
        pytest.param(P(MJWarpSolverCfg, use_mujoco_contacts=True), SolverMuJoCo, False, id="mjwarp_internal"),
        pytest.param(P(MJWarpSolverCfg, use_mujoco_contacts=False), SolverMuJoCo, True, id="mjwarp_pipeline"),
        pytest.param(XPBDSolverCfg, newton.solvers.SolverXPBD, True, id="xpbd"),
        pytest.param(VBDSolverCfg, SolverVBD, True, id="vbd"),
        pytest.param(FeatherstoneSolverCfg, newton.solvers.SolverFeatherstone, True, id="featherstone"),
        pytest.param(SteelSolverCfg, newton.solvers.SolverSteel, True, id="steel"),
        pytest.param(KaminoPADMMSolverCfg, SolverKamino, True, id="kamino"),
        pytest.param(P(KaminoPADMMSolverCfg, integrator="moreau"), SolverKamino, False, id="kamino_moreau"),
        pytest.param(P(MPMSolverCfg, max_iterations=2, voxel_size=0.05), SolverImplicitMPM, False, id="mpm"),
    ],
)
def test_reset_builds_the_configured_solver_and_steps(solver_cfg_factory, solver_cls, collision_pipeline):
    """Every solver configuration builds its Newton solver through the manager and advances a step."""
    solver_cfg = solver_cfg_factory()
    sim_cfg = SimulationCfg(
        dt=1.0 / 120.0,
        device="cuda:0",
        physics=NewtonCfg(
            solver_cfg=solver_cfg,
            use_cuda_graph=False,
        ),
    )

    with build_simulation_context(sim_cfg=sim_cfg) as sim:
        builder = sim.get_or_create_backend(NewtonBuilderCfg(physics_cfg=sim.cfg.physics))
        if solver_cls is SolverImplicitMPM:
            builder.add_particle_grid(
                pos=wp.vec3(-0.05, -0.05, 0.10),
                rot=wp.quat_identity(),
                vel=wp.vec3(0.0),
                dim_x=2,
                dim_y=2,
                dim_z=2,
                cell_x=0.05,
                cell_y=0.05,
                cell_z=0.05,
                mass=0.01,
                jitter=0.0,
                radius_mean=0.02,
            )
        elif solver_cls is SolverVBD:
            builder.add_cloth_mesh(
                pos=wp.vec3(0.0, 0.0, 0.1),
                rot=wp.quat_identity(),
                scale=1.0,
                vel=wp.vec3(0.0),
                vertices=[wp.vec3(0.0, 0.0, 0.0), wp.vec3(0.1, 0.0, 0.0), wp.vec3(0.0, 0.1, 0.0)],
                indices=[0, 1, 2],
                density=1.0,
                particle_radius=0.01,
            )
        else:
            body = builder.add_link(mass=1.0)
            joint = builder.add_joint_revolute(parent=-1, child=body, axis=(0, 0, 1))
            builder.add_articulation([joint])

        sim.reset()
        sim.step(visualize=False)

        backend = sim.backend_manager.backend
        assert isinstance(sim.backend_manager, NewtonManager)
        assert isinstance(backend.solver, solver_cls)
        assert (backend.collision_pipeline is not None) is collision_pipeline
        # Kamino's Moreau integrator owns its pipeline instead of the backend.
        moreau = getattr(solver_cfg, "integrator", None) == "moreau"
        assert (backend.solver.collision_pipeline is not None) is moreau


def test_step_after_a_hard_reset_never_reads_the_old_model():
    """Collision and the captured step bind the new model's buffers (CUDA error 700 before the fix)."""
    sim_cfg = SimulationCfg(
        dt=1.0 / 120.0,
        device="cuda:0",
        physics=NewtonCfg(solver_cfg=MJWarpSolverCfg(use_mujoco_contacts=False), num_substeps=2),
    )

    with build_simulation_context(sim_cfg=sim_cfg) as sim:
        builder = sim.get_or_create_backend(NewtonBuilderCfg(physics_cfg=sim.cfg.physics))
        for _ in range(8):
            body = builder.add_body(mass=1.0)
            builder.add_joint_free(child=body)
            builder.add_shape_box(body=body, hx=0.1, hy=0.1, hz=0.1)
        builder.add_ground_plane()
        sim.reset()
        old_backend = sim.backend_manager.backend
        old_model = old_backend.collision_pipeline.model
        sim.step(visualize=False)

        sim.reset()
        assert sim.backend_manager.backend is not old_backend
        assert old_backend.model is old_backend.state_0 is old_backend.control is None
        assert sum(isinstance(cfg, NewtonBackendCfg) for cfg, _ in sim._backend_registry) == 1

        # Free the arrays collide() reads off the old model and reuse their memory, so stale reads see garbage.
        for attr in ("shape_transform", "shape_body", "shape_type", "shape_scale", "shape_collision_radius"):
            setattr(old_model, attr, None)
        gc.collect()
        wp.synchronize_device("cuda:0")
        _churn = [wp.zeros(1 << 16, dtype=wp.float32, device="cuda:0") for _ in range(128)]  # noqa: F841

        sim.step(visualize=False)
        sim.step(visualize=False)
        wp.synchronize_device("cuda:0")


class _State:
    """Named state stand-in that records force clearing and copies."""

    body_count = particle_count = 0

    def __init__(self, name, events):
        self.name, self._events = name, events

    def clear_forces(self):
        self._events.append(("clear", self.name))

    def assign(self, other):
        self._events.append(("assign", self.name, other.name))


def _recording_backend(
    events,
    *,
    single_state=True,
    num_substeps=1,
    device="cpu",
    captures=False,
    supports_substep_state_flags=False,
    ignored_model_changes=None,
    **cfg,
):
    """A backend whose solver hooks and states record every operation of a step."""

    class RecordingSolver(NewtonSolver):
        def build(self, model, mode, env_template):
            return SimpleNamespace(
                collision_pipeline=None, notify_model_changed=lambda flags: events.append(("notify", flags))
            )

        def supports_capture(self):
            return captures

        def supports_substep_state_flags(self):
            return supports_substep_state_flags

        def substep_state_flags_support_observables(self, *observables):
            return not any(obs is not None and obs.is_requested("qacc_smooth") for obs in observables)

        def uses_collision_pipeline(self):
            return False

        def pre_step(self, state):
            events.append(("pre_step", state.name))

        def step(self, state_in, state_out, *_args, observables=None, state_in_flags=None, state_out_flags=None):
            events.append(("step", state_in.name, state_out.name))
            if state_in_flags is not None or state_out_flags is not None:
                events.append(("state_flags", state_in_flags, state_out_flags))
            if observables is not None:
                events.append(("observables", observables))

        def post_step(self, state):
            events.append(("post_step", state.name))

        def eval_fk(self, state, worlds, articulations):
            events.append(("fk",))

    RecordingSolver.single_state = single_state
    RecordingSolver.ignored_model_changes = ignored_model_changes or {}
    physics_cfg = NewtonCfg(num_substeps=num_substeps, solver_cfg=NewtonSolverCfg(class_type=RecordingSolver), **cfg)
    backend = backend_stub(
        cfg=physics_cfg,
        device=wp.get_device(device),
        deterministic_mode=wp.DeterministicMode.NOT_GUARANTEED,
        model=object(),
        state_0=_State("state_0", events),
        state_1=_State("state_1", events),
        control=object(),
        collision_pipeline=None,
        contacts=None,
        dt=0.002,
        num_substeps=num_substeps,
        solver_dt=0.002 / num_substeps,
        actuators=None,
        actuators_active=False,
        lab_actuators_active=False,
        handles_actions=False,
        contact_sensors={},
        imu_sensors=[],
        world_mask=wp.zeros(2, dtype=wp.bool, device=device),
        fk_mask=wp.zeros(1, dtype=wp.bool, device=device),
        kinematics_dirty=False,
        transforms_may_change_on_graph_replay=False,
        timestamp=0,
        model_changes=set(),
        warned_model_changes=set(),
        pre_actuator_callbacks=[],
        post_actuator_callbacks=[],
        state_force_callbacks=[],
        post_solver_substep_callbacks=[],
        solver_observables=None,
        post_step_callbacks=[],
        solver_init_callbacks=[],
        decimation=1,
        capture=None,
        graphs={},
    )
    backend.init_solver()
    events.clear()
    return backend


_ASSETS = Path(__file__).resolve().parents[1] / "assets" / "data"
"""Directory holding the checked-in USD fixtures."""


def _cube(prim_path: str, y: float, **spawn) -> RigidObjectCfg:
    """Return a unit-mass cube with a collider at lateral offset ``y`` [m]."""
    return RigidObjectCfg(
        prim_path=prim_path,
        spawn=sim_utils.CuboidCfg(
            size=(0.2, 0.2, 0.2),
            rigid_props=sim_utils.UsdPhysicsRigidBodyCfg(),
            mass_props=sim_utils.MassCfg(mass=1.0),
            collision_props=sim_utils.UsdPhysicsCollisionCfg(),
            **spawn,
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, y, 0.5)),
    )


def _robot(name: str, usd: str, y: float, actuators: dict, **kwargs) -> ArticulationCfg:
    """Return the articulation fixture ``usd`` at lateral offset ``y`` [m] inside every environment."""
    return ArticulationCfg(
        prim_path=f"{{ENV_REGEX_NS}}/{name}",
        spawn=sim_utils.UsdFileCfg(usd_path=str(_ASSETS / usd)),
        init_state=ArticulationCfg.InitialStateCfg(pos=(0.0, y, 1.0)),
        actuators=actuators,
        **kwargs,
    )


@configclass
class _EveryEntitySceneCfg(InteractiveSceneCfg):
    """One entity of each kind, with every feature that registers with the simulation."""

    env_spacing = 12.0
    terrain = TerrainImporterCfg(prim_path="/World/ground", terrain_type="plane")
    cube = _cube("{ENV_REGEX_NS}/Cube", 0.0, activate_contact_sensors=True)
    cubes = RigidObjectCollectionCfg(
        rigid_objects={"a": _cube("{ENV_REGEX_NS}/A", 2.0), "b": _cube("{ENV_REGEX_NS}/B", 3.0)}
    )
    # Newton-native actuators add a post-actuator hook; joint wrenches request solver outputs.
    pendulum = _robot(
        "Pendulum",
        "revolute_pendulum.usda",
        6.0,
        {"joint": IdealPDActuatorCfg(joint_names_expr=[".*"], stiffness=10.0, damping=1.0)},
        enable_joint_wrench=True,
    )
    # A public joint order adds a post-step hook.
    legs = _robot(
        "Legs",
        "floating_two_leg.usda",
        8.0,
        {"legs": ImplicitActuatorCfg(joint_names_expr=[".*"], stiffness=10.0, damping=1.0)},
        joint_ordering=("LF_KFE", "RH_HAA", "LF_HAA", "RH_KFE", "LF_HFE", "RH_HFE"),
    )
    # Fixed tendons build a solver tendon control.
    hand = _robot(
        "Hand",
        "fixed_tendon_hand.usda",
        10.0,
        {"tendon_joints": ImplicitActuatorCfg(joint_names_expr=[".*J(1|2)"], stiffness=None, damping=None)},
    )
    imu = ImuCfg(prim_path="{ENV_REGEX_NS}/Cube")
    pva = PvaCfg(prim_path="{ENV_REGEX_NS}/Cube")
    contact = ContactSensorCfg(prim_path="{ENV_REGEX_NS}/Cube")
    frames = FrameTransformerCfg(
        prim_path="{ENV_REGEX_NS}/Cube",
        target_frames=[FrameTransformerCfg.FrameCfg(name="arm", prim_path="{ENV_REGEX_NS}/Pendulum/Arm")],
    )
    wrench = JointWrenchSensorCfg(prim_path="{ENV_REGEX_NS}/Pendulum")
    rays = RayCasterCfg(
        prim_path="{ENV_REGEX_NS}/Cube",
        pattern_cfg=GridPatternCfg(resolution=0.2, size=(0.4, 0.4)),
        mesh_prim_paths=["/World/ground"],
    )


_LIFETIME_DEVICES = [
    pytest.param("cpu", False, id="cpu"),
    pytest.param("cuda:0", False, id="cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA")),
    pytest.param(
        "cuda:0", True, id="cuda-graph", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA")
    ),
]


@pytest.mark.parametrize(("device", "use_cuda_graph"), _LIFETIME_DEVICES)
def test_dropped_scene_frees_its_entities_and_ends_their_registrations(device, use_cuda_graph):
    """A scene is the only owner of its entities: dropping it frees them, and the next step ends their callbacks,
    step hooks, IMU sensors and solver-output requests and runs, even while an actuator collection is referenced."""
    sim_cfg = SimulationCfg(
        device=device, physics=NewtonCfg(solver_cfg=MJWarpSolverCfg(), use_cuda_graph=use_cuda_graph)
    )
    with build_simulation_context(sim_cfg=sim_cfg) as sim:
        manager = sim.backend_manager
        callbacks = len(manager._callbacks)
        scene = InteractiveScene(_EveryEntitySceneCfg(num_envs=2), sim)
        sim.reset()
        for _ in range(2):
            scene.write_data_to_sim()
            sim.step()
            scene.update(sim.cfg.dt)
        retained = scene.articulations["pendulum"].actuators
        entities = {"scene": scene, **scene.articulations, **scene.rigid_objects, **scene.rigid_object_collections}
        entities |= scene.sensors | {f"{name}.actuators": art.actuators for name, art in scene.articulations.items()}
        alive = {name: weakref.ref(entity) for name, entity in entities.items() if entity is not retained}

        gc.collect()
        gc.disable()
        try:
            del scene, entities
            # the scene and its entities are freed at once; adapters their hooks hold go when the next step ends them
            assert [name for name, ref in alive.items() if ref() is not None and not name.endswith(".actuators")] == []
            sim.step()
            assert [name for name, ref in alive.items() if ref() is not None] == []
        finally:
            gc.enable()
        backend = manager.backend
        assert len(manager._callbacks) == callbacks
        assert backend.post_actuator_callbacks == backend.post_step_callbacks == backend.imu_sensors == []
        assert manager.get_solver_observables() is None
        del retained


@pytest.mark.skipif(not torch.cuda.is_available(), reason="captures a CUDA graph")
def test_freeing_an_owner_without_step_hooks_keeps_the_captured_step():
    """Only ending a step hook, IMU sensor or solver-output request captures the step again."""
    sim_cfg = SimulationCfg(device="cuda:0", physics=NewtonCfg(solver_cfg=MJWarpSolverCfg(), use_cuda_graph=True))
    with build_simulation_context(sim_cfg=sim_cfg) as sim:
        scene = InteractiveScene(_EveryEntitySceneCfg(num_envs=2), sim)
        sim.reset()
        for _ in range(2):
            sim.step()
        backend = sim.backend_manager.backend
        graphs = dict(backend.graphs)
        assert graphs

        class Listener:
            def on_stop(self, _event):
                pass

        listener = Listener()
        sim.backend_manager.register_callback(listener.on_stop, PhysicsEvent.STOP, owner=listener)
        del listener
        sim.step()

        assert backend.graphs == graphs
        del scene


# ----- Solver initialization and contacts ----------------------------------------------------


@pytest.mark.parametrize(
    "solver_cfg", [KaminoPADMMSolverCfg(), MPMSolverCfg(), MJWarpSolverCfg()], ids=["kamino", "mpm", "mjwarp"]
)
def test_init_solver_rejects_a_determinism_guarantee_the_solver_cannot_honor(solver_cfg):
    cfg = NewtonCfg(solver_cfg=solver_cfg, deterministic_mode="gpu_to_gpu")
    backend = backend_stub(cfg=cfg, model=None, deterministic_mode=newton_backend._resolve_deterministic_mode(cfg))

    with pytest.raises(ValueError, match="not supported"):
        backend.init_solver()


@pytest.mark.parametrize(
    ("solver_cfg", "deterministic", "deterministic_mode", "expected"),
    [
        pytest.param(XPBDSolverCfg(), False, "not_guaranteed", wp.DeterministicMode.NOT_GUARANTEED, id="no_request"),
        pytest.param(XPBDSolverCfg(), True, "not_guaranteed", wp.DeterministicMode.RUN_TO_RUN, id="generic_request"),
        pytest.param(XPBDSolverCfg(), True, "gpu_to_gpu", wp.DeterministicMode.GPU_TO_GPU, id="explicit_mode_wins"),
        pytest.param(
            MJWarpSolverCfg(use_mujoco_cpu=True), True, "not_guaranteed", wp.DeterministicMode.NOT_GUARANTEED, id="cpu"
        ),
    ],
)
def test_deterministic_request_resolves_to_the_mode_the_solver_applies(
    solver_cfg, deterministic, deterministic_mode, expected
):
    cfg = NewtonCfg(solver_cfg=solver_cfg, deterministic=deterministic, deterministic_mode=deterministic_mode)

    assert newton_backend._resolve_deterministic_mode(cfg) == expected


@pytest.mark.parametrize(
    ("configured", "model_capacity", "expected"), [(None, None, 8), (2, 16, 8), (16, None, 16), (None, 16, 16)]
)
def test_collision_pipeline_sizes_contacts_once_for_the_solver(configured, model_capacity, expected, monkeypatch):
    """Allocate once at the solver capacity, honoring larger explicit pipeline or model capacities."""
    builder = newton.ModelBuilder()
    builder.add_shape_sphere(builder.add_body(), radius=0.1)
    cfg = NewtonCfg(
        solver_cfg=MJWarpSolverCfg(use_mujoco_contacts=False, nconmax=8),
        collision_cfg=NewtonCollisionPipelineCfg(rigid_contact_max=configured),
    )
    cfg.solver_cfg.class_type.prepare_builder(cfg.solver_cfg, builder)
    backend = NewtonBackend(NewtonBackendCfg(physics_cfg=cfg, device="cpu"), builder, dt=0.01)
    backend.model.rigid_contact_max = model_capacity
    pipelines = []
    create_pipeline = MJWarpSolver.create_collision_pipeline

    def record_pipeline(self, **kwargs):
        pipeline = create_pipeline(self, **kwargs)
        pipelines.append(pipeline)
        return pipeline

    monkeypatch.setattr(MJWarpSolver, "create_collision_pipeline", record_pipeline)
    backend.init_solver()
    backend._allocate_contacts()  # Contact-sensor registration must reuse the existing pipeline.

    assert len(pipelines) == 1
    assert backend.contacts.rigid_contact_max == expected
    assert backend.solver_observables is None


@pytest.mark.parametrize("device", test_devices(DeviceScope.CUDA))
def test_hydroelastic_contacts_keep_per_contact_stiffness_when_nconmax_grows(device: str) -> None:
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
    box_mesh = newton.Mesh.create_box(0.05, 0.05, 0.05, compute_inertia=False)
    ground_mesh = newton.Mesh.create_box(0.25, 0.25, 0.05, compute_inertia=False)
    box_mesh.build_sdf(margin=0.005, max_resolution=32, device=device)
    ground_mesh.build_sdf(margin=0.005, max_resolution=32, device=device)

    builder.begin_world()
    body = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.025), wp.quat_identity()))
    builder.add_shape_mesh(
        body,
        mesh=box_mesh,
        cfg=newton.ModelBuilder.ShapeConfig(is_hydroelastic=True, kh=1.0e6, density=1000.0, margin=0.0, gap=0.0),
    )
    builder.add_shape_mesh(
        -1,
        xform=wp.transform(wp.vec3(0.0, 0.0, -0.025), wp.quat_identity()),
        mesh=ground_mesh,
        cfg=newton.ModelBuilder.ShapeConfig(is_hydroelastic=True, kh=1.0e9, margin=0.0, gap=0.0),
    )
    builder.end_world()

    # Large nconmax forces required > CollisionPipeline's auto-estimate in non-deterministic mode.
    cfg = NewtonCfg(solver_cfg=MJWarpSolverCfg(use_mujoco_contacts=False, nconmax=12000), num_substeps=1)
    cfg.solver_cfg.class_type.prepare_builder(cfg.solver_cfg, builder)
    backend = NewtonBackend(NewtonBackendCfg(physics_cfg=cfg, device=device), builder, dt=1.0 / 60.0)
    backend.init_solver()
    backend.capture = None
    backend.actuators_active = True
    backend.step()

    assert backend.contacts.rigid_contact_max == 12000
    assert backend.contacts.per_contact_shape_properties is True
    assert backend.contacts.rigid_contact_stiffness is not None
    contact_count = int(backend.contacts.rigid_contact_count.numpy()[0])
    assert contact_count > 0
    assert np.any(backend.contacts.rigid_contact_stiffness.numpy()[:contact_count] > 0.0)


class _Requester:
    """Weakly referenceable stand-in for an asset or sensor that requests solver outputs."""


@pytest.mark.parametrize("device", test_devices(DeviceScope.CUDA))
@pytest.mark.parametrize("replay", [False, True], ids=["eager", "replay"])
def test_mjwarp_overflow_monitor_reports_nconmax(device: str, replay: bool, caplog) -> None:
    """The monitor survives consumer release and a clean final substep, eagerly and on the first replay."""
    cfg = NewtonCfg(
        solver_cfg=MJWarpSolverCfg(use_mujoco_contacts=False, nconmax=1, iterations=1, ls_iterations=1),
        collision_cfg=NewtonCollisionPipelineCfg(rigid_contact_max=64),
        num_substeps=2,
        monitors=[MJWarpOverflowMonitorCfg(interval=1)],
    )
    with build_simulation_context(sim_cfg=SimulationCfg(dt=1.0 / 60.0, device=device, physics=cfg)) as sim:
        manager = sim.backend_manager
        owner = _Requester()
        manager.request_solver_observables(SolverBase.ObservableKind.BODY_QDD, owner=owner)
        builder = sim.get_or_create_backend(NewtonBuilderCfg(physics_cfg=cfg))
        builder.add_ground_plane()
        for i in range(4):
            body = builder.add_body(
                xform=wp.transform((i * 0.1, 0.3, 0.0), wp.quat_identity()), mass=0.1, label=f"ball_{i}"
            )
            builder.add_shape_sphere(body, radius=0.05)
        sim.reset()
        backend = manager.backend
        manager.register_post_solver_substep_callback(lambda contacts, *_: contacts.rigid_contact_count.zero_())
        outputs = manager.get_solver_observables()
        assert outputs.kinds == {SolverBase.ObservableKind.BODY_QDD}
        assert manager.get_solver_observables() is outputs
        backend.add_contact_sensor(body_names_expr="ball_.*")
        manager.release_solver_observables(owner)
        assert manager.get_solver_observables() is None
        assert backend.solver_observables is None

        with caplog.at_level(logging.WARNING, logger="isaaclab_newton.physics.monitors"):
            if replay:
                graph = manager.capture(lambda: sim.step(visualize=False))
                assert sim.get_physics_step_count() == 0  # Recording does not advance time or inspect device data.
                assert not any("nconmax" in record.getMessage() for record in caplog.records)
                wp.capture_launch(graph)
                sim.after_replay(1)
            else:
                sim.step(visualize=False)
            assert any("nconmax" in record.getMessage() for record in caplog.records)

        # Newton correctly publishes the final native substep; Isaac Lab must retain the earlier failure.
        assert not int(backend.step_observables.overflow.numpy()[-1]) & int(SolverMuJoCo.OverflowBits.SOLVER_NCONMAX)
        assert sim.get_physics_step_count() == 1


def test_collision_cfg_is_rejected_when_the_solver_does_not_use_the_collision_pipeline():
    cfg = NewtonCfg(solver_cfg=MJWarpSolverCfg(use_mujoco_contacts=True), collision_cfg=NewtonCollisionPipelineCfg())
    builder = create_builder(cfg)
    builder.add_shape_sphere(builder.add_body(), radius=0.1)
    backend = NewtonBackend(NewtonBackendCfg(physics_cfg=cfg, device="cpu"), builder, dt=0.01)

    with pytest.raises(ValueError, match="collision_cfg cannot be set"):
        backend.init_solver()


@pytest.mark.parametrize(
    "substep_consumer", [None, "contact_f", "body_qdd"], ids=["sensor_only", "contact_f", "body_qdd"]
)
def test_late_contact_sensor_registration_allocates_observables_and_invalidates_capture(substep_consumer):
    """A new sensor must be included in the next captured step without reallocating existing contacts."""
    allocated = []
    contacts = SimpleNamespace(rigid_contact_max=2)
    builder = newton.ModelBuilder()
    for label in ("foot", "hand"):
        builder.add_shape_sphere(builder.add_body(label=label), radius=0.1)

    def allocate(kinds, *, contacts):
        allocated.append((kinds, contacts))
        return SimpleNamespace(kinds=kinds)

    solver = SimpleNamespace(observables=allocate)
    existing = SimpleNamespace(kinds=frozenset({substep_consumer})) if substep_consumer else None
    if substep_consumer == "body_qdd":
        existing.body_qdd = wp.zeros(1, dtype=wp.spatial_vector, device="cpu")
    backend = backend_stub(
        cfg=NewtonCfg(solver_cfg=MJWarpSolverCfg()),
        model=builder.finalize(device="cpu"),
        solver=solver,
        contacts=contacts,
        solver_observables=existing,
        step_observables=existing,
        graphs={"simulate": object()},
    )
    backend.add_contact_sensor(body_names_expr="foot")

    expected_kinds = SensorContact.solver_observable_kinds | (existing.kinds if existing is not None else set())
    assert allocated == ([] if substep_consumer == "contact_f" else [(expected_kinds, contacts)])
    assert backend.contact_observables is not None
    assert backend.solver_observables is existing
    if substep_consumer == "contact_f":
        assert backend.contact_observables is existing
    elif substep_consumer == "body_qdd":
        assert backend.contact_observables.body_qdd is existing.body_qdd
    assert backend.graphs == {}
    backend.graphs = {"simulate": object()}
    backend.add_contact_sensor(body_names_expr="hand")
    assert backend.graphs == {}
    assert len(allocated) == int(substep_consumer != "contact_f")


@pytest.mark.parametrize("solver_cfg", [FeatherstoneSolverCfg(), MPMSolverCfg()], ids=["featherstone", "mpm"])
def test_contact_sensor_requires_solver_contact_force_observables(solver_cfg):
    backend = backend_stub(cfg=NewtonCfg(solver_cfg=solver_cfg), model=object())

    with pytest.raises(NotImplementedError, match="CONTACT_F observables"):
        backend.add_contact_sensor(body_names_expr="foot")


# ----- The step ----------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("decimation", "graphable", "substep_consumer"),
    [(1, True, False), (2, True, False), (2, False, False), (2, True, True)],
    ids=["physics_only", "captured_actuators", "eager_actuators", "shared_contact_f"],
)
def test_solver_observables_reach_contact_sensors_once_per_step(decimation, graphable, substep_consumer):
    events = []
    backend = _recording_backend(events, num_substeps=2)
    backend.contacts = object()
    backend.contact_observables = object()
    backend.contact_sensors["foot"] = SimpleNamespace(
        update=lambda state, contacts, *, observables: events.append(("sensor", contacts, observables))
    )
    if substep_consumer:
        backend.solver_observables = backend.step_observables = backend.contact_observables
        backend.post_solver_substep_callbacks.append(
            lambda contacts, outputs, state, dt: events.append(("substep", outputs, state.name))
        )
    if decimation > 1:
        backend.actuators_active = True
        backend.actuators = SimpleNamespace(is_all_graphable=graphable, step=lambda *args, **kwargs: None)
        backend.set_decimation(decimation)

    backend.step()

    assert events.count(("observables", backend.contact_observables)) == (4 if substep_consumer else 1)
    assert events.count(("sensor", backend.contacts, backend.contact_observables)) == 1
    if substep_consumer:
        assert events.count(("substep", backend.contact_observables, "state_0")) == 4
        for index, event in enumerate(events):
            if event[0] == "substep":
                assert events[index - 1] == ("observables", backend.contact_observables)
                assert events[index + 1] == ("clear", "state_0")


@pytest.mark.parametrize("single_state", [True, False], ids=["single_state", "double_state"])
def test_state_forces_apply_before_every_substep_and_the_step_ends_in_state_0(single_state):
    events = []
    backend = _recording_backend(events, single_state=single_state, num_substeps=2)
    backend.state_force_callbacks.append(lambda state: events.append(("force", state.name)))

    backend.step()

    if single_state:
        substeps = [("force", "state_0"), ("step", "state_0", "state_0"), ("clear", "state_0")] * 2
    else:
        substeps = [
            ("force", "state_0"),
            ("step", "state_0", "state_1"),
            ("clear", "state_1"),
            ("force", "state_1"),
            ("step", "state_1", "state_0"),
            ("clear", "state_0"),
        ]
    assert events == [("pre_step", "state_0"), *substeps, ("post_step", "state_0")]


@pytest.mark.parametrize("graphable", [True, False], ids=["captured_actuators", "eager_actuators"])
def test_decimation_loop_runs_actuator_callbacks_per_physics_step_and_post_step_callbacks_once(graphable):
    """Capture-safe and eager actuators run the same order: pre-actuator, actuators, post-actuator, substeps."""
    events = []
    backend = _recording_backend(events, single_state=False)
    backend.pre_actuator_callbacks.append(lambda: events.append(("pre_actuator",)))
    backend.post_actuator_callbacks.append(lambda: events.append(("post_actuator",)))
    backend.post_step_callbacks.append(lambda: events.append(("post_physics_step",)))
    backend.actuators = SimpleNamespace(
        is_all_graphable=graphable, step=lambda *args, **kwargs: events.append(("act",))
    )
    backend.actuators_active = True
    backend.set_decimation(2)

    backend.step()

    physics_step = [
        ("pre_step", "state_0"),
        ("pre_actuator",),
        ("act",),
        ("post_actuator",),
        ("step", "state_0", "state_1"),
        ("assign", "state_0", "state_1"),
        ("clear", "state_0"),
        ("post_step", "state_0"),
    ]
    assert events == physics_step * 2 + [("post_physics_step",)]


@pytest.mark.parametrize(
    ("collision_decimation", "horizons"),
    [(0, [8]), (2, [2, 2, 2, 2]), (7, [7, 1])],
    ids=["disabled", "every_2nd", "only_7th"],
)
def test_collision_decimation_recollides_between_substeps_except_after_the_last(collision_decimation, horizons):
    events = []
    backend = _recording_backend(events, num_substeps=8, collision_decimation=collision_decimation)
    backend.collision_pipeline = SimpleNamespace(collide=lambda state, contacts, *, dt: events.append(("collide", dt)))
    backend.contacts = object()

    backend.step()

    assert [event[1] for event in events if event[0] == "collide"] == [
        horizon * backend.solver_dt for horizon in horizons
    ]


@pytest.mark.parametrize(
    ("setup", "num_substeps", "single_state", "supported", "expected_flags"),
    [
        (
            "clean",
            3,
            True,
            True,
            [(StateFlags.ALL, StateFlags.NONE), (StateFlags.NONE, StateFlags.NONE), (StateFlags.NONE, StateFlags.ALL)],
        ),
        (
            "monitor_only",
            3,
            True,
            True,
            [(StateFlags.ALL, StateFlags.NONE), (StateFlags.NONE, StateFlags.NONE), (StateFlags.NONE, StateFlags.ALL)],
        ),
        ("state_monitor", 3, True, True, []),
        ("state_force_cb", 3, True, True, []),
        ("post_substep_cb", 3, True, True, []),
        ("collision_pipeline", 3, True, True, []),
        ("qacc_smooth_step_obs", 3, True, True, []),
        ("qacc_smooth_contact_obs", 3, True, True, []),
        (
            "body_qdd_obs",
            3,
            True,
            True,
            [(StateFlags.ALL, StateFlags.NONE), (StateFlags.NONE, StateFlags.NONE), (StateFlags.NONE, StateFlags.ALL)],
        ),
        ("clean", 1, True, True, []),
        ("clean", 3, True, False, []),
        ("clean", 3, False, True, []),
    ],
    ids=[
        "clean",
        "monitor_only",
        "state_monitor",
        "state_force_cb",
        "post_substep_cb",
        "collision_pipeline",
        "qacc_smooth_step_obs",
        "qacc_smooth_contact_obs",
        "body_qdd_obs",
        "single_substep",
        "unsupported_solver",
        "double_state",
    ],
)
def test_substep_state_flags_skip_inner_sync_only_when_safe(
    setup, num_substeps, single_state, supported, expected_flags
):
    events = []
    backend = _recording_backend(
        events,
        single_state=single_state,
        num_substeps=num_substeps,
        supports_substep_state_flags=supported,
    )
    backend.solver.ObservableKind = SimpleNamespace(QACC_SMOOTH="qacc_smooth", BODY_QDD="body_qdd")
    if setup in ("monitor_only", "state_monitor"):
        monitor = SimpleNamespace(
            sample=lambda contacts, obs, state, dt: events.append(("monitor", state.name)),
            supports_unsynced_substep_state=setup == "monitor_only",
        )
        backend.monitors.append(monitor)
        backend.post_solver_substep_callbacks.append(monitor.sample)
    elif setup == "state_force_cb":
        backend.state_force_callbacks.append(lambda state: events.append(("force", state.name)))
    elif setup == "post_substep_cb":
        backend.post_solver_substep_callbacks.append(
            lambda contacts, obs, state, dt: events.append(("substep_cb", state.name))
        )
    elif setup == "collision_pipeline":
        backend.collision_pipeline = SimpleNamespace(collide=lambda state, contacts, *, dt: None)
        backend.contacts = object()
    elif setup == "qacc_smooth_step_obs":
        backend.step_observables = SimpleNamespace(is_requested=lambda kind: kind == "qacc_smooth")
    elif setup == "qacc_smooth_contact_obs":
        backend.contact_observables = SimpleNamespace(is_requested=lambda kind: kind == "qacc_smooth")
    elif setup == "body_qdd_obs":
        backend.step_observables = SimpleNamespace(is_requested=lambda kind: kind == "body_qdd")

    backend.step()

    recorded = [(e[1], e[2]) for e in events if e[0] == "state_flags"]
    assert recorded == expected_flags
    if setup == "monitor_only":
        assert events.count(("monitor", "state_0")) == num_substeps
    clears = [e for e in events if e[0] == "clear"]
    assert len(clears) == (1 if expected_flags else num_substeps)


def test_substep_state_flags_do_not_skip_local_wrenches():
    events = []
    backend = _recording_backend(events, num_substeps=3, supports_substep_state_flags=True)
    backend.solver.ObservableKind = SimpleNamespace(QACC_SMOOTH="qacc_smooth", BODY_QDD="body_qdd")
    assert backend._can_skip_inner_substep_sync(None)
    backend.local_wrenches = SimpleNamespace(body_f=object())
    assert not backend._can_skip_inner_substep_sync(None)


def test_substep_state_flags_repeat_per_decimation_step():
    events = []
    backend = _recording_backend(events, num_substeps=2, supports_substep_state_flags=True)
    backend.actuators = SimpleNamespace(is_all_graphable=True, step=lambda *args, **kwargs: None)
    backend.actuators_active = True
    backend.set_decimation(2)

    backend.step()

    recorded = [(e[1], e[2]) for e in events if e[0] == "state_flags"]
    assert recorded == [(StateFlags.ALL, StateFlags.NONE), (StateFlags.NONE, StateFlags.ALL)] * 2
    assert events.count(("clear", "state_0")) == 2


def test_mjwarp_solver_supports_substep_state_flags_and_forwards_flags():
    recorded = []

    def native_step_with_flags(
        state_in, state_out, control, contacts, dt, *, observables=None, state_in_flags=None, state_out_flags=None
    ):
        recorded.append((state_in_flags, state_out_flags, observables))

    def native_step_without_flags(state_in, state_out, control, contacts, dt, *, observables=None):
        recorded.append((None, None, observables))

    def make_solver(cfg, step_fn):
        solver = object.__new__(MJWarpSolver)
        solver.cfg = cfg
        solver.native = SimpleNamespace(collision_pipeline=None, step=step_fn)
        return solver

    gpu_solver = make_solver(MJWarpSolverCfg(use_mujoco_contacts=True, use_mujoco_cpu=False), native_step_with_flags)
    assert gpu_solver.supports_substep_state_flags() is True
    gpu_solver.step(
        object(),
        object(),
        object(),
        None,
        0.002,
        state_in_flags=StateFlags.ALL,
        state_out_flags=StateFlags.NONE,
    )
    assert recorded == [(StateFlags.ALL, StateFlags.NONE, None)]

    cpu_solver = make_solver(MJWarpSolverCfg(use_mujoco_contacts=True, use_mujoco_cpu=True), native_step_with_flags)
    assert cpu_solver.supports_substep_state_flags() is False

    no_mjc_contacts = make_solver(
        MJWarpSolverCfg(use_mujoco_contacts=False, use_mujoco_cpu=False), native_step_with_flags
    )
    assert no_mjc_contacts.supports_substep_state_flags() is False

    legacy_solver = make_solver(
        MJWarpSolverCfg(use_mujoco_contacts=True, use_mujoco_cpu=False), native_step_without_flags
    )
    assert legacy_solver.supports_substep_state_flags() is False
    recorded.clear()
    legacy_solver.step(object(), object(), object(), None, 0.002)
    assert recorded == [(None, None, None)]


def test_substep_monitors_keep_their_order_after_earlier_post_solve_callbacks():
    events = []
    backend = _recording_backend(events, num_substeps=2, supports_substep_state_flags=True)
    backend.post_solver_substep_callbacks.append(
        lambda contacts, obs, state, dt: events.append(("substep_cb", state.name))
    )
    monitor = SimpleNamespace(
        sample=lambda contacts, obs, state, dt: events.append(("monitor", state.name)),
        supports_unsynced_substep_state=True,
    )
    backend.monitors.append(monitor)
    # Solver initialization appends monitors after callbacks registered before it.
    backend.post_solver_substep_callbacks.append(monitor.sample)

    backend.step()

    order = [e[0] for e in events if e[0] in ("substep_cb", "monitor")]
    assert order == ["substep_cb", "monitor"] * 2
    assert not [e for e in events if e[0] == "state_flags"]


def test_mjwarp_solver_subclass_overriding_step_must_opt_in_to_state_flags():
    def native_step(
        state_in, state_out, control, contacts, dt, *, observables=None, state_in_flags=None, state_out_flags=None
    ):
        pass

    class LegacyStepSolver(MJWarpSolver):
        def step(self, state_in, state_out, control, contacts, dt, *, observables=None):
            self.native.step(state_in, state_out, control, contacts, dt, observables=observables)

    class OptInStepSolver(LegacyStepSolver):
        def supports_substep_state_flags(self):
            return super().supports_substep_state_flags()

    def make_solver(cls):
        solver = object.__new__(cls)
        solver.cfg = MJWarpSolverCfg(use_mujoco_contacts=True, use_mujoco_cpu=False)
        solver.native = SimpleNamespace(collision_pipeline=None, step=native_step)
        return solver

    assert make_solver(MJWarpSolver).supports_substep_state_flags() is True
    assert make_solver(LegacyStepSolver).supports_substep_state_flags() is False
    assert make_solver(OptInStepSolver).supports_substep_state_flags() is True


def test_mjwarp_solver_qacc_smooth_requests_keep_inner_substep_sync():
    solver = object.__new__(MJWarpSolver)
    qacc = SimpleNamespace(is_requested=lambda kind: kind == "qacc_smooth")
    other = SimpleNamespace(is_requested=lambda kind: kind == SolverMuJoCo.ObservableKind.OVERFLOW)
    assert solver.substep_state_flags_support_observables(None, other) is True
    assert solver.substep_state_flags_support_observables(other, qacc) is False


def _force_backend(events, staged, *, supports):
    backend = _recording_backend(events, num_substeps=3, supports_substep_state_flags=supports)
    backend.state_0.body_f = wp.zeros(2, dtype=wp.spatial_vector, device="cpu")
    backend.staged_body_f = wp.array(staged, dtype=wp.spatial_vector, device="cpu")
    return backend


def test_skipped_inner_sync_restores_staged_body_forces_on_the_first_substep_only():
    staged = [[1.0, 0.0, 0.0, 0.0, 0.0, 0.0], [0.0, 2.0, 0.0, 0.0, 0.0, 0.0]]
    seen = {}
    for supports in (False, True):
        events = []
        backend = _force_backend(events, staged, supports=supports)
        copies = []
        original = backend.solver_ops.step

        def step(state_in, state_out, *args, _copies=copies, _original=original, **kwargs):
            _copies.append(state_in.body_f.numpy().copy())
            return _original(state_in, state_out, *args, **kwargs)

        backend.solver_ops.step = step
        backend.state_0.body_f.assign(wp.array(staged, dtype=wp.spatial_vector, device="cpu"))
        for _ in range(2):
            backend.step()
        seen[supports] = copies
        flags = [e for e in events if e[0] == "state_flags"]
        assert len(flags) == (6 if supports else 0)

    assert len(seen[True]) == len(seen[False]) == 6
    for skipped, full in zip(seen[True], seen[False], strict=True):
        np.testing.assert_array_equal(skipped, full)
        np.testing.assert_array_equal(skipped, np.array(staged, dtype=np.float32))


@pytest.mark.parametrize(
    ("use_mujoco_cpu", "use_mujoco_contacts"),
    [(True, True), (False, False)],
    ids=["cpu", "external_contacts"],
)
def test_mjwarp_capability_exclusions_omit_state_flags_when_the_backend_steps(use_mujoco_cpu, use_mujoco_contacts):
    events = []
    backend = _recording_backend(events, num_substeps=3, supports_substep_state_flags=True)

    def native_step(
        state_in, state_out, control, contacts, dt, *, observables=None, state_in_flags=None, state_out_flags=None
    ):
        pass

    solver = object.__new__(MJWarpSolver)
    solver.cfg = MJWarpSolverCfg(use_mujoco_contacts=use_mujoco_contacts, use_mujoco_cpu=use_mujoco_cpu)
    solver.native = SimpleNamespace(collision_pipeline=None, step=native_step)
    backend.solver_ops.supports_substep_state_flags = solver.supports_substep_state_flags

    backend.step()

    assert not [e for e in events if e[0] == "state_flags"]
    assert events.count(("clear", "state_0")) == 3


def test_model_changes_notify_the_solver_once_per_step_and_warn_once_when_ignored(caplog):
    events = []
    ignored = ModelFlags.BODY_INERTIAL_PROPERTIES
    backend = _recording_backend(events, ignored_model_changes={ignored: "Ignored model change"})

    # Construction incorporates setup edits; edits made by solver-init consumers still need notification.
    backend.model_changes.add(ignored)
    backend.solver_init_callbacks.append(lambda: backend.model_changes.add(ModelFlags.JOINT_PROPERTIES))
    backend.init_solver()
    backend.step()
    assert [event for event in events if event[0] == "notify"] == [("notify", ModelFlags.JOINT_PROPERTIES)]
    events.clear()

    with caplog.at_level(logging.WARNING, logger=newton_backend.__name__):
        for flag in (ignored, ModelFlags.JOINT_DOF_PROPERTIES, ignored):
            backend.model_changes.add(flag)
        backend.step()
        backend.step()
        backend.model_changes.add(ignored)
        backend.step()

    notifications = [event for event in events if event[0] == "notify"]
    assert notifications == [("notify", ignored | ModelFlags.JOINT_DOF_PROPERTIES), ("notify", ignored)]
    assert [record.message for record in caplog.records].count("Ignored model change") == 1


@pytest.mark.parametrize("supported", [True, False])
def test_step_runs_eagerly_once_then_replays_a_graph_only_when_the_solver_supports_capture(monkeypatch, supported):
    events, replays = [], []
    monkeypatch.setattr(newton_backend, "capture_graph", lambda device, segment: segment)
    monkeypatch.setattr(wp, "capture_launch", lambda segment: (replays.append(segment), segment()))
    backend = _recording_backend(events, device="cuda:0", captures=supported)

    for _ in range(2):
        backend.step()

    assert len(replays) == int(supported)
    assert events.count(("step", "state_0", "state_0")) == 2


@pytest.mark.parametrize("device", test_devices(DeviceScope.CUDA))
def test_graph_capture_allows_concurrent_legacy_stream_copy(device: str) -> None:
    """A render/UI copy must not invalidate physics capture on the same GPU."""
    source = wp.full(4, 7.0, device=device)
    result = wp.zeros(4, device=device)
    image = torch.full((4,), 23.0, device=device)
    copied = torch.zeros_like(image)
    # Setup is complete before capture. No allocations or implicit dependency
    # on captured physics work are needed by the independent image consumer.
    wp.synchronize_device(device)
    torch.cuda.synchronize(device)
    entered = threading.Event()
    finished = threading.Event()
    errors = []

    def copy_image() -> None:
        try:
            assert entered.wait(5), "capture did not start"
            with torch.cuda.device(device), torch.cuda.stream(torch.cuda.default_stream(device)):
                copied.copy_(image)
                torch.cuda.default_stream(device).synchronize()
        except BaseException as error:
            errors.append(error)
        finally:
            finished.set()

    def record_physics() -> None:
        wp.copy(result, source)
        entered.set()
        assert finished.wait(5), "concurrent image copy did not complete"

    worker = threading.Thread(target=copy_image)
    worker.start()
    try:
        graph = newton_backend.capture_graph(device, record_physics)
    finally:
        entered.set()
        worker.join(5)
        assert not errors, errors
    assert not worker.is_alive()
    np.testing.assert_array_equal(result.numpy(), [0.0] * 4)  # Recording did not advance physics.
    wp.capture_launch(graph)
    np.testing.assert_array_equal(result.numpy(), [7.0] * 4)
    np.testing.assert_array_equal(copied.cpu().numpy(), [23.0] * 4)


@pytest.mark.parametrize("device", test_devices(DeviceScope.CUDA))
def test_graph_capture_records_torch_work_on_the_warp_stream(device: str) -> None:
    """Torch work that the caller runs on Warp's current stream is recorded with the Warp work."""
    values = torch.zeros(4, device=device)
    wp.synchronize_device(device)
    with torch.cuda.stream(wp.stream_to_torch(wp.get_stream(device))):
        graph = newton_backend.capture_graph(device, lambda: values.add_(1.0))
    torch.cuda.synchronize(device)
    np.testing.assert_array_equal(values.cpu().numpy(), [0.0] * 4)  # Recording ran nothing.
    wp.capture_launch(graph)
    wp.synchronize_device(device)
    np.testing.assert_array_equal(values.cpu().numpy(), [1.0] * 4)


# ----- Reset masks -------------------------------------------------------------------------


def test_forward_resolves_flagged_worlds_once_and_not_while_an_outer_graph_records_the_read():
    """Reading published state resolves pending FK once; a raw read during capture leaves it pending."""
    resets, fks = [], []

    class RecordingSolver(NewtonSolver):
        def build(self, model, mode, env_template):
            return object()

        def reset(self, state, worlds):
            resets.append(worlds.numpy().tolist())

        def eval_fk(self, state, worlds, articulations):
            fks.append((worlds.numpy().tolist(), articulations.numpy().tolist()))

    manager = NewtonManager(NewtonCfg(solver_cfg=NewtonSolverCfg(class_type=RecordingSolver)))
    manager._device = "cpu"
    world_mask = wp.array([False, True], dtype=wp.bool, device="cpu")
    fk_mask = wp.array([True, False], dtype=wp.bool, device="cpu")
    manager.backend = backend_stub(
        cfg=manager._cfg,
        state_0=object(),
        solver=object(),
        solver_ops=RecordingSolver(manager._cfg.solver_cfg, None, wp.DeterministicMode.NOT_GUARANTEED),
        device=wp.get_device("cpu"),
        world_mask=world_mask,
        fk_mask=fk_mask,
        kinematics_dirty=True,
        transforms_may_change_on_graph_replay=False,
        model_changes=set(),
        timestamp=0,
    )
    scene_data = NewtonSceneDataBackend(manager)

    with wp.ScopedCapture(device="cpu"):
        assert scene_data.state is manager.backend.state_0
    assert fks == resets == []
    assert scene_data.state is scene_data.state is manager.backend.state_0

    assert fks == [([False, True], [True, False])]
    assert resets == [[False, True]]
    assert not world_mask.numpy().any() and not fk_mask.numpy().any()


@pytest.mark.parametrize("articulation_mask", [None, [False, True]], ids=["all_articulations", "masked"])
def test_manager_flags_the_masked_worlds_and_articulations(articulation_mask):
    """Masks select worlds and view-local articulations; a consumed mask is cleared and a caller mask is kept."""
    manager = NewtonManager(NewtonCfg())
    manager.backend = backend_stub(
        device=wp.get_device("cpu"),
        model=SimpleNamespace(
            world_count=3, articulation_world=wp.array([0, 0, 1, 1, 2, 2], dtype=wp.int32, device="cpu")
        ),
        world_mask=wp.zeros(4, dtype=wp.bool, device="cpu"),
        fk_mask=wp.zeros(6, dtype=wp.bool, device="cpu"),
        kinematics_dirty=False,
        transforms_may_change_on_graph_replay=False,
    )
    articulation_ids = wp.array([[0, 1], [2, 3], [4, 5]], dtype=wp.int32, device="cpu")
    env_mask = wp.array([True, False, True], dtype=wp.bool, device="cpu")
    if articulation_mask is not None:
        articulation_mask = wp.array(articulation_mask, dtype=wp.bool, device="cpu")

    manager.invalidate_fk(env_mask, articulation_ids, articulation_mask=articulation_mask, consume_mask=True)

    assert manager.backend.world_mask.numpy().tolist() == [True, False, True, False]
    if articulation_mask is None:
        assert manager.backend.fk_mask.numpy().tolist() == [True, True, False, False, True, True]
    else:
        assert manager.backend.fk_mask.numpy().tolist() == [False, True, False, False, False, True]
    assert not env_mask.numpy().any()

    manager.backend.world_mask.zero_()
    body_mask = wp.array([False, True, False], dtype=wp.bool, device="cpu")
    manager.invalidate_body_state(body_mask)

    assert manager.backend.world_mask.numpy().tolist() == [False, True, False, False]
    assert body_mask.numpy().tolist() == [False, True, False]
    assert manager.backend.kinematics_dirty


def test_fk_flags_the_worlds_of_reordered_view_rows_and_never_resets_the_global_world():
    """View rows map to their articulations' worlds; a global articulation gets FK without a global-world reset."""
    cfg = NewtonCfg(solver_cfg=XPBDSolverCfg(), use_cuda_graph=False)
    builder = create_builder(cfg)
    for world in range(3):
        builder.begin_world()
        for index in range(2 if world < 2 else 1):
            label = f"world_{world}_{index}"
            link = builder.add_link(mass=1.0, inertia=wp.diag(wp.vec3(0.1)), label=label)
            builder.add_articulation([builder.add_joint_revolute(-1, link)], label=label)
        builder.end_world()
    link = builder.add_link(mass=1.0, inertia=wp.diag(wp.vec3(0.1)), label="global")
    builder.add_articulation([builder.add_joint_revolute(-1, link)], label="global")
    backend = NewtonBackend(NewtonBackendCfg(physics_cfg=cfg, device="cpu"), builder, dt=0.01)
    backend.init_solver()
    initial = backend.state_0.body_q.numpy().copy()
    backend.state_0.joint_q.fill_(0.5)
    view_rows = (("world_2_0", "global"), ("world_0_0", "world_0_1"), ("world_1_0", "world_1_1"))
    labels = backend.model.articulation_label
    articulation_ids = wp.array(
        [[labels.index(label) for label in row] for row in view_rows], dtype=wp.int32, device="cpu"
    )

    backend.invalidate_fk(wp.array([True, False, True], dtype=wp.bool, device="cpu"), articulation_ids)

    assert backend.world_mask.numpy().tolist() == [False, True, True, False]
    backend.forward()
    changed = np.any(backend.state_0.body_q.numpy() != initial, axis=1)
    expected = {"world_1_0", "world_1_1", "world_2_0", "global"}
    assert changed.tolist() == [label in expected for label in backend.model.body_label]
    assert not backend.world_mask.numpy().any() and not backend.fk_mask.numpy().any()


# ----- Independent backends ----------------------------------------------------------------


def _pendulums(physics_cfg: NewtonCfg, decimation: int, device: str, *, captured=False) -> NewtonBackend:
    """A backend of four pendulum worlds, released from a different angle each, advancing ``decimation`` steps."""
    builder = create_builder(physics_cfg)
    for world in range(4):
        builder.begin_world()
        link = builder.add_link(mass=1.0, inertia=wp.diag(wp.vec3(0.01)))
        joint = builder.add_joint_revolute(
            -1,
            link,
            axis=(0.0, 1.0, 0.0),
            parent_xform=wp.transform(wp.vec3(0.0, 0.0, 2.0), wp.quat_identity()),
            child_xform=wp.transform(wp.vec3(0.0, 0.0, 0.5), wp.quat_identity()),
        )
        builder.joint_q[-1] = 0.2 + 0.2 * world
        builder.add_articulation([joint])
        builder.end_world()
    physics_cfg.solver_cfg.class_type.prepare_builder(physics_cfg.solver_cfg, builder)
    backend = NewtonBackend(NewtonBackendCfg(physics_cfg=physics_cfg, device=device), builder, dt=0.01)
    backend.init_solver()
    if not captured:
        backend.capture = None
    # Without Newton actuators, an active actuator path lets one step run the whole decimation loop.
    backend.actuators_active = True
    backend.set_decimation(decimation)
    return backend


def _two_solver_configs() -> list[tuple[NewtonCfg, int]]:
    return [
        (NewtonCfg(solver_cfg=MJWarpSolverCfg(use_mujoco_contacts=True), num_substeps=2), 3),
        (NewtonCfg(solver_cfg=FeatherstoneSolverCfg(), num_substeps=4), 2),
    ]


@pytest.mark.parametrize(
    ("device", "execution"),
    [
        (device, execution)
        for device in test_devices()
        for execution in ("eager", "backend_capture", "outer_capture")
        # The capture cases already step their CPU reference backends eagerly.
        if execution != "eager" or device != "cpu"
    ],
)
def test_backends_with_different_solvers_step_side_by_side(device, execution):
    """Each backend advances only its own model and matches a backend stepped alone.

    An outer capture records each backend's step without running it, and the backend releases the graph that it
    captured of its own step before. On the CPU, both captures use Warp's CPU graph capture.
    """
    captured = execution != "eager"
    pair = [_pendulums(cfg, decimation, device, captured=captured) for cfg, decimation in _two_solver_configs()]
    alone = [_pendulums(cfg, decimation, device) for cfg, decimation in _two_solver_configs()]
    if execution == "outer_capture":
        for backend, reference in zip(pair, alone, strict=True):
            backend.step()
            reference.step()
            assert backend.graphs
    start = [backend.state_0.joint_q.numpy().copy() for backend in pair]
    steps = [backend.step for backend in pair]
    if execution == "outer_capture":
        steps = [P(wp.capture_launch, newton_backend.capture_graph(device, backend.step)) for backend in pair]
        for backend, initial in zip(pair, start, strict=True):
            np.testing.assert_array_equal(backend.state_0.joint_q.numpy(), initial)

    for _ in range(5):
        steps[0]()
    np.testing.assert_array_equal(pair[1].state_0.joint_q.numpy(), start[1])
    for _ in range(5):
        steps[1]()
        alone[0].step()
        alone[1].step()

    for backend, reference, initial in zip(pair, alone, start, strict=True):
        assert bool(backend.graphs) is (execution == "backend_capture")
        assert np.all(np.abs(backend.state_0.joint_q.numpy() - initial) > 1e-3)
        np.testing.assert_allclose(backend.state_0.joint_q.numpy(), reference.state_0.joint_q.numpy(), atol=1e-5)

    # Mask selections accumulate in one backend and recompute only those worlds' body state.
    body_q = [backend.state_0.body_q.numpy().copy() for backend in pair]
    pair[0].state_0.joint_q.zero_()
    articulation_ids = wp.array(np.arange(4, dtype=np.int32).reshape(4, 1), dtype=wp.int32, device=device)
    env_mask = wp.array([True, False, False, False], dtype=wp.bool, device=device)
    pair[0].invalidate_fk(env_mask, articulation_ids, consume_mask=True)
    assert not env_mask.numpy().any()
    pair[0].invalidate_fk(wp.array([False, False, True, False], dtype=wp.bool, device=device), articulation_ids)
    assert not pair[1].world_mask.numpy().any()
    for backend in pair:
        backend.forward()
    assert np.any(pair[0].state_0.body_q.numpy() != body_q[0], axis=1).tolist() == [True, False, True, False]
    np.testing.assert_array_equal(pair[1].state_0.body_q.numpy(), body_q[1])


# ----- Queries -----------------------------------------------------------------------------


@pytest.mark.parametrize("cloth", [False, True])
@pytest.mark.parametrize("device", test_devices())
def test_queries_share_one_bvh_refit_per_publication(monkeypatch, cloth, device):
    """Two renders of one publication refit once; new transforms or geometry refit again."""
    sim = object.__new__(SimulationContext)
    sim._backend_registry = []
    monkeypatch.setattr(SimulationContext, "from_stage", lambda stage=None: sim)
    cfg = NewtonBackendCfg(physics_cfg=object(), device=device)
    builder = sim.get_or_create_backend(NewtonBuilderCfg(physics_cfg=cfg.physics_cfg))
    builder.add_shape_sphere(builder.add_body(label="/Object"))
    for position in ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)):
        builder.add_particle(pos=wp.vec3(position), vel=wp.vec3(), mass=1.0)
    if cloth:
        builder.add_triangle(0, 1, 2)
    backend = sim.get_or_create_backend(cfg)
    backend.geometry_offsets = {"/Cloth": 0}
    transforms, points = SceneDataFormat.Transform(), SceneDataFormat.Points()
    transforms.transforms = wp.array([wp.transform_identity()], dtype=wp.transform, device=device)
    points.points = wp.array(np.tile([1.0, 2.0, 3.0], (3, 1)), dtype=wp.vec3, device=device)
    publication = SimpleNamespace(
        transforms=transforms,
        transform_paths=["/Object"],
        transforms_timestamp=0,
        geometry_timestamp=0,
        get_transforms=lambda output_format: transforms,
        get_geometry_batches=lambda output_format: [(points, {"/Cloth": (0, 3)})],
    )
    provider = SceneDataProvider(publication)
    renderer = object.__new__(NewtonWarpRenderer)
    renderer.backend = backend
    renderer._scene_data_provider = provider
    renderer._transform_mapping = provider.create_mapping(list(backend.model.body_label))
    # Triangle rendering performs host work and must stay eager even when capture is enabled.
    renderer.cfg = SimpleNamespace(use_cuda_graph=cloth)
    refits, observed = [], []
    refit = backend.model.bvh_refit_shapes
    monkeypatch.setattr(backend.model, "bvh_refit_shapes", lambda state: (refits.append(state), refit(state)))

    rendered_cameras = []

    def read(data):
        rendered_cameras.append(data)
        assert backend.state_0.body_q is transforms.transforms
        np.testing.assert_array_equal(backend.state_0.particle_q.numpy(), points.points.numpy())
        observed.append(backend.state_0.body_q.numpy().copy())

    monkeypatch.setattr(renderer, "_launch_render", read)
    render_data = SimpleNamespace(graph=None)
    other_camera = SimpleNamespace(graph=None)
    renderer._camera_render_data = {"/Render/Camera": render_data, "/Render/Other": other_camera}
    renderer.render("/Render/Camera", "/Render/Other")
    assert len(rendered_cameras) == 2
    assert rendered_cameras[0] is render_data and rendered_cameras[1] is other_camera
    renderer.render("/Render/Camera")
    assert render_data.graph is None
    assert len(refits) == 1
    transforms.transforms = wp.array(
        [wp.transform(wp.vec3(4.0, 5.0, 6.0), wp.quat_identity())], dtype=wp.transform, device=device
    )
    points.points.assign(np.tile(np.asarray([7.0, 8.0, 9.0], dtype=np.float32), (3, 1)))
    publication.transforms_timestamp += 1
    publication.geometry_timestamp += 1
    renderer.render("/Render/Camera")
    assert len(refits) == 2
    np.testing.assert_array_equal(observed[-1][0, :3], [4.0, 5.0, 6.0])
    for expected, attribute in enumerate(("geometry_timestamp", "transforms_timestamp"), start=3):
        setattr(publication, attribute, getattr(publication, attribute) + 1)
        renderer.render("/Render/Camera")
        renderer.render("/Render/Camera")
        assert len(refits) == expected
    backend.close()


@pytest.mark.parametrize("device", test_devices(DeviceScope.CUDA))
def test_bvh_refit_captures_a_model_without_rigid_bodies(device):
    """A particle-only model has no ``body_q``; its refit is still captured and replayed once per publication."""
    builder = newton.ModelBuilder()
    for position in ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)):
        builder.add_particle(pos=wp.vec3(position), vel=wp.vec3(), mass=1.0)
    backend = NewtonBackend(NewtonBackendCfg(physics_cfg=object(), device=device), builder)
    assert backend.state_0.body_q is None

    backend.refit_bvh(1)
    backend.refit_bvh(2)

    assert backend.bvh_refit.data[0] == backend.state_pointers()


# ----- Captured steps in a simulation ------------------------------------------------------


@wp.kernel
def _count_steps(counter: wp.array(dtype=wp.int32)):
    counter[0] += 1


@pytest.mark.parametrize(
    ("solver_cfg", "num_substeps", "decimation"),
    [
        pytest.param(MJWarpSolverCfg(use_mujoco_contacts=True), 1, 2, id="single_state"),
        pytest.param(KaminoPADMMSolverCfg(), 2, 3, id="double_state_substeps_decimation"),
    ],
)
def test_captured_step_holds_staged_forces_and_recaptures_after_decimation_changes(
    solver_cfg, num_substeps, decimation
):
    """The first step runs eagerly, later steps replay; staged forces hold for every substep and callbacks run once."""
    sim_cfg = SimulationCfg(
        dt=0.005,
        device="cuda:0",
        gravity=(0.0, 0.0, -9.81),
        physics=NewtonCfg(solver_cfg=solver_cfg, num_substeps=num_substeps, use_cuda_graph=True),
    )
    with build_simulation_context(sim_cfg=sim_cfg) as sim:
        builder = sim.get_or_create_backend(NewtonBuilderCfg(physics_cfg=sim.cfg.physics))
        builder.add_body(mass=1.0)
        sim.reset()
        manager = sim.backend_manager
        manager.activate_newton_actuator_path()
        counter = wp.zeros(1, dtype=wp.int32, device="cuda:0")
        manager.register_post_step_callback(lambda: wp.launch(_count_steps, 1, inputs=[counter]))
        wrench = wp.array([[0.0, 0.0, 9.81, 0.0, 0.0, 0.0]], dtype=wp.spatial_vector, device="cuda:0")
        for step, count in enumerate((1, 1, decimation, decimation, 1, decimation), start=1):
            manager.set_decimation(count)
            manager.backend.state_0.body_f.assign(wrench)
            sim.step(visualize=False)
            assert manager.backend.graphs
            np.testing.assert_allclose(manager.backend.state_0.joint_qd.numpy(), 0.0, atol=1e-6)
            assert counter.numpy()[0] == step

        substeps = wp.zeros(1, dtype=wp.int32, device="cuda:0")
        manager.register_post_solver_substep_callback(
            lambda contacts, observables, state, dt: wp.launch(_count_steps, 1, inputs=[substeps])
        )
        sim.step(visualize=False)
        assert substeps.numpy()[0] == num_substeps * decimation
        sim.step(visualize=False)
        assert substeps.numpy()[0] == 2 * num_substeps * decimation
        # The force is gone. Gravity acts over the entire captured interval, including every substep.
        np.testing.assert_allclose(manager.backend.state_derivative.body_qd.numpy()[0, 2], -9.81, atol=1e-4)


def test_stateful_actuators_replay_like_eager_steps_across_decimation_changes(monkeypatch):
    """PID and delay history survive replay, recapture, and odd and even decimation."""
    trajectories = []
    for use_graph in (False, True):
        sim_cfg = SimulationCfg(
            dt=0.005,
            device="cuda:0",
            gravity=(0.0, 0.0, 0.0),
            physics=NewtonCfg(
                solver_cfg=MJWarpSolverCfg(use_mujoco_contacts=True), num_substeps=1, use_cuda_graph=use_graph
            ),
        )
        with build_simulation_context(sim_cfg=sim_cfg) as sim:
            builder = sim.get_or_create_backend(NewtonBuilderCfg(physics_cfg=sim.cfg.physics))
            builder.begin_world()
            body = builder.add_link(mass=1.0)
            joint = builder.add_joint_prismatic(parent=-1, child=body, axis=(1.0, 0.0, 0.0))
            builder.add_articulation([joint])
            builder.add_actuator(ActuatorControlPID, index=0, kp=1.0, kd=0.0, ki=0.5, delay_steps=2)
            builder.end_world()
            sim.reset()
            manager = sim.backend_manager
            manager.activate_newton_actuator_path()
            samples = []
            for decimation in (1, 2, 3):
                manager.set_decimation(decimation)
                for target in (1.0, -2.0, 3.0):
                    manager.backend.control.joint_target_q.fill_(target)
                    sim.step(visualize=False)
                    state, control = manager.backend.state_0, manager.backend.control
                    samples.append(
                        np.concatenate((state.joint_q.numpy(), state.joint_qd.numpy(), control.joint_f.numpy()))
                    )
            trajectories.append(np.asarray(samples))
    np.testing.assert_allclose(trajectories[1], trajectories[0], atol=1e-6, rtol=1e-5)


@wp.kernel
def _damp_body(body_qd: wp.array(dtype=wp.spatial_vector), body_f: wp.array(dtype=wp.spatial_vector)):
    # a state-dependent command: it changes between the physics steps of one environment step
    body_f[0] = wp.spatial_vector(0.0, 0.0, -20.0 * body_qd[0][2], 0.0, 0.0, 0.0)


def test_handled_actions_run_before_every_physics_step_like_the_environment_loop():
    """Handled actions run before every physics step of one captured step, also after a hard reset, like the env loop.

    The post-step callbacks still run once per step, after its last physics step.
    """
    decimation, num_steps, velocities = 3, 4, []
    for handled in (True, False):
        sim_cfg = SimulationCfg(dt=0.01, device="cuda:0", physics=NewtonCfg(solver_cfg=MJWarpSolverCfg()))
        with build_simulation_context(sim_cfg=sim_cfg) as sim:
            builder = sim.get_or_create_backend(NewtonBuilderCfg(physics_cfg=sim.cfg.physics))
            builder.add_body(mass=1.0)
            sim.reset()
            manager = sim.backend_manager
            manager.set_decimation(decimation)
            applied = []
            # actions that damp the free body, recorded into the step only when handled
            actions = SimpleNamespace(
                is_graphable=handled,
                apply_action=lambda: (
                    applied.append("action"),
                    wp.launch(_damp_body, 1, inputs=[manager.backend.state_0.body_qd, manager.backend.state_0.body_f]),
                ),
            )
            scene = SimpleNamespace(is_graphable=True, write_data_to_sim=lambda: None)
            assert manager.handle_actions(actions, scene) is handled
            assert manager.handles_decimation() is handled
            for reset in (False, True):
                if reset:
                    sim.reset()
                    assert manager.backend.handles_actions is handled
                # hard resets discard the post-step callbacks
                manager.register_post_step_callback(lambda: applied.append("publish"))
                applied.clear()
                for _ in range(num_steps):
                    for _ in range(1 if handled else decimation):
                        if not handled:
                            actions.apply_action()
                        sim.step(visualize=False)
                # steps that handle actions record the actions once per physics step and then replay them
                if handled:
                    assert applied == (["action"] * decimation + ["publish"]) * 2
                else:
                    assert applied.count("action") == num_steps * decimation
                velocities.append(manager.backend.state_0.body_qd.numpy().copy())
    np.testing.assert_allclose(velocities[:2], velocities[2:], rtol=1e-5, atol=1e-6)
    # damping holds the body well below free-fall speed
    assert velocities[0][0, 2] > -0.5 * 9.81 * num_steps * decimation * 0.01


@pytest.mark.parametrize("device", test_devices(DeviceScope.DEFAULT_CUDA))
def test_solver_fault_detects_private_buffers_and_recovers_only_the_failed_world(device, monkeypatch):
    """Poisoned MuJoCo state is detected even with finite body poses, and masked recovery matches a clean solve."""
    cfg = NewtonCfg(solver_cfg=MJWarpSolverCfg(use_mujoco_contacts=True), num_substeps=1, use_cuda_graph=False)
    backend, reference = (_pendulums(cfg, 1, device) for _ in range(2))
    manager = NewtonManager(cfg)
    manager.backend = backend
    env = SimpleNamespace(
        num_envs=4,
        device=device,
        sim=SimpleNamespace(backend_manager=manager, is_playing=lambda: False),
        max_episode_length_s=2.0,
        extras={},
        reward_values=torch.tensor([1.0, float("nan"), 3.0, 4.0], device=device),
        observation_values=torch.tensor([[float("nan"), 1.0], [7.0, 2.0], [3.0, 4.0], [5.0, 6.0]], device=device),
    )
    env.reward_manager = RewardManager(
        {
            "task": RewardTermCfg(func=lambda env: env.reward_values, weight=1.0),
            "bonus": RewardTermCfg(func=lambda env: 2.0, weight=1.0),
            "solver_fault_reward": RewardTermCfg(
                func="isaaclab_newton.envs.mdp:zero_reward_on_solver_fault", weight=1.0
            ),
        },
        env,
    )
    env.sim.is_playing = lambda: True
    groups = {}
    for name, concatenate in (("policy", True), ("perception", False)):
        group = ObservationGroupCfg(concatenate_terms=concatenate)
        group.values = ObservationTermCfg(
            func=lambda env: env.observation_values, history_length=2, flatten_history_dim=concatenate
        )
        groups[name] = group
    observations = ObservationManager(groups, env)
    events = EventManager(
        {
            "solver_fault_observations": EventTermCfg(
                func="isaaclab_newton.envs.mdp:zero_final_obs_on_solver_fault", mode="reset"
            )
        },
        env,
    )
    observations.compute(update_history=True)
    env.observation_values[1, 0] = float("inf")
    art_ids = wp.array(np.arange(4).reshape(4, 1), dtype=wp.int32, device=device)
    world_mask = wp.array([False, True, False, False], dtype=wp.bool, device=device)
    scans = []
    mark_faults = backend.solver_ops.mark_non_finite_worlds
    monkeypatch.setattr(
        backend.solver_ops,
        "mark_non_finite_worlds",
        lambda state, faults: (scans.append(state), mark_faults(state, faults)),
    )
    events.apply("reset", env_ids=torch.tensor([1], device=device), global_env_step_count=0)
    assert not scans
    for name in ("qpos", "qvel", "qacc", "qfrc_actuator", "qacc_warmstart", "qfrc_applied", "xfrc_applied"):
        values = wp.to_torch(getattr(backend.solver.mjw_data, name))
        scans_before = len(scans)
        backend.step()
        reference.step()
        assert len(scans) == scans_before
        values[1].fill_(float("nan"))
        assert np.isfinite(backend.state_0.body_q.numpy()).all()
        assert solver_fault(env).tolist() == [False, True, False, False]
        torch.testing.assert_close(
            env.reward_manager.compute(dt=0.1), torch.tensor([0.3, 0.0, 0.5, 0.6], device=device)
        )
        # The reset event clears complete terminal rows, including nonzero history.
        for update_history in (True, False):
            result = observations.compute(update_history=update_history)
            env.extras["final_obs"] = result
            events.apply("reset", env_ids=torch.tensor([1], device=device), global_env_step_count=0)
            expected = torch.tensor(
                [[float("nan"), 1.0, float("nan"), 1.0], [0.0] * 4, [3.0, 4.0] * 2, [5.0, 6.0] * 2],
                device=device,
            )
            torch.testing.assert_close(result["policy"], expected, equal_nan=True)
            torch.testing.assert_close(result["perception"]["values"], expected.reshape(4, 2, 2), equal_nan=True)
        assert torch.isinf(env.observation_values[1, 0])
        assert len(scans) == scans_before + 1
        logs = env.reward_manager.reset(torch.tensor([1], device=device))
        assert all(value.item() == 0.0 for value in logs.values())
        # Use the same authored-state and FK boundary as the normal scene reset.
        for target in (backend, reference):
            wp.to_torch(target.state_0.joint_q)[1] = 0.0
            wp.to_torch(target.state_0.joint_qd)[1] = 0.0
            target.invalidate_fk(world_mask, art_ids)
            target.forward()
            target.step()
        assert not backend.get_non_finite_worlds().numpy().any(), name
    for name in ("joint_q", "joint_qd"):
        np.testing.assert_allclose(
            getattr(backend.state_0, name).numpy(), getattr(reference.state_0, name).numpy(), atol=1e-6, rtol=1e-5
        )
    assert not solver_fault(env).any()
    # Masking the output must not erase stored history or hide unrelated nonfinite observations.
    result = observations.compute(update_history=False)
    env.extras["final_obs"] = result
    events.apply("reset", env_ids=torch.tensor([1], device=device), global_env_step_count=0)
    assert torch.isinf(result["policy"][1, 0])
    assert torch.isnan(result["policy"][0, 0])
    env.reward_values.fill_(1.0)
    torch.testing.assert_close(env.reward_manager.compute(dt=0.1), torch.full((4,), 0.3, device=device))


def test_non_finite_newton_state_ignores_global_entities():
    cfg = NewtonCfg(solver_cfg=XPBDSolverCfg(), use_cuda_graph=False)
    backend = _pendulums(cfg, 1, "cpu")
    wp.to_torch(backend.state_0.joint_q)[0] = float("nan")
    wp.to_torch(backend.state_0.joint_qd)[2] = float("inf")
    assert np.isfinite(backend.state_0.body_q.numpy()).all()
    assert backend.get_non_finite_worlds().numpy().tolist() == [True, False, True, False]

    builder = create_builder(cfg)
    for _ in range(4):
        builder.begin_world()
        builder.add_body(mass=1.0, inertia=wp.diag(wp.vec3(0.01)))
        builder.add_particle(pos=wp.vec3(0.0), vel=wp.vec3(0.0), mass=1.0)
        builder.end_world()
    builder.add_body(mass=1.0, inertia=wp.diag(wp.vec3(0.01)))
    builder.add_particle(pos=wp.vec3(0.0), vel=wp.vec3(0.0), mass=1.0)
    backend = NewtonBackend(NewtonBackendCfg(physics_cfg=cfg, device="cpu"), builder, dt=0.01)
    backend.init_solver()
    poses = wp.to_torch(backend.state_0.body_q)
    original_poses = poses.clone()
    poses[1, 0] = poses[2, 3] = float("nan")
    wp.to_torch(backend.state_0.body_qd)[3, 0] = float("inf")
    poses[4].fill_(float("nan"))
    assert backend.get_non_finite_worlds().numpy().tolist() == [False, True, True, True]
    poses[:4] = original_poses[:4]
    backend.state_0.body_qd.zero_()
    backend.invalidate_body_state()
    backend.forward()
    wp.to_torch(backend.state_0.particle_q)[1, 0] = float("nan")
    wp.to_torch(backend.state_0.particle_qd)[2, 2] = float("inf")
    wp.to_torch(backend.state_0.particle_q)[4].fill_(float("nan"))
    assert backend.get_non_finite_worlds().numpy().tolist() == [False, True, True, False]


def test_cpu_mujoco_solver_history_fault_recovers():
    """The single-world CPU MuJoCo path detects and resets its native history."""
    cfg = NewtonCfg(solver_cfg=MJWarpSolverCfg(use_mujoco_cpu=True), num_substeps=1, use_cuda_graph=False)
    builder = create_builder(cfg)
    builder.begin_world()
    link = builder.add_link(mass=1.0, inertia=wp.diag(wp.vec3(0.01)))
    builder.add_articulation([builder.add_joint_revolute(-1, link)])
    builder.end_world()
    backend = NewtonBackend(NewtonBackendCfg(physics_cfg=cfg, device="cpu"), builder, dt=0.01)
    backend.init_solver()
    backend.solver.mj_data.qacc_warmstart[0] = float("nan")
    assert backend.get_non_finite_worlds().numpy().all()
    backend.invalidate_fk(
        wp.array([True], dtype=wp.bool, device="cpu"),
        wp.array(np.arange(1).reshape(1, 1), dtype=wp.int32, device="cpu"),
    )
    backend.forward()
    backend.step()
    assert not backend.get_non_finite_worlds().numpy().any()
