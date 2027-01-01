# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

# pyright: reportPrivateUsage=none

"""Kitless runtime tests for Newton's coupled-solver configurations."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import warp as wp
from isaaclab_newton.physics import (
    MPMSolverCfg,
    NewtonBackend,
    NewtonBackendCfg,
    NewtonCfg,
    NewtonManager,
    VBDSolverCfg,
    XPBDSolverCfg,
)
from isaaclab_newton.physics.coupling import (
    CouplerAdmmCfg,
    CouplerEntryCfg,
    CouplerProxyCfg,
    CouplerProxyMappingCfg,
)
from isaaclab_newton.physics.newton_builder import create_builder
from newton import CollisionPipeline, Mesh, ModelBuilder
from newton.solvers import SolverXPBD
from newton.solvers.experimental.coupled import SolverCoupledADMM, SolverCoupledProxy

from isaaclab.sim import SimulationContext


def _bind_coupler(builder: ModelBuilder, solver_cfg: CouplerProxyCfg | CouplerAdmmCfg) -> NewtonManager:
    """Build a manager over a backend finalized from ``builder`` whose coupler solver and contacts are constructed."""
    cfg = NewtonCfg(solver_cfg=solver_cfg)
    manager = NewtonManager(cfg)
    manager._device = "cpu"
    manager._sim = SimpleNamespace(
        get_or_create_backend=lambda _: builder,
        get_clone_plan=lambda: SimpleNamespace(env_template="/Lab/Cells/Cell{}"),
        _prepare_newton_visualizer_for_capture=lambda: None,
        get_physics_step_count=lambda: 0,
    )
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(SimulationContext, "from_stage", lambda stage=None: manager._sim)
        manager.backend = NewtonBackend(NewtonBackendCfg(physics_cfg=cfg, device="cpu"), dt=1.0 / 60.0)
    manager.initialize_solver()
    return manager


def _build_overlapping_bodies(*, mesh_contact: bool = False) -> ModelBuilder:
    """Build two labeled free bodies with one rigid contact on the CPU.

    Args:
        mesh_contact: Replace the source sphere with a triangle mesh to exercise
            triangle-pair allocation and contact reduction in the capacity test.
    """
    builder = ModelBuilder(gravity=(0.0, 0.0, -9.81))
    for x, label in ((-0.09, "/Lab/Cells/Cell0/Source/body"), (0.09, "/World/Destination/body")):
        body = builder.add_body(
            xform=wp.transform(wp.vec3(x, 0.0, 1.0), wp.quat_identity()),
            mass=1.0,
            inertia=wp.mat33(np.eye(3, dtype=np.float32)),
            label=label,
        )
        if mesh_contact and x < 0.0:
            mesh = Mesh(
                vertices=np.array([[0.1, -0.1, -0.1], [0.1, 0.1, -0.1], [0.1, 0.0, 0.1]], dtype=np.float32),
                indices=np.array([0, 1, 2], dtype=np.int32),
                compute_inertia=False,
            )
            builder.add_shape_mesh(body=body, mesh=mesh, label=f"{label}/shape")
        else:
            builder.add_shape_sphere(body=body, radius=0.1, label=f"{label}/shape")
    builder.color()
    return builder


def _entry_configs() -> list[CouplerEntryCfg]:
    """Return fresh entry configs so selector resolution cannot leak between cases."""
    return [
        CouplerEntryCfg(
            name="source",
            solver_cfg=XPBDSolverCfg(iterations=2),
            bodies=["{ENV_REGEX_NS}/Source/body"],
        ),
        CouplerEntryCfg(
            name="destination",
            solver_cfg=XPBDSolverCfg(iterations=2),
            bodies=[r"/World/Destination/body"],
        ),
    ]


def test_proxy_destination_can_receive_only_proxy_bodies():
    builder = _build_overlapping_bodies()
    solver_cfg = CouplerProxyCfg(
        entries=[
            CouplerEntryCfg(
                name="source",
                solver_cfg=XPBDSolverCfg(iterations=2),
                bodies=["{ENV_REGEX_NS}/Source/body"],
            ),
            CouplerEntryCfg(name="destination", solver_cfg=XPBDSolverCfg(iterations=2)),
        ],
        proxies=[
            CouplerProxyMappingCfg(
                source="source",
                destination="destination",
                bodies=["{ENV_REGEX_NS}/Source/body"],
            )
        ],
    )

    backend = _bind_coupler(builder, solver_cfg).backend

    assert backend.solver._entries["destination"].proxy_body_local_indices.numpy().tolist() == [0]


@pytest.mark.parametrize(
    ("algorithm", "expected_solver_type"),
    [
        pytest.param("proxy", SolverCoupledProxy, id="proxy"),
        pytest.param("admm", SolverCoupledADMM, id="admm"),
        pytest.param("admm_capacity", SolverCoupledADMM, id="admm_capacity"),
    ],
)
def test_real_coupler_constructs_resets_and_steps(
    algorithm: str,
    expected_solver_type: type,
):
    """Resolve cloned/global selectors and step without overwriting nested-solver joint state."""
    builder = _build_overlapping_bodies(mesh_contact=algorithm == "admm_capacity")
    entries = _entry_configs()
    if algorithm == "proxy":
        solver_cfg = CouplerProxyCfg(
            entries=entries,
            proxies=[
                CouplerProxyMappingCfg(
                    source="source",
                    destination="destination",
                    bodies=[0],
                )
            ],
            iterations=1,
        )
    else:
        solver_cfg = CouplerAdmmCfg(entries=entries, iterations=1)
        if algorithm == "admm_capacity":
            solver_cfg.contact_max_triangle_pairs = 8192
            # The table can exceed the deterministic contact-ID limit independently.
            solver_cfg.contact_reduction_hashtable_size_factor = 256.0
            solver_cfg.rigid_contact_matching = "latest"
            solver_cfg.contact_matching_pos_threshold = 0.001
            solver_cfg.contact_matching_normal_dot_threshold = 0.9

    manager = _bind_coupler(builder, solver_cfg)
    backend = manager.backend
    model = backend.model
    solver = backend.solver

    assert isinstance(solver, expected_solver_type)
    if algorithm == "admm_capacity":
        internal_pipeline = solver._admm_collision_pipeline
        assert internal_pipeline.narrow_phase.max_triangle_pairs == solver_cfg.contact_max_triangle_pairs
        reducer = internal_pipeline.narrow_phase.global_contact_reducer
        requested_slots = int(
            solver_cfg.contact_max_triangle_pairs * solver_cfg.contact_reduction_hashtable_size_factor
        )
        assert reducer.hashtable.capacity == 1 << (requested_slots - 1).bit_length()
        assert internal_pipeline.contact_matching == solver_cfg.rigid_contact_matching
        np.testing.assert_array_equal(internal_pipeline.shape_pairs_filtered.numpy(), [[0, 1]])
    assert solver.entry_names() == ("source", "destination")
    for name in solver.entry_names():
        nested_solver = solver.solver(name)
        assert isinstance(nested_solver, SolverXPBD)
        assert nested_solver.model is solver.view(name)

    collision_pipeline = backend.collision_pipeline
    contacts = backend.contacts
    assert isinstance(collision_pipeline, CollisionPipeline)
    assert contacts is not None
    assert set(solver._entry_contact_buffers) == {"source", "destination"}

    state_0 = model.state()
    state_1 = model.state()
    solver.reset(state_0)
    assert solver.entry_output_state_valid() is False
    state_0.joint_qd.fill_(0.125)

    collision_pipeline.collide(state_0, contacts)
    assert int(contacts.rigid_contact_count.numpy()[0]) >= 1
    body_q_before = state_0.body_q.numpy().copy()

    # The native coupled solver, not global inverse kinematics, owns the published joint state.
    native_output = model.state()
    control = model.control()
    solver.step(state_0, native_output, control, contacts, 1.0 / 60.0)
    solver.reset(state_0, flags=0)
    backend.state_0 = state_0
    backend.state_1 = state_1
    backend.control = control
    backend._run_solver_substeps(contacts, observables=None)
    state_1 = backend.state_0

    body_q_after = state_1.body_q.numpy()
    assert solver.entry_output_state_valid() is True
    assert np.all(np.isfinite(body_q_after))
    assert np.all(np.isfinite(state_1.body_qd.numpy()))
    assert np.any(body_q_after[:, 2] < body_q_before[:, 2])
    np.testing.assert_array_equal(state_1.joint_q.numpy(), native_output.joint_q.numpy())
    np.testing.assert_array_equal(state_1.joint_qd.numpy(), native_output.joint_qd.numpy())
    if algorithm == "admm_capacity":
        assert int(solver._admm_internal_contacts.rigid_contact_count.numpy()[0]) >= 1
        assert solver._admm_internal_contacts.rigid_contact_match_index is not None
        assert int(reducer.ht_insert_failures.numpy()[0]) == 0

    solver.reset(state_1)
    assert solver.entry_output_state_valid() is False


def test_fault_detection_uses_parent_and_entry_local_state_indices():
    builder = ModelBuilder()
    for _ in range(2):
        builder.begin_world()
        for _ in range(2):
            body = builder.add_link(mass=1.0, inertia=wp.diag(wp.vec3(0.01)))
            builder.add_articulation([builder.add_joint_revolute(-1, body)])
        builder.end_world()
    manager = _bind_coupler(
        builder,
        CouplerProxyCfg(
            entries=[
                CouplerEntryCfg(name="left", solver_cfg=XPBDSolverCfg(), bodies=[0, 2]),
                CouplerEntryCfg(name="right", solver_cfg=XPBDSolverCfg(), bodies=[1, 3]),
            ],
            proxies=[],
        ),
    )
    backend = manager.backend
    wp.to_torch(backend.state_0.joint_q)[3] = float("nan")
    assert backend.get_non_finite_worlds().numpy().tolist() == [False, True]
    wp.to_torch(backend.state_0.joint_q)[3] = 0.0
    backend.invalidate_fk()
    backend.forward()
    wp.to_torch(backend.solver_ops.native.entry_state("left").joint_q)[0] = float("inf")
    assert backend.get_non_finite_worlds().numpy().tolist() == [True, False]


def test_mpm_history_reset_preserves_vbd_particle_state():
    """Restart sand history in one world without undoing the cloth state authored in that same world."""
    cfg = CouplerProxyCfg(
        entries=[
            CouplerEntryCfg(
                name="sand",
                solver_cfg=MPMSolverCfg(separate_worlds=True, max_active_cell_count=1024, voxel_size=0.05),
                particles=[0, 2],
                in_place=True,
            ),
            CouplerEntryCfg(name="cloth", solver_cfg=VBDSolverCfg(), particles=[1, 3]),
        ]
    )
    builder = create_builder(NewtonCfg(solver_cfg=cfg))
    for world in range(2):
        builder.begin_world()
        for x in (0.0, 1.0):
            builder.add_particle(pos=(x, 0.0, float(world)), vel=(0.0, 0.0, 0.0), mass=1.0, radius=0.025)
        builder.end_world()
    cfg.class_type.prepare_builder(cfg, builder)
    manager = _bind_coupler(builder, cfg)
    backend = manager.backend
    state = backend.state_0
    state.particle_q.fill_(wp.vec3(4.0))
    state.particle_qd.fill_(wp.vec3(5.0))
    state.mpm.particle_Jp.fill_(0.5)
    backend.solver.entry_state("sand").mpm.particle_Jp.fill_(0.5)
    backend.particle_world_mask.assign([True, False, False])
    backend.invalidate_particle_state()
    manager.forward()

    np.testing.assert_array_equal(state.particle_q.numpy(), 4.0)
    np.testing.assert_array_equal(state.particle_qd.numpy(), 5.0)
    np.testing.assert_array_equal(state.mpm.particle_Jp.numpy()[[0, 2]], [1.0, 0.5])
