# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Regression for Newton's opt-in persistent MPM overflow status."""

import newton
import pytest
import warp as wp
from newton.solvers import SolverImplicitMPM


def test_sparse_overflow_survives_other_world_reset():
    """A reset in one world must not erase a capacity failure in another."""
    if "preserve_sparse_status_on_reset" not in SolverImplicitMPM.Config.__dataclass_fields__:
        pytest.skip("Newton PR #6213 is required for persistent sparse status")

    world = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    SolverImplicitMPM.register_custom_attributes(world)
    for x in (0.02, 0.03):
        world.add_particle(pos=(x, 0.02, 0.02), vel=(0.0, 0.0, 0.0), mass=1.0, radius=0.02)
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    SolverImplicitMPM.register_custom_attributes(builder)
    builder.add_world(world)
    builder.add_world(world)
    model = builder.finalize(device="cpu")
    config = SolverImplicitMPM.Config(
        preserve_sparse_status_on_reset=True,
        separate_worlds=True,
        grid_type="sparse",
        grid_padding=0,
        voxel_size=0.1,
        max_active_cell_count=2,
        max_iterations=2,
        solver="jacobi",
        warmstart_mode="none",
        collider_basis="pic27",
        air_drag=0.0,
    )
    solver = SolverImplicitMPM(model, config)
    state, control = model.state(), model.control()
    solver.step(state, state, control, None, 0.001)
    solver.check_sparse_grid_rebuild_status()

    positions = state.particle_q.numpy().copy()
    positions[3, 0] += 0.2
    state.particle_q.assign(positions)
    solver.step(state, state, control, None, 0.001)
    with pytest.raises(RuntimeError, match="sparse grid rebuild capacity"):
        solver.check_sparse_grid_rebuild_status()

    mask = wp.array([True, False, False], dtype=wp.bool, device="cpu")
    solver.reset(state, world_mask=mask, flags=newton.StateFlags.PARTICLE)
    with pytest.raises(RuntimeError, match="sparse grid rebuild capacity"):
        solver.check_sparse_grid_rebuild_status()

    # Recovery is explicit after the failed rollout has been discarded.
    solver.clear_sparse_grid_rebuild_status()
    solver.check_sparse_grid_rebuild_status()
