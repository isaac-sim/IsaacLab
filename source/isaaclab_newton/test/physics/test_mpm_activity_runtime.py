# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Check the Isaac Lab substep and reset contract for a bounded sleeping bed."""

import newton
import numpy as np
import pytest
import warp as wp
from isaaclab_newton.physics import MPMSleepingCfg, MPMSolver, MPMSolverCfg
from newton.solvers import SolverImplicitMPM

from isaaclab.test.utils import test_devices


@pytest.mark.parametrize("device", test_devices())
def test_wake_and_reset_bounded_bed(device):
    """Change the active patch without rebuilding the solver or carrying a stale timer across reset."""
    builder = newton.ModelBuilder()
    SolverImplicitMPM.register_custom_attributes(builder)
    for x in (0.02, 1.02):
        builder.add_particle(pos=(x, 0.02, 0.03), vel=(0.0, 0.0, 0.0), mass=0.01, radius=0.01)
    model = builder.finalize(device=device)
    cfg = MPMSolverCfg(
        sleeping=MPMSleepingCfg(velocity_threshold=1.0),
        max_active_cell_count=32,
        max_active_particle_count=1,
        voxel_size=0.05,
        collider_basis="Q1",
        max_iterations=2,
    )
    mode = wp.DeterministicMode.NOT_GUARANTEED
    if not hasattr(SolverImplicitMPM.Config, "max_active_particle_count"):
        with pytest.raises(RuntimeError, match="max_active_particle_count"):
            MPMSolver(cfg, model, mode)
        return
    pytest.importorskip("newton.solvers.experimental.mpm_activity")
    ops = MPMSolver(cfg, model, mode)
    state = model.state()
    for i in (0, 1):
        ops.reset(state, None)
        ops.particle_wake.assign(np.array([i == 0, i == 1], dtype=bool))
        before = state.particle_q.numpy().copy()
        ops.step(state, state, None, None, 0.005)
        ops.check_step()
        after = state.particle_q.numpy()
        assert after[i, 2] < before[i, 2]
        np.testing.assert_array_equal(after[1 - i], before[1 - i])
