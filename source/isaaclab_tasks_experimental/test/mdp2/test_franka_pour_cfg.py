# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Scene overrides applied before Newton allocates the pouring worlds."""

import isaaclab_tasks_experimental  # noqa: F401
import pytest

from isaaclab_tasks.utils import resolve_task_config


def test_fill_and_world_overrides_resize_the_sparse_grid():
    """Changing the fill resizes the particle grid without invalidating rigid reset rows."""
    cfg, _ = resolve_task_config("Isaac-Pour-Franka-MDP2", None, overrides=[])
    solver = next(entry.solver_cfg for entry in cfg.sim.physics.solver_cfg.entries if entry.name == "media")
    contract = cfg.reset_contract()
    cfg.scene.num_envs = 7
    cfg.configure_media()
    grid = cfg.scene.media.spawn
    initial_height = grid.upper[2]
    assert solver.max_active_cell_count == 7 * 256

    grid.particle_placement = "boundary"
    cfg.configure_media()
    assert solver.max_active_cell_count == 7 * 512

    grid.particle_placement = "cell_center"
    cfg.scene.num_envs = 3
    cfg.scene.source_cup.init_state.pos = (0.6, 0.0, 0.0)
    cfg.source_fill_level = 1.0
    solver.max_iterations = 17
    cfg.configure_media()

    assert grid.upper[2] > initial_height
    assert tuple(cfg.scene.media.init_state.pos) == (0.6, 0.0, 0.0)
    assert solver.max_active_cell_count == 3 * 512
    assert solver.max_iterations == 17
    assert cfg.reset_contract() == contract

    cfg.mpm_cell_cap_override = 2048
    cfg.configure_media()
    assert solver.max_active_cell_count == 2048


@pytest.mark.parametrize("fill", [0.0, 1.1, float("nan")])
def test_invalid_fill_is_rejected_before_spawning(fill):
    cfg, _ = resolve_task_config("Isaac-Pour-Franka-MDP2", None, overrides=[])
    cfg.source_fill_level = fill
    with pytest.raises(ValueError, match="source_fill_level"):
        cfg.configure_media()
