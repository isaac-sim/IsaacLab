# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""CPU checks for the Franka Pour grid and delivery command."""

from types import SimpleNamespace

import numpy as np
import pytest
from isaaclab_experimental import mdp2
from isaaclab_tasks_experimental.mdp2.pour.config.franka.franka_env_cfg import CommandsCfg, PourSceneCfg, fill_bounds

from pxr import UsdGeom, UsdPhysics

import isaaclab.sim as sim_utils

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("level", [0.0, 1.1, float("nan")])
def test_pour_fill_must_fit_the_source_cup(level):
    with pytest.raises(ValueError, match="fill_level"):
        fill_bounds(level)


def test_full_pour_fill_authors_more_particles_higher_in_the_cup():
    stage = sim_utils.create_new_stage()
    UsdPhysics.Scene.Define(stage, "/physicsScene")
    grid = PourSceneCfg(num_envs=1, env_spacing=2.5).media.spawn

    def heights(path):
        grid.func(path, grid)
        points = UsdGeom.Points.Get(stage, f"{path}/geometry/points")
        return np.asarray(points.GetPointsAttr().Get())[:, 2]

    default = heights("/Default")
    grid.lower, grid.upper = fill_bounds(1.0)
    full = heights("/Full")
    assert len(default) == 250
    assert len(full) == 350
    assert full.max() > default.max()


@pytest.mark.parametrize("fraction", [0.0, 1.01, float("nan"), True, "0.7"])
def test_invalid_delivery_target_is_rejected_at_startup(fraction):
    scene = SimpleNamespace(schema=mdp2.SceneSchema(num_worlds=1, step_dt=1 / 30, entities={}))
    target = CommandsCfg().target
    target.params["fraction"] = fraction
    builder = mdp2.MDPBuilder(scene.schema)
    builder.add_task(mdp2.TaskCfg(commands={"target": target}))
    task = builder.finalize(device="cpu", backend="warp")
    with pytest.raises(ValueError, match="fraction"):
        mdp2.startup(task, task.state(scene))
