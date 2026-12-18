# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Smoke tests for contributed environments that run without Isaac Sim."""

from pathlib import Path

import gymnasium as gym
import pytest
import torch
from isaaclab_newton.physics import MJWarpOverflowMonitorCfg

from isaaclab.app import validate_launch
from isaaclab.sim import SimulationContext

import isaaclab_tasks  # noqa: F401
import isaaclab_tasks.contrib.nist as nist
from isaaclab_tasks.utils import parse_env_cfg

# Local imports should be imported last
from contrib_env_test_utils import contrib_environment_params, num_envs  # isort: skip
from env_test_utils import _run_environments  # isort: skip


def test_nist_registration():
    task = gym.spec("IsaacContrib-NIST-Franka")
    assert task.entry_point == "isaaclab_tasks.contrib.nist.nist_env:NISTEnv"
    assert task.kwargs["env_cfg_entry_point"] == "isaaclab_tasks.contrib.nist.nist_env_cfg:NISTEnvCfg"
    assert task.kwargs["rsl_rl_cfg_entry_point"].endswith(":NISTPPORunnerCfg")
    assert "IsaacContrib-Factory-Franka" not in gym.registry
    assert "IsaacContrib-Factory-Variant-Franka" not in gym.registry
    task_root = Path(nist.__file__).parent
    for old_file in (
        "factory_assets_cfg.py",
        "factory_presets.py",
        "factory_variant_env.py",
        "factory_variant_env_cfg.py",
        "factory_variant_scene_cfg.py",
        "variant_reset_env_cfg.py",
    ):
        assert not (task_root / old_file).exists()


@pytest.mark.parametrize("task_name", contrib_environment_params("kitless"))
def test_contrib_environments_kitless(task_name):
    _run_environments(task_name, device="cuda", num_envs=num_envs(task_name))


def test_flat_digit_mjwarp_sparse_jacobian_budget():
    """The Flat Digit preset allocates the smaller sparse buffers and can step with them."""
    task = "IsaacContrib-Velocity-Flat-Digit"
    cfg = parse_env_cfg(task, device="cuda", num_envs=2, overrides=["physics=newton_mjwarp"])
    cfg.seed = 42
    cfg.sim.physics.monitors = [MJWarpOverflowMonitorCfg(action="raise", interval=1)]
    validate_launch(cfg, {"visualizer": []})
    env = None
    try:
        env = gym.make(task, cfg=cfg)
        data = env.unwrapped.sim.backend_manager.backend.solver.mjw_data
        assert data.efc.J.shape == data.efc.J_colind.shape == (2, 1, 100_468)
        env.reset()
        actions = torch.zeros(env.action_space.shape, device=env.unwrapped.device)
        for _ in range(20):
            env.step(actions)
    finally:
        if env is not None:
            env.close()
        SimulationContext.clear_instance()
