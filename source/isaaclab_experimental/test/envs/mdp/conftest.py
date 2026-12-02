# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Mock environments shared by the warp-vs-stable MDP parity tests."""

from __future__ import annotations

import numpy as np
import pytest
import torch
import warp as wp
from parity_helpers import (
    BODY_IDS,
    CMD_DIM,
    DEVICE,
    NUM_ACTIONS,
    NUM_BODIES,
    NUM_ENVS,
    NUM_JOINTS,
    MockActionManagerTorch,
    MockActionManagerWarp,
    MockArticulation,
    MockArticulationData,
    MockCommandManager,
    MockCommandTerm,
    MockContactSensor,
    MockContactSensorData,
    MockScene,
    MockSceneEntityCfg,
    MockSensorCfg,
    MockTerminationManager,
)


class _Env:
    pass


@pytest.fixture()
def art_data():
    return MockArticulationData(NUM_ENVS, NUM_JOINTS, DEVICE)


@pytest.fixture()
def art_data_bodies():
    return MockArticulationData(num_bodies=NUM_BODIES)


@pytest.fixture()
def env_origins():
    rng = np.random.RandomState(77)
    return wp.array(rng.randn(NUM_ENVS, 3).astype(np.float32), dtype=wp.vec3f, device=DEVICE)


@pytest.fixture()
def contact_data():
    return MockContactSensorData()


@pytest.fixture()
def cmd_tensor():
    rng = np.random.RandomState(99)
    return torch.tensor(rng.randn(NUM_ENVS, CMD_DIM).astype(np.float32), device=DEVICE)


@pytest.fixture()
def cmd_term():
    return MockCommandTerm()


@pytest.fixture()
def scene(art_data, env_origins):
    return MockScene({"robot": MockArticulation(art_data)}, env_origins)


@pytest.fixture()
def scene_bodies(art_data_bodies, env_origins, contact_data):
    art = MockArticulation(art_data_bodies, num_bodies=NUM_BODIES)
    sensor = MockContactSensor(contact_data)
    return MockScene({"robot": art}, env_origins, sensors={"contact_sensor": sensor})


@pytest.fixture()
def action_wp():
    """``(action, prev_action)`` buffers."""
    rng = np.random.RandomState(99)
    a = wp.array(rng.randn(NUM_ENVS, NUM_ACTIONS).astype(np.float32), device=DEVICE)
    b = wp.array(rng.randn(NUM_ENVS, NUM_ACTIONS).astype(np.float32), device=DEVICE)
    return a, b


@pytest.fixture()
def episode_length_buf():
    torch.manual_seed(55)
    return torch.randint(0, 500, (NUM_ENVS,), dtype=torch.int64, device=DEVICE)


@pytest.fixture()
def term_mgr():
    return MockTerminationManager()


def _make_env(scene, action_manager, episode_length_buf, warp: bool):
    env = _Env()
    env.scene = scene
    env.action_manager = action_manager
    env.num_envs = NUM_ENVS
    env.device = DEVICE
    env.episode_length_buf = episode_length_buf
    env.step_dt = 0.02
    env.max_episode_length = 500
    env.max_episode_length_s = 10.0
    if warp:
        # RNG state for events (seeded deterministically)
        env.rng_state_wp = wp.array(np.arange(NUM_ENVS, dtype=np.uint32) + 42, device=DEVICE)
    return env


@pytest.fixture()
def warp_env(scene, action_wp, episode_length_buf, term_mgr):
    """Env with warp action manager (for experimental functions)."""
    env = _make_env(scene, MockActionManagerWarp(*action_wp), episode_length_buf, warp=True)
    env.termination_manager = term_mgr
    return env


@pytest.fixture()
def stable_env(scene, action_wp, episode_length_buf, term_mgr):
    """Env with torch action manager (for stable functions)."""
    env = _make_env(scene, MockActionManagerTorch(*action_wp), episode_length_buf, warp=False)
    env.termination_manager = term_mgr
    return env


@pytest.fixture()
def warp_env_bodies(scene_bodies, action_wp, episode_length_buf, cmd_tensor, cmd_term):
    """Env with body-level data and a command manager (for warp new-terms tests)."""
    env = _make_env(scene_bodies, MockActionManagerWarp(*action_wp), episode_length_buf, warp=True)
    env.command_manager = MockCommandManager(cmd_tensor, cmd_term)
    env._episode_length_buf_wp = wp.from_torch(episode_length_buf)
    return env


@pytest.fixture()
def stable_env_bodies(scene_bodies, action_wp, episode_length_buf, cmd_tensor, cmd_term):
    """Env with body-level data and a command manager (for stable new-terms tests)."""
    env = _make_env(scene_bodies, MockActionManagerWarp(*action_wp), episode_length_buf, warp=False)
    env.command_manager = MockCommandManager(cmd_tensor, cmd_term)
    env._episode_length_buf_wp = wp.from_torch(episode_length_buf)
    # stable time_out reads the termination manager
    env.termination_manager = MockTerminationManager()
    return env


@pytest.fixture()
def all_joints_cfg():
    return MockSceneEntityCfg("robot", list(range(NUM_JOINTS)), NUM_JOINTS, DEVICE)


@pytest.fixture()
def subset_cfg():
    """Non-identity joint subset, so the masked kernels' false branch is exercised."""
    return MockSceneEntityCfg("robot", [0, 2, 5, 8], NUM_JOINTS, DEVICE)


@pytest.fixture()
def sensor_cfg():
    return MockSensorCfg("contact_sensor", BODY_IDS)
