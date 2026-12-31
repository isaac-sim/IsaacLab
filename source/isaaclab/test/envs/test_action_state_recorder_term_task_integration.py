# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Preserve task-backed action-state recorder integration coverage.

This temporary relocation handoff intentionally remains in the core test tree until the
Franka task and Gym-wrapper scenario can move to the task package.
"""

import gymnasium as gym
import pytest
import torch
from torch.utils._pytree import tree_map

import isaaclab.sim as sim_utils
from isaaclab.envs.mdp.recorders.recorders_cfg import ActionStateRecorderManagerCfg
from isaaclab.test.utils import DeviceScope, test_devices

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils.parse_cfg import parse_env_cfg

pytest.importorskip("ovphysx")

pytestmark = [pytest.mark.integration, pytest.mark.ov]


def check_initial_state_recorder_term(env):
    state = env.unwrapped.scene.get_state(is_relative=True)
    # The recorder stores tensor fields, so empty asset groups are absent.
    assets = {key: group for key, group in state.items() if group}
    for env_id in range(env.unwrapped.num_envs):
        recorded = env.unwrapped.recorder_manager.get_episode(env_id).get_initial_state()
        expected = tree_map(lambda value: value[env_id : env_id + 1], assets)
        torch.testing.assert_close(recorded, expected, atol=0.01, rtol=0.0)


@pytest.mark.parametrize("task_name", ["Isaac-Lift-Franka"])
# Two environments, so that resetting the last one is a partial reset; recorder bookkeeping is device independent.
@pytest.mark.parametrize("device", test_devices(DeviceScope.DEFAULT_CUDA))
def test_action_state_recorder_terms(task_name, device, tmp_path):
    """Check action state recorder terms through a registered task and Gym wrapper."""
    num_envs = 2
    sim_utils.create_new_stage()

    # parse configuration
    env_cfg = parse_env_cfg(task_name, device=device, num_envs=num_envs, overrides=["physics=ovphysx"])
    # set recorder configurations for this test
    env_cfg.recorders = ActionStateRecorderManagerCfg()
    env_cfg.recorders.dataset_export_dir_path = str(tmp_path)

    # create environment
    env = gym.make(task_name, cfg=env_cfg)

    # reset all environment instances to trigger post-reset recorder callbacks
    env.reset()
    check_initial_state_recorder_term(env)

    # reset only one environment that is not the first one
    env.unwrapped.reset(env_ids=torch.tensor([num_envs - 1], device=env.unwrapped.device))
    check_initial_state_recorder_term(env)

    # close the environment
    env.close()
