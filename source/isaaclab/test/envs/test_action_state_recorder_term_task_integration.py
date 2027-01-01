# Copyright (c) 2022-2027, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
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
from recorder_utils import assert_initial_states

import isaaclab.sim as sim_utils
from isaaclab.envs.mdp.recorders.recorders_cfg import ActionStateRecorderManagerCfg
from isaaclab.test.utils import DeviceScope, test_devices

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils.parse_cfg import parse_env_cfg

pytest.importorskip("ovphysx")

pytestmark = [pytest.mark.integration, pytest.mark.ov]


@pytest.mark.parametrize("task_name", ["Isaac-Lift-Franka"])
# Two environments, so that resetting the last one is a partial reset; recorder bookkeeping is device independent.
@pytest.mark.parametrize("device", test_devices(DeviceScope.DEFAULT_CUDA))
def test_action_state_recorder_terms(task_name, device, tmp_path):
    """Check action state recorder terms through a registered task and Gym wrapper."""
    num_envs = 2
    sim_utils.create_new_stage()

    env_cfg = parse_env_cfg(task_name, device=device, num_envs=num_envs, overrides=["physics=ovphysx"])
    env_cfg.recorders = ActionStateRecorderManagerCfg(dataset_export_dir_path=str(tmp_path))

    wrapped = gym.make(task_name, cfg=env_cfg)

    # reset all environment instances to trigger post-reset recorder callbacks
    wrapped.reset()
    env = wrapped.unwrapped
    assert_initial_states(env, env.scene.get_state(is_relative=True), range(num_envs))

    # reset only one environment that is not the first one
    env.reset(env_ids=torch.tensor([num_envs - 1], device=env.device))
    assert_initial_states(env, env.scene.get_state(is_relative=True), range(num_envs))

    wrapped.close()
