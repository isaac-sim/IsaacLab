# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Franka lift, written with MDP2."""

import gymnasium as gym

from . import agents

gym.register(
    id="Isaac-Lift-Franka-MDP2",
    entry_point="isaaclab_experimental.envs:MDP2RLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.franka_env_cfg:FrankaLiftEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:FrankaLiftPPORunnerCfg",
        "default_agent": "rsl_rl",
        # Isaac-Lift-Franka's checkpoints do not fit: this task observes a cube's pose, not a point cloud
        "pretrained_checkpoint_task": "Isaac-Lift-Franka-MDP2",
    },
)
