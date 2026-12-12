# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Franka reach environment, written with MDP2."""

import gymnasium as gym

from . import agents

gym.register(
    id="Isaac-Reach-Franka-MDP2",
    entry_point="isaaclab_experimental.envs:MDP2RLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.franka_reach_env_cfg:FrankaReachEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:FrankaReachPPORunnerCfg",
        "default_agent": "rsl_rl",
        # Isaac-Reach-Franka's checkpoints do not fit on OvPhysX: this task loads the MuJoCo physics variant there
        "pretrained_checkpoint_task": "Isaac-Reach-Franka-MDP2",
    },
)
