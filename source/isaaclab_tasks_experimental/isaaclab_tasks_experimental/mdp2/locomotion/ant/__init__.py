# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Ant locomotion, written with MDP2."""

import gymnasium as gym

gym.register(
    id="Isaac-Ant-MDP2",
    entry_point="isaaclab_experimental.envs:MDP2RLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.ant_env_cfg:AntEnvCfg",
        "rsl_rl_cfg_entry_point": "isaaclab_tasks.core.locomotion.ant.agents.rsl_rl_ppo_cfg:AntPPORunnerCfg",
        "default_agent": "rsl_rl",
    },
)
