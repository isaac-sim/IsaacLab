# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Humanoid locomotion, written with MDP2."""

import gymnasium as gym

gym.register(
    id="Isaac-Humanoid-MDP2",
    entry_point="isaaclab_experimental.envs:MDP2RLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.humanoid_env_cfg:HumanoidEnvCfg",
        "rsl_rl_cfg_entry_point": "isaaclab_tasks.core.locomotion.humanoid.agents.rsl_rl_ppo_cfg:HumanoidPPORunnerCfg",
        "default_agent": "rsl_rl",
    },
)
