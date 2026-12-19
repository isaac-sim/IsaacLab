# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Franka MPM pouring with MDP2."""

import gymnasium as gym

gym.register(
    id="IsaacContrib-Franka-Pour-MDP2",
    entry_point="isaaclab_tasks_experimental.mdp2.pour.config.franka.franka_env:FrankaPourEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.franka_env_cfg:FrankaPourEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_ppo_cfg:FrankaPourPPORunnerCfg",
        "default_agent": "rsl_rl",
    },
)
