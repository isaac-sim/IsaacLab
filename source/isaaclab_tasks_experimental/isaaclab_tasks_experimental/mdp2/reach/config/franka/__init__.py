# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Franka reach environment, written with MDP2."""

import gymnasium as gym

gym.register(
    id="Isaac-Reach-Franka-MDP2",
    entry_point="isaaclab_tasks_experimental.mdp2.reach.reach_env:ReachRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.franka_reach_env_cfg:FrankaReachEnvCfg",
        "rsl_rl_cfg_entry_point": (
            "isaaclab_tasks.core.reach.config.franka.agents.rsl_rl_ppo_cfg:FrankaReachPPORunnerCfg"
        ),
        "default_agent": "rsl_rl",
    },
)
