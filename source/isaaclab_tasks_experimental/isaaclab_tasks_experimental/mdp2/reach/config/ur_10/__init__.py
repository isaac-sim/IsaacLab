# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""UR10 reach environment, written with MDP2."""

import gymnasium as gym

gym.register(
    id="Isaac-Reach-UR10-MDP2",
    entry_point="isaaclab_tasks_experimental.mdp2.reach.reach_env:ReachRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.joint_pos_env_cfg:UR10ReachEnvCfg",
        "rsl_rl_cfg_entry_point": (
            "isaaclab_tasks.core.reach.config.ur_10.agents.rsl_rl_ppo_cfg:UR10ReachPPORunnerCfg"
        ),
        "default_agent": "rsl_rl",
    },
)
