# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Franka tabletop reach on a scene, and its randomization, read from a USD file. Needs ``usd_randomizer``."""

import importlib.util

import gymnasium as gym

if importlib.util.find_spec("usd_randomizer") is not None:
    gym.register(
        id="Isaac-Contract-Tabletop-Franka-MDP2",
        entry_point="isaaclab_experimental.envs:MDP2RLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.tabletop_env_cfg:TabletopMDP2EnvCfg",
            "rsl_rl_cfg_entry_point": "isaaclab_tasks.core.reach.config.franka.agents.rsl_rl_ppo_cfg:FrankaReachPPORunnerCfg",
            "default_agent": "rsl_rl",
        },
    )
