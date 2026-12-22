# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Warehouse navigation from a single horizontal OvRTX lidar scan."""

import gymnasium as gym

from . import agents

gym.register(
    id="IsaacContrib-Navigation-Lidar",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.navigation_env_cfg:NavigationLidarEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:BoundedSpeedPPORunnerCfg",
        "rsl_rl_legacy_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:NavigationLidarPPORunnerCfg",
        "default_agent": "rsl_rl",
    },
)
