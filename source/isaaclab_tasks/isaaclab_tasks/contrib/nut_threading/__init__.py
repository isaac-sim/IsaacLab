# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Hydroelastic tactile nut threading with Flexiv Rizon 4s + Sharpa Wave."""

import gymnasium as gym

from . import agents

gym.register(
    id="IsaacContrib-Nut-Threading-Sharpa",
    entry_point=f"{__name__}.nut_threading_env:NutThreadingEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.nut_threading_env_cfg:NutThreadingEnvPresetsCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:NutThreadingPPORunnerPresetsCfg",
        "default_agent": "rsl_rl",
    },
)
