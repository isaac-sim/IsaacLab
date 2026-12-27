# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""BeyondMimic whole-body motion tracking on the Unitree G1, written with MDP2."""

import gymnasium as gym

from . import agents

gym.register(
    id="Isaac-BeyondMimic-G1-MDP2",
    entry_point="isaaclab_experimental.envs:MDP2RLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.beyondmimic_env_cfg:G1BeyondMimicEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:G1BeyondMimicPPORunnerCfg",
        "default_agent": "rsl_rl",
    },
)
