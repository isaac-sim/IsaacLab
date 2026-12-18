# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""G1 velocity-energy benchmark task registration."""

import gymnasium as gym

from . import mdp

gym.register(
    id="Isaac-Velocity-Energy-G1-v0",
    entry_point="isaaclab_tasks.core.velocity.config.g1_energy.env:G1EnergyEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:G1EnergyEnvCfg",
        "rsl_rl_cfg_entry_point": "isaaclab_tasks.core.velocity.config.g1.agents.rsl_rl_ppo_cfg:G1FlatPPORunnerCfg",
        "default_agent": "rsl_rl",
    },
)
