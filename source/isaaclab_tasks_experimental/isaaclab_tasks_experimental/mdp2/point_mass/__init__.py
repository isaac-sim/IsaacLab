# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Point-mass task on the analytic simulator backend: an MDP2 task without a rigid-body scene."""

import gymnasium as gym

from . import agents

gym.register(
    id="Isaac-PointMass-Simulator-MDP2",
    entry_point="isaaclab_experimental.envs:MDP2RLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.point_mass_env_cfg:PointMassEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PointMassPPORunnerCfg",
        "default_agent": "rsl_rl",
    },
)
