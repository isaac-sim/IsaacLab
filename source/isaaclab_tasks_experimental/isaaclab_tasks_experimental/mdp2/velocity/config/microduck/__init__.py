# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Register Isaac-Velocity-Flat-MicroDuck-MDP2."""

import gymnasium as gym

from . import agents

# Curriculum milestones use per-world control steps calibrated for one GPU and the default PPO horizon.
STEPS_PER_ROLLOUT = 24

gym.register(
    id="Isaac-Velocity-Flat-MicroDuck-MDP2",
    entry_point="isaaclab_experimental.envs:MDP2RLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.flat_env_cfg:MicroDuckVelocityFlatEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:MicroDuckPPORunnerCfg",
        "default_agent": "rsl_rl",
    },
)
