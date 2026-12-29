# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""MDP2 velocity tracking with the Unitree G1 on flat ground and rough terrain."""

import gymnasium as gym

from . import agents

gym.register(
    id="Isaac-Velocity-Flat-G1-MDP2",
    entry_point="isaaclab_experimental.envs:MDP2RLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.flat_env_cfg:G1FlatEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:G1FlatPPORunnerCfg",
        "default_agent": "rsl_rl",
        "pretrained_checkpoint_task": "Isaac-Velocity-Flat-G1-MDP2",
    },
)

gym.register(
    id="Isaac-Velocity-Rough-G1-MDP2",
    entry_point="isaaclab_experimental.envs:MDP2RLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.rough_env_cfg:G1RoughEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:G1RoughPPORunnerCfg",
        "default_agent": "rsl_rl",
        "pretrained_checkpoint_task": "Isaac-Velocity-Rough-G1-MDP2",
    },
)

gym.register(
    id="Isaac-Velocity-Rough-G1-Camera-MDP2",
    entry_point="isaaclab_experimental.envs:MDP2RLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.rough_camera_env_cfg:G1RoughCameraEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_distillation_cfg:G1RoughCameraRunnerCfg",
        "default_agent": "rsl_rl",
        "pretrained_checkpoint_task": "Isaac-Velocity-Rough-G1-Camera-MDP2",
    },
)
