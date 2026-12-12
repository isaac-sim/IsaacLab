# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""UR10 reach environment, written with MDP2."""

import gymnasium as gym

from . import agents

gym.register(
    id="Isaac-Reach-UR10-MDP2",
    entry_point="isaaclab_experimental.envs:MDP2RLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.joint_pos_env_cfg:UR10ReachEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:UR10ReachPPORunnerCfg",
        "default_agent": "rsl_rl",
        # Isaac-Reach-UR10's checkpoints do not fit: this task's arm adds joint armature and drops collisions
        "pretrained_checkpoint_task": "Isaac-Reach-UR10-MDP2",
    },
)
