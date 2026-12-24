# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""ALOHA over a cluttered table."""

import gymnasium as gym

gym.register(
    id="IsaacBenchmark-Aloha-Clutter",
    entry_point="isaaclab_experimental.envs:MDP2RLEnv",
    disable_env_checker=True,
    kwargs={"env_cfg_entry_point": f"{__name__}.aloha_clutter_env_cfg:AlohaClutterEnvCfg"},
)
