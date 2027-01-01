# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""A wheeled rover with two bucket drums that digs, carries and dumps soil simulated with streaming MPM."""

import gymnasium as gym

gym.register(
    id="IsaacContrib-Excavation-MPM-BucketDrumRover",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={"env_cfg_entry_point": f"{__name__}.excavation_env_cfg:BucketDrumRoverEnvCfg"},
)
