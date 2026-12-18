# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import gymnasium as gym

##
# Register Gym environments.
##

gym.register(
    id="IsaacContrib-Place-Toy2Box-Agibot-Right-Arm-IK-Rel",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": f"{__name__}.place_toy2box_ik_rel_env_cfg:IKRelAgibotPlaceToy2BoxEnvCfg",
    },
    disable_env_checker=True,
)

##
# Agibot Right Arm: place toy2box task, with RmpFlow
##
gym.register(
    id="IsaacContrib-Place-Toy2Box-Agibot-Right-Arm-RmpFlow",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": f"{__name__}.place_toy2box_rmp_rel_env_cfg:RmpFlowAgibotPlaceToy2BoxEnvCfg",
    },
    disable_env_checker=True,
)

##
# AgiBot left arm: upright mug placement with RMPFlow or relative IK
##
gym.register(
    id="IsaacContrib-Place-Mug-Agibot-Left-Arm-RmpFlow",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": f"{__name__}.place_upright_mug_rmp_rel_env_cfg:RmpFlowAgibotPlaceUprightMugEnvCfg",
    },
    disable_env_checker=True,
)

gym.register(
    id="IsaacContrib-Place-Mug-Agibot-Left-Arm-IK-Rel",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": f"{__name__}.place_upright_mug_ik_rel_env_cfg:IKRelAgibotPlaceUprightMugEnvCfg",
    },
    disable_env_checker=True,
)
