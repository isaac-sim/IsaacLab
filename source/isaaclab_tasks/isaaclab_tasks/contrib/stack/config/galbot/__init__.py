# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause


import gymnasium as gym

##
# Register Gym environments.
##

##
# Relative differential IK for the left arm, with and without cameras.
##
gym.register(
    id="IsaacContrib-Stack-Cube-Galbot-Left-Arm-Gripper-IK-Rel",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": f"{__name__}.stack_ik_rel_env_cfg:IKRelGalbotLeftArmCubeStackEnvCfg",
    },
    disable_env_checker=True,
)

gym.register(
    id="IsaacContrib-Stack-Cube-Galbot-Left-Arm-Gripper-Visuomotor-IK-Rel",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": f"{__name__}.stack_ik_rel_env_cfg:IKRelGalbotLeftArmCubeStackVisuomotorEnvCfg",
    },
    disable_env_checker=True,
)

gym.register(
    id="IsaacContrib-Stack-Cube-Galbot-Left-Arm-Gripper-Visuomotor-IK-Rel-Abs-Gripper",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": f"{__name__}.stack_ik_rel_env_cfg:IKRelGalbotLeftArmAbsGripperVisuomotorEnvCfg",
    },
    disable_env_checker=True,
)

##
# Policy Close-loop Evaluation Task for Galbot Left Arm Cube Stack Task (in Joint Space)
##
gym.register(
    id="IsaacContrib-Stack-Cube-Galbot-Left-Arm-Gripper-Visuomotor-Joint-Position",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": (
            f"{__name__}.stack_visuomotor_env_cfg:GalbotLeftArmJointPositionCubeStackVisuomotorEnvCfg"
        ),
    },
    disable_env_checker=True,
)

gym.register(
    id="IsaacContrib-Stack-Cube-Galbot-Right-Arm-Suction-IK-Rel",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": (
            f"{__name__}.stack_right_arm_suction_ik_rel_env_cfg:IKRelGalbotRightArmSuctionCubeStackEnvCfg"
        ),
    },
    disable_env_checker=True,
)
