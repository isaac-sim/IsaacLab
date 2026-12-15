# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause


import gymnasium as gym

##
# Register Gym environments.
##

##
# RMPFlow (with Joint Limit Constraint and Obstacle Avoidance) for Galbot Single Arm Cube Stack Task
# you can use for both absolute and relative mode, by given the USE_RELATIVE_MODE environment variable
##
gym.register(
    id="IsaacContrib-Stack-Cube-Galbot-Left-Arm-Gripper-RmpFlow",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": f"{__name__}.stack_rmp_rel_env_cfg:RmpFlowGalbotLeftArmCubeStackEnvCfg",
    },
    disable_env_checker=True,
)


##
# Differential IK in relative mode for Galbot Single Arm Cube Stack Task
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
    id="IsaacContrib-Stack-Cube-Galbot-Right-Arm-Suction-RmpFlow",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": f"{__name__}.stack_right_arm_suction_env_cfg:RmpFlowGalbotRightArmCubeStackEnvCfg",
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


##
# Visuomotor Task for Galbot Left ArmCube Stack Task
##
gym.register(
    id="IsaacContrib-Stack-Cube-Galbot-Left-Arm-Gripper-Visuomotor",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": f"{__name__}.stack_rmp_rel_env_cfg:RmpFlowGalbotLeftArmCubeStackVisuomotorEnvCfg",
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

##
# Policy Close-loop Evaluation Task for Galbot Left Arm Cube Stack Task (in Joint Space)
##
gym.register(
    id="IsaacContrib-Stack-Cube-Galbot-Left-Arm-Gripper-Visuomotor-Joint-Position",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": (
            f"{__name__}.stack_rmp_rel_env_cfg:GalbotLeftArmJointPositionCubeStackVisuomotorEnvCfg"
        ),
    },
    disable_env_checker=True,
)

##
# Policy Close-loop Evaluation Task for Galbot Left Arm Cube Stack Task (in Task Space)
##
gym.register(
    id="IsaacContrib-Stack-Cube-Galbot-Left-Arm-Gripper-Visuomotor-RmpFlow",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": f"{__name__}.stack_rmp_rel_env_cfg:GalbotLeftArmRmpFlowCubeStackVisuomotorEnvCfg",
    },
    disable_env_checker=True,
)
