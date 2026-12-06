# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Unitree Go2 velocity tracking: follow a commanded base velocity and heading on flat ground."""

from isaaclab_experimental import mdp2
from isaaclab_experimental.mdp2 import mdp

from isaaclab.utils import configclass, replace

from isaaclab_assets.robots.unitree import UNITREE_GO2_CFG

from ...velocity_env_cfg import VELOCITY_TASK, FlatVelocityEnvCfg, FlatVelocitySceneCfg, joints, robot

TASK = replace(
    VELOCITY_TASK,
    commands={
        "base_velocity": replace(VELOCITY_TASK.commands["base_velocity"], term=mdp.heading_velocity_command),
    },
    rewards={
        **VELOCITY_TASK.rewards,
        # Go2 has colliders on its legs, so without this term it can crouch on them, its base level.
        "base_height_l2": mdp2.Reward(
            mdp.base_height_l2,
            inputs={"root_link_pose_w": robot.root_link_pose_w},
            params={"target_height": 0.4},
            weight=-30.0,
        ),
    },
)

STAND_TASK = replace(
    TASK,
    commands={
        "base_velocity": replace(
            TASK.commands["base_velocity"],
            params={
                "lin_vel_x": (0.0, 0.0),
                "lin_vel_y": (0.0, 0.0),
                "ang_vel_z": (0.0, 0.0),
                "heading": (0.0, 0.0),
                "rel_standing_envs": 1.0,
                "rel_heading_envs": 0.0,
                "heading_control_stiffness": 0.5,
            },
        )
    },
    rewards={
        **TASK.rewards,
        # A stronger action rate penalty would shrink the exploration noise that the policy shares with walking.
        "flat_orientation_l2": replace(TASK.rewards["flat_orientation_l2"], weight=-5.0),
        "feet_air_time": None,
        "joint_deviation_l1": mdp2.Reward(
            mdp.joint_deviation_l1,
            inputs={"joint_pos": robot.joint_pos, "default_joint_pos": robot.default_joint_pos, "joint_ids": joints},
            weight=-0.5,
        ),
    },
)
"""The task with zero velocity commands, rewarding the robot for standing still in its default pose."""


@configclass
class UnitreeGo2FlatEnvCfg(FlatVelocityEnvCfg):
    """Configuration of the Unitree Go2 flat velocity environment."""

    scene: FlatVelocitySceneCfg = FlatVelocitySceneCfg(
        num_envs=4096, env_spacing=2.5, robot=replace(UNITREE_GO2_CFG, prim_path="{ENV_REGEX_NS}/Robot")
    )
    task: mdp2.TaskCfg = TASK


@configclass
class UnitreeGo2FlatWalkStandEnvCfg(UnitreeGo2FlatEnvCfg):
    """The Go2 flat environment with half of the worlds walking and the other half standing still."""

    task: mdp2.TaskCfg = mdp2.split(walk=TASK, stand=STAND_TASK)
