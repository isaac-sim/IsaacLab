# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""UR10 joint-position Reach on MDP2."""

import math

from isaaclab_experimental import mdp2
from isaaclab_experimental.mdp2 import mdp

import isaaclab.sim as sim_utils
from isaaclab.utils import configclass, replace

from isaaclab_assets import UR10_CFG

from ...reach_env_cfg import REACH_TASK, ReachEnvCfg, ReachSceneCfg, joints, robot

UR10_ROBOT_CFG = replace(
    UR10_CFG,
    prim_path="{ENV_REGEX_NS}/Robot",
    spawn=replace(UR10_CFG.spawn, collision_props=sim_utils.UsdPhysicsCollisionCfg(collision_enabled=False)),
    actuators={"arm": replace(UR10_CFG.actuators["arm"], armature=0.1)},
)

TASK = replace(
    REACH_TASK,
    actions={
        "arm_action": mdp2.DirectAction(
            robot.joint_pos_target, scale=0.5, offset=robot.default_joint_pos, subset=joints
        ),
    },
    commands={
        "ee_pose": mdp2.Command(
            mdp.uniform_pose_command,
            resampling_time_range=(4.0, 4.0),
            params={
                "pose_range": (
                    (0.35, 0.65),
                    (-0.2, 0.2),
                    (0.15, 0.5),
                    (0.0, 0.0),
                    (math.pi / 2, math.pi / 2),
                    (-3.14, 3.14),
                ),
                "make_quat_unique": False,
            },
        ),
    },
    quantities={
        **REACH_TASK.quantities,
        "position_error": mdp2.Quantity(
            mdp.position_command_error,
            inputs={
                "command": mdp2.commands.ee_pose,
                "root_link_pose_w": robot.root_link_pose_w,
                "body_link_pose_w": robot.body_link_pose_w,
                "body_ids": robot.bodies("ee_link"),
            },
            record="Metrics/ee_pose/position_error",
        ),
        "orientation_error": mdp2.Quantity(
            mdp.orientation_command_error,
            inputs={
                "command": mdp2.commands.ee_pose,
                "root_link_pose_w": robot.root_link_pose_w,
                "body_link_pose_w": robot.body_link_pose_w,
                "body_ids": robot.bodies("ee_link"),
            },
            record="Metrics/ee_pose/orientation_error",
        ),
    },
    rewards={
        **REACH_TASK.rewards,
        "joint_vel": mdp2.Reward(
            mdp.joint_vel_l2,
            inputs={"joint_vel": robot.joint_vel, "joint_ids": joints},
            weight=-0.0001,
            scale=mdp2.quantities.joint_vel_scale,
        ),
    },
    events={
        **REACH_TASK.events,
        "reset_robot_joints": mdp2.Event(
            mdp.reset_joints,
            inputs={
                "default_joint_pos": robot.default_joint_pos,
                "default_joint_vel": robot.default_joint_vel,
                "soft_joint_pos_limits": robot.soft_joint_pos_limits,
                "soft_joint_vel_limits": robot.soft_joint_vel_limits,
                "joint_ids": joints,
            },
            outputs={"joint_pos": robot.joint_pos, "joint_vel": robot.joint_vel},
            params={"scale": ((0.75, 1.25), (0.0, 0.0))},
        ),
    },
)


@configclass
class UR10ReachEnvCfg(ReachEnvCfg):
    scene: ReachSceneCfg = ReachSceneCfg(num_envs=4096, env_spacing=2.5, robot=UR10_ROBOT_CFG)
    task: mdp2.TaskCfg = TASK
