# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Franka joint-position Reach on MDP2."""

import math

from isaaclab_experimental import mdp2
from isaaclab_experimental.mdp2 import mdp
from isaaclab_newton.sim.schemas import MujocoRigidBodyCfg
from isaaclab_ov.sim.schemas import PhysxRigidBodyCfg

import isaaclab.sim as sim_utils
from isaaclab.utils import configclass, replace

from isaaclab_assets import FRANKA_MINIMAL_CFG

from ... import reach_env_cfg as shared
from ...reach_env_cfg import ReachEnvCfg, ReachSceneCfg, robot

franka_arm = robot.joints("panda_joint.*")

FRANKA_ROBOT_CFG = replace(
    FRANKA_MINIMAL_CFG,
    prim_path="{ENV_REGEX_NS}/Robot",
    spawn=replace(
        FRANKA_MINIMAL_CFG.spawn,
        variants={**FRANKA_MINIMAL_CFG.spawn.variants, "Physics": "mujoco"},
        collision_props=sim_utils.UsdPhysicsCollisionCfg(collision_enabled=False),
        rigid_props=[
            PhysxRigidBodyCfg(disable_gravity=False, max_depenetration_velocity=5.0),
            MujocoRigidBodyCfg(),
        ],
    ),
    actuators={
        **FRANKA_MINIMAL_CFG.actuators,
        "panda_arm": replace(
            FRANKA_MINIMAL_CFG.actuators["panda_arm"],
            damping={
                "panda_joint1": 40.0,
                "panda_joint2": 60.0,
                "panda_joint3": 35.0,
                "panda_joint4": 60.0,
                "panda_joint[5-6]": 15.0,
                "panda_joint7": 12.0,
            },
        ),
    },
)


@configclass
class ActionsCfg:
    arm_action = mdp2.DirectAction(robot.joint_pos_target, scale=0.5, offset=robot.default_joint_pos, subset=franka_arm)


@configclass
class CommandsCfg:
    ee_pose = mdp2.Command(
        mdp.uniform_pose_command,
        resampling_time_range=(4.0, 4.0),
        params={
            "pose_range": ((0.35, 0.65), (-0.2, 0.2), (0.15, 0.5), (0.0, 0.0), (math.pi, math.pi), (-3.14, 3.14)),
            "make_quat_unique": False,
        },
    )


@configclass
class QuantitiesCfg(shared.QuantitiesCfg):
    position_error = mdp2.Quantity(
        mdp.position_command_error,
        inputs={
            "command": mdp2.commands.ee_pose,
            "root_link_pose_w": robot.root_link_pose_w,
            "body_link_pose_w": robot.body_link_pose_w,
            "body_ids": robot.bodies("panda_hand"),
        },
        record="Metrics/ee_pose/position_error",
    )
    orientation_error = mdp2.Quantity(
        mdp.orientation_command_error,
        inputs={
            "command": mdp2.commands.ee_pose,
            "root_link_pose_w": robot.root_link_pose_w,
            "body_link_pose_w": robot.body_link_pose_w,
            "body_ids": robot.bodies("panda_hand"),
        },
        record="Metrics/ee_pose/orientation_error",
    )


@configclass
class RewardsCfg(shared.RewardsCfg):
    joint_vel = mdp2.Reward(
        mdp.joint_vel_l2,
        inputs={"joint_vel": robot.joint_vel, "joint_ids": franka_arm},
        weight=1.0,
        scale=mdp2.quantities.joint_vel_weight,
    )


@configclass
class EventsCfg(shared.EventsCfg):
    reset_robot_joints = mdp2.Event(
        mdp.reset_joints,
        inputs={
            "default_joint_pos": robot.default_joint_pos,
            "default_joint_vel": robot.default_joint_vel,
            "soft_joint_pos_limits": robot.soft_joint_pos_limits,
            "soft_joint_vel_limits": robot.soft_joint_vel_limits,
            "joint_ids": franka_arm,
        },
        outputs={"joint_pos": robot.joint_pos, "joint_vel": robot.joint_vel},
        params={"offset": ((-0.1, 0.1), (0.0, 0.0))},
    )
    reset_robot_fingers = mdp2.Event(
        mdp.reset_joints,
        inputs={
            "default_joint_pos": robot.default_joint_pos,
            "default_joint_vel": robot.default_joint_vel,
            "soft_joint_pos_limits": robot.soft_joint_pos_limits,
            "soft_joint_vel_limits": robot.soft_joint_vel_limits,
            "joint_ids": robot.joints("panda_finger_joint.*"),
        },
        outputs={"joint_pos": robot.joint_pos, "joint_vel": robot.joint_vel},
    )


@configclass
class FrankaReachTaskCfg(shared.ReachTaskCfg):
    actions: ActionsCfg = ActionsCfg()
    commands: CommandsCfg = CommandsCfg()
    quantities: QuantitiesCfg = QuantitiesCfg()
    rewards: RewardsCfg = RewardsCfg()
    events: EventsCfg = EventsCfg()


TASK = FrankaReachTaskCfg()


@configclass
class FrankaReachEnvCfg(ReachEnvCfg):
    scene: ReachSceneCfg = ReachSceneCfg(num_envs=4096, env_spacing=2.5, robot=FRANKA_ROBOT_CFG)
    task: FrankaReachTaskCfg = TASK
