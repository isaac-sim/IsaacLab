# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""SO-101 joint-position Reach on MDP2."""

import math

from isaaclab_experimental import mdp2
from isaaclab_experimental.mdp2 import mdp

import isaaclab.sim as sim_utils
from isaaclab.utils import configclass, replace

from isaaclab_tasks.utils import preset

from isaaclab_assets.robots import SO101_CFG

from ... import reach_env_cfg as shared
from ...reach_env_cfg import REACH_TASK, ReachEnvCfg, ReachSceneCfg, robot

so101_arm = robot.joints("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
gripper = robot.bodies("gripper")

SO101_ROBOT_CFG = replace(
    SO101_CFG,
    prim_path="{ENV_REGEX_NS}/Robot",
    init_state=replace(SO101_CFG.init_state, rot=(0.0, 0.0, 2**-0.5, 2**-0.5)),
    spawn=replace(
        SO101_CFG.spawn,
        variants={**SO101_CFG.spawn.variants, "Physics": preset(default="physics", ovphysx="physx")},
        collision_props=sim_utils.UsdPhysicsCollisionCfg(collision_enabled=False),
        make_uninstanceable=True,
    ),
)


@configclass
class ActionsCfg:
    arm_action = mdp2.DirectAction(robot.joint_pos_target, scale=0.5, offset=robot.default_joint_pos, subset=so101_arm)


@configclass
class CommandsCfg:
    ee_pose = mdp2.Command(
        mdp.uniform_pose_command,
        resampling_time_range=(4.0, 4.0),
        params={
            "pose_range": ((-0.12, 0.12), (-0.28, -0.12), (0.08, 0.3), (0.0, 0.0), (0.0, 0.0), (0.0, 0.0)),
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
            "body_ids": gripper,
        },
        record="Metrics/ee_pose/position_error",
    )
    orientation_error = mdp2.Quantity(
        mdp.orientation_command_error,
        inputs={
            "command": mdp2.commands.ee_pose,
            "root_link_pose_w": robot.root_link_pose_w,
            "body_link_pose_w": robot.body_link_pose_w,
            "body_ids": gripper,
        },
        record="Metrics/ee_pose/orientation_error",
    )


@configclass
class RewardsCfg(shared.RewardsCfg):
    end_effector_orientation_tracking = None
    joint_vel = mdp2.Reward(
        mdp.joint_vel_l2,
        inputs={"joint_vel": robot.joint_vel, "joint_ids": so101_arm},
        weight=1.0,
        scale=mdp2.quantities.joint_vel_weight,
    )


@configclass
class TerminationsCfg(shared.TerminationsCfg):
    success = replace(
        REACH_TASK.terminations.success, params={"position_threshold": 0.02, "orientation_threshold": math.inf}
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
            "joint_ids": so101_arm,
        },
        outputs={"joint_pos": robot.joint_pos, "joint_vel": robot.joint_vel},
        params={"offset": ((-0.1, 0.1), (0.0, 0.0))},
    )


@configclass
class SO101ReachTaskCfg(shared.ReachTaskCfg):
    actions: ActionsCfg = ActionsCfg()
    commands: CommandsCfg = CommandsCfg()
    quantities: QuantitiesCfg = QuantitiesCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventsCfg = EventsCfg()


TASK = SO101ReachTaskCfg()


@configclass
class SO101ReachEnvCfg(ReachEnvCfg):
    scene: ReachSceneCfg = ReachSceneCfg(num_envs=4096, env_spacing=1.5, robot=SO101_ROBOT_CFG)
    task: SO101ReachTaskCfg = TASK
