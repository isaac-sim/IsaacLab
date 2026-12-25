# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""YAM joint-position Reach on MDP2."""

import math

from isaaclab_experimental import mdp2
from isaaclab_experimental.mdp2 import mdp

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg
from isaaclab.utils import configclass, replace

from isaaclab_tasks.utils import preset

from isaaclab_assets.robots import YAM_CFG

from ... import reach_env_cfg as shared
from ...reach_env_cfg import ReachEnvCfg, ReachPhysicsCfg, ReachSceneCfg, robot

yam_arm = robot.joints("joint[1-6]")
wrist = robot.bodies("link_6")

YAM_ROBOT_CFG = replace(
    YAM_CFG,
    prim_path="{ENV_REGEX_NS}/Robot",
    spawn=replace(
        YAM_CFG.spawn,
        variants={"Physics": preset(default="mujoco", ovphysx="physx")},
        collision_props=sim_utils.UsdPhysicsCollisionCfg(collision_enabled=False),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.01),
        joint_pos={
            "joint1": 0.0,
            "joint2": 1.6,
            "joint3": 1.23,
            "joint4": -1.19,
            "joint[5-6]": 0.0,
            ".*_finger": 0.0,
        },
    ),
)


# Dry friction and the finger coupling hold constraint rows in every world.
NEWTON = replace(
    ReachPhysicsCfg().newton_mjwarp, solver_cfg=replace(ReachPhysicsCfg().newton_mjwarp.solver_cfg, njmax=32)
)
PHYSICS = replace(ReachPhysicsCfg(), newton_mjwarp=NEWTON, default=NEWTON)


@configclass
class ActionsCfg:
    arm_action = mdp2.DirectAction(robot.joint_pos_target, scale=0.5, offset=robot.default_joint_pos, subset=yam_arm)


@configclass
class CommandsCfg:
    ee_pose = mdp2.Command(
        mdp.uniform_pose_command,
        resampling_time_range=(4.0, 4.0),
        params={
            "pose_range": (
                (0.22, 0.36),
                (-0.18, 0.18),
                (0.19, 0.29),
                (math.pi, math.pi),
                (0.0, 0.0),
                (0.37, 2.77),
            ),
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
            "body_ids": wrist,
        },
        record="Metrics/ee_pose/position_error",
    )
    orientation_error = mdp2.Quantity(
        mdp.orientation_command_error,
        inputs={
            "command": mdp2.commands.ee_pose,
            "root_link_pose_w": robot.root_link_pose_w,
            "body_link_pose_w": robot.body_link_pose_w,
            "body_ids": wrist,
        },
        record="Metrics/ee_pose/orientation_error",
    )


@configclass
class RewardsCfg(shared.RewardsCfg):
    joint_vel = mdp2.Reward(
        mdp.joint_vel_l2,
        inputs={"joint_vel": robot.joint_vel, "joint_ids": yam_arm},
        weight=1.0,
        scale=mdp2.quantities.joint_vel_weight,
    )


@configclass
class EventsCfg(shared.EventsCfg):
    reset_robot_joints = mdp.reset_joints(yam_arm, offset=((-0.1, 0.1), (0.0, 0.0)))
    reset_robot_fingers = mdp.reset_joints(robot.joints(".*_finger"))


@configclass
class YamReachTaskCfg(shared.ReachTaskCfg):
    actions: ActionsCfg = ActionsCfg()
    commands: CommandsCfg = CommandsCfg()
    quantities: QuantitiesCfg = QuantitiesCfg()
    rewards: RewardsCfg = RewardsCfg()
    events: EventsCfg = EventsCfg()


@configclass
class YamReachEnvCfg(ReachEnvCfg):
    sim: sim_utils.SimulationCfg = replace(ReachEnvCfg().sim, physics=PHYSICS)
    scene: ReachSceneCfg = ReachSceneCfg(num_envs=4096, env_spacing=1.5, robot=YAM_ROBOT_CFG)
    task: YamReachTaskCfg = YamReachTaskCfg()
