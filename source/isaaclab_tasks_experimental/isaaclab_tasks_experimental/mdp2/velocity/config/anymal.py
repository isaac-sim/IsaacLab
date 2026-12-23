# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Flat velocity task shared by ANYmal B, C and D."""

from isaaclab_experimental import mdp2
from isaaclab_experimental.mdp2 import mdp

from isaaclab.utils import configclass

from ..velocity_env_cfg import VelocityTaskCfg, contact_forces, joints, robot, scene


@configclass
class ActionsCfg:
    joint_pos = mdp2.DirectAction(robot.joint_pos_target, scale=0.5, offset=robot.default_joint_pos, subset=joints)


@configclass
class RewardsCfg:
    track_lin_vel_xy_exp = mdp2.Reward(
        mdp.track_lin_vel_xy_exp,
        inputs={
            "root_link_pose_w": robot.root_link_pose_w,
            "root_com_vel_w": robot.root_com_vel_w,
            "command": mdp2.commands.base_velocity,
        },
        params={"std": 0.5},
    )
    track_ang_vel_z_exp = mdp2.Reward(
        mdp.track_ang_vel_z_exp,
        inputs={
            "root_link_pose_w": robot.root_link_pose_w,
            "root_com_vel_w": robot.root_com_vel_w,
            "command": mdp2.commands.base_velocity,
        },
        params={"std": 0.5},
        weight=0.5,
    )
    lin_vel_z_l2 = mdp2.Reward(
        mdp.lin_vel_z_l2,
        inputs={"root_link_pose_w": robot.root_link_pose_w, "root_com_vel_w": robot.root_com_vel_w},
        weight=-2.0,
    )
    ang_vel_xy_l2 = mdp2.Reward(
        mdp.ang_vel_xy_l2,
        inputs={"root_link_pose_w": robot.root_link_pose_w, "root_com_vel_w": robot.root_com_vel_w},
        weight=-0.05,
    )
    dof_torques_l2 = mdp2.Reward(
        mdp.joint_torques_l2, inputs={"applied_effort": robot.applied_effort, "joint_ids": joints}, weight=-2.5e-5
    )
    dof_acc_l2 = mdp2.Reward(
        mdp.joint_acc_l2, inputs={"joint_acc": robot.joint_acc, "joint_ids": joints}, weight=-2.5e-7
    )
    action_rate_l2 = mdp2.Reward(mdp.action_rate_l2, inputs={"actions": mdp2.last_action}, weight=-0.01)
    feet_air_time = mdp2.Reward(
        mdp.feet_air_time,
        inputs={
            "current_contact_time": contact_forces.current_contact_time,
            "last_air_time": contact_forces.last_air_time,
            "command": mdp2.commands.base_velocity,
            "body_ids": contact_forces.bodies(".*FOOT"),
        },
        params={"threshold": 0.5, "step_dt": mdp2.step_dt},
        weight=0.5,
    )
    undesired_contacts = mdp2.Reward(
        mdp.undesired_contacts,
        inputs={
            "net_normal_forces_w_history": contact_forces.net_normal_forces_w_history,
            "body_ids": contact_forces.bodies(".*THIGH"),
        },
        params={"threshold": 1.0},
        weight=-1.0,
    )
    flat_orientation_l2 = mdp2.Reward(
        mdp.flat_orientation_l2,
        inputs={"root_link_pose_w": robot.root_link_pose_w, "gravity_w": scene.gravity_w},
        weight=-5.0,
    )


@configclass
class AnymalFlatTaskCfg(VelocityTaskCfg):
    actions: ActionsCfg = ActionsCfg()
    rewards: RewardsCfg = RewardsCfg()
