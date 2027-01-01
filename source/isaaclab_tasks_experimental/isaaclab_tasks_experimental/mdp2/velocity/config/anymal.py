# Copyright (c) 2022-2027, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Flat velocity task shared by ANYmal B, C and D."""

from isaaclab_experimental import mdp2
from isaaclab_experimental.mdp2 import mdp

from isaaclab.utils import configclass

from ..velocity_env_cfg import VelocityTaskCfg, contact_forces, joints, robot


@configclass
class ActionsCfg:
    joint_pos = mdp2.DirectAction(robot.joint_pos_target, scale=0.5, offset=robot.default_joint_pos, subset=joints)


@configclass
class RewardsCfg:
    track_lin_vel_xy_exp = mdp.track_lin_vel_xy_exp(robot, mdp2.commands.base_velocity, std=0.5)
    track_ang_vel_z_exp = mdp.track_ang_vel_z_exp(robot, mdp2.commands.base_velocity, std=0.5, weight=0.5)
    lin_vel_z_l2 = mdp.lin_vel_z_l2(robot, weight=-2.0)
    ang_vel_xy_l2 = mdp.ang_vel_xy_l2(robot, weight=-0.05)
    dof_torques_l2 = mdp.joint_torques_l2(joints, weight=-2.5e-5)
    dof_acc_l2 = mdp.joint_acc_l2(joints, weight=-2.5e-7)
    action_rate_l2 = mdp.action_rate_l2(weight=-0.01)
    feet_air_time = mdp.feet_air_time(
        contact_forces.bodies(".*FOOT"), mdp2.commands.base_velocity, threshold=0.5, weight=0.5
    )
    undesired_contacts = mdp.undesired_contacts(contact_forces.bodies(".*THIGH"), threshold=1.0, weight=-1.0)
    flat_orientation_l2 = mdp.flat_orientation_l2(robot, weight=-5.0)


@configclass
class AnymalFlatTaskCfg(VelocityTaskCfg):
    actions: ActionsCfg = ActionsCfg()
    rewards: RewardsCfg = RewardsCfg()
