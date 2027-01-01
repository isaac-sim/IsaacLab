# Copyright (c) 2022-2027, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Unitree G1 velocity tracking on flat ground."""

from isaaclab_experimental import mdp2
from isaaclab_experimental.mdp2 import mdp

from isaaclab.sim import SimulationCfg
from isaaclab.utils import configclass, replace

from isaaclab_assets import G1_LEGACY_MINIMAL_CFG

from ... import velocity_env_cfg as shared
from ...velocity_env_cfg import (
    VELOCITY_TASK,
    FlatVelocityEnvCfg,
    FlatVelocityPhysicsCfg,
    FlatVelocitySceneCfg,
    contact_forces,
    contact_forces_on,
    joints,
    robot,
)

_COMMAND = VELOCITY_TASK.commands.base_velocity
_BASE_CONTACT = VELOCITY_TASK.terminations.base_contact
_BASE_MASS = VELOCITY_TASK.events.add_base_mass
_FEET = ".*_ankle_roll_link"

_FLAT_DEFAULTS = FlatVelocityEnvCfg()
_FLAT_MJWARP = FlatVelocityPhysicsCfg().newton_mjwarp
_G1_MJWARP = replace(_FLAT_MJWARP, solver_cfg=replace(_FLAT_MJWARP.solver_cfg, njmax=95, nconmax=10))


@configclass
class ActionsCfg:
    joint_pos = mdp2.DirectAction(robot.joint_pos_target, scale=0.5, offset=robot.default_joint_pos, subset=joints)


@configclass
class CommandsCfg:
    base_velocity = replace(_COMMAND, params={**_COMMAND.params, "lin_vel_x": (0.0, 1.0), "lin_vel_y": (-0.5, 0.5)})


@configclass
class RewardsCfg:
    track_lin_vel_xy_exp = mdp.track_lin_vel_xy_yaw_frame_exp(robot, mdp2.commands.base_velocity, std=0.5)
    track_ang_vel_z_exp = mdp.track_ang_vel_z_world_exp(robot, mdp2.commands.base_velocity, std=0.5)
    lin_vel_z_l2 = mdp.lin_vel_z_l2(robot, weight=-0.2)
    ang_vel_xy_l2 = mdp.ang_vel_xy_l2(robot, weight=-0.05)
    dof_torques_l2 = mdp.joint_torques_l2(robot.joints(".*_hip_.*", ".*_knee_joint"), weight=-2.0e-6)
    dof_acc_l2 = mdp.joint_acc_l2(robot.joints(".*_hip_.*", ".*_knee_joint"), weight=-1.0e-7)
    action_rate_l2 = mdp.action_rate_l2(weight=-0.005)
    feet_air_time = mdp.feet_air_time_positive_biped(
        contact_forces.bodies(_FEET), mdp2.commands.base_velocity, threshold=0.4, overstay_scale=0.0, weight=0.75
    )
    flat_orientation_l2 = mdp.flat_orientation_l2(robot, weight=-1.0)
    dof_pos_limits = mdp.joint_pos_limits(robot.joints(".*_ankle_pitch_joint", ".*_ankle_roll_joint"), weight=-1.0)
    termination_penalty = mdp.is_terminated(weight=-200.0)
    feet_slide = mdp.feet_slide(
        robot.bodies(_FEET), contact_forces.bodies(_FEET), contact_forces.net_normal_forces_w_history, weight=-0.1
    )
    joint_deviation_hip = mdp.joint_deviation_l1(robot.joints(".*_hip_yaw_joint", ".*_hip_roll_joint"), weight=-0.1)
    joint_deviation_arms = mdp.joint_deviation_l1(
        robot.joints(
            ".*_shoulder_pitch_joint",
            ".*_shoulder_roll_joint",
            ".*_shoulder_yaw_joint",
            ".*_elbow_pitch_joint",
            ".*_elbow_roll_joint",
        ),
        weight=-0.1,
    )
    joint_deviation_fingers = mdp.joint_deviation_l1(
        robot.joints(
            ".*_five_joint",
            ".*_three_joint",
            ".*_six_joint",
            ".*_four_joint",
            ".*_zero_joint",
            ".*_one_joint",
            ".*_two_joint",
        ),
        weight=-0.05,
    )
    joint_deviation_torso = mdp.joint_deviation_l1(robot.joints("torso_joint"), weight=-0.1)


@configclass
class TerminationsCfg(shared.TerminationsCfg):
    base_contact = replace(
        _BASE_CONTACT, inputs={**_BASE_CONTACT.inputs, "body_ids": contact_forces.bodies("torso_link")}
    )


@configclass
class EventsCfg(shared.EventsCfg):
    add_base_mass = replace(_BASE_MASS, inputs={**_BASE_MASS.inputs, "body_ids": robot.bodies("torso_link")})
    base_com = None
    reset_robot_joints = replace(
        VELOCITY_TASK.events.reset_robot_joints,
        params={"scale": ((1.0, 1.0), (0.0, 0.0))},
    )


@configclass
class G1FlatTaskCfg(shared.VelocityTaskCfg):
    actions: ActionsCfg = ActionsCfg()
    commands: CommandsCfg = CommandsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventsCfg = EventsCfg()


@configclass
class G1FlatEnvCfg(FlatVelocityEnvCfg):
    sim: SimulationCfg = replace(
        _FLAT_DEFAULTS.sim, physics=FlatVelocityPhysicsCfg(newton_mjwarp=_G1_MJWARP, default=_G1_MJWARP)
    )
    scene: FlatVelocitySceneCfg = FlatVelocitySceneCfg(
        num_envs=4096,
        env_spacing=2.5,
        robot=replace(G1_LEGACY_MINIMAL_CFG, prim_path="{ENV_REGEX_NS}/Robot"),
        contact_forces=contact_forces_on("(torso_link|.*_ankle_roll_link)"),
    )
    task: G1FlatTaskCfg = G1FlatTaskCfg()
