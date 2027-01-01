# Copyright (c) 2022-2027, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Unitree H1 velocity tracking on flat ground."""

from isaaclab_experimental import mdp2
from isaaclab_experimental.mdp2 import mdp

from isaaclab.sim import SimulationCfg
from isaaclab.utils import configclass, replace

from isaaclab_assets import H1_MINIMAL_CFG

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
_FEET = ".*ankle_link"

_FLAT_DEFAULTS = FlatVelocityEnvCfg()
_FLAT_MJWARP = FlatVelocityPhysicsCfg().newton_mjwarp
_H1_MJWARP = replace(_FLAT_MJWARP, solver_cfg=replace(_FLAT_MJWARP.solver_cfg, nconmax=15))


@configclass
class ActionsCfg:
    joint_pos = mdp2.DirectAction(robot.joint_pos_target, scale=0.5, offset=robot.default_joint_pos, subset=joints)


@configclass
class CommandsCfg:
    base_velocity = replace(_COMMAND, params={**_COMMAND.params, "lin_vel_x": (0.0, 1.0), "lin_vel_y": (0.0, 0.0)})


@configclass
class RewardsCfg:
    track_lin_vel_xy_exp = mdp.track_lin_vel_xy_yaw_frame_exp(robot, mdp2.commands.base_velocity, std=0.5)
    track_ang_vel_z_exp = mdp.track_ang_vel_z_world_exp(robot, mdp2.commands.base_velocity, std=0.5)
    ang_vel_xy_l2 = mdp.ang_vel_xy_l2(robot, weight=-0.05)
    dof_acc_l2 = mdp.joint_acc_l2(joints, weight=-1.25e-7)
    action_rate_l2 = mdp.action_rate_l2(weight=-0.005)
    feet_air_time = mdp.feet_air_time_positive_biped(
        contact_forces.bodies(_FEET), mdp2.commands.base_velocity, threshold=0.6, overstay_scale=0.0
    )
    flat_orientation_l2 = mdp.flat_orientation_l2(robot, weight=-1.0)
    dof_pos_limits = mdp.joint_pos_limits(robot.joints(".*_ankle"), weight=-1.0)
    termination_penalty = mdp.is_terminated(weight=-200.0)
    feet_slide = mdp.feet_slide(
        robot.bodies(_FEET), contact_forces.bodies(_FEET), contact_forces.net_normal_forces_w_history, weight=-0.25
    )
    joint_deviation_hip = mdp.joint_deviation_l1(robot.joints(".*_hip_yaw", ".*_hip_roll"), weight=-0.2)
    joint_deviation_arms = mdp.joint_deviation_l1(robot.joints(".*_shoulder_.*", ".*_elbow"), weight=-0.2)
    joint_deviation_torso = mdp.joint_deviation_l1(robot.joints("torso"), weight=-0.1)
    air_time_variance = mdp.feet_air_time_variance(
        contact_forces.bodies(_FEET), mdp2.commands.base_velocity, max_time=0.5, weight=-2.0
    )


@configclass
class TerminationsCfg(shared.TerminationsCfg):
    base_contact = mdp.illegal_contact(contact_forces.bodies(".*torso_link"), threshold=1.0)


@configclass
class EventsCfg(shared.EventsCfg):
    add_base_mass = replace(_BASE_MASS, inputs={**_BASE_MASS.inputs, "body_ids": robot.bodies("torso_link")})
    base_com = None
    reset_robot_joints = replace(
        VELOCITY_TASK.events.reset_robot_joints,
        params={"scale": ((1.0, 1.0), (0.0, 0.0))},
    )


@configclass
class H1FlatTaskCfg(shared.VelocityTaskCfg):
    actions: ActionsCfg = ActionsCfg()
    commands: CommandsCfg = CommandsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventsCfg = EventsCfg()


@configclass
class H1FlatEnvCfg(FlatVelocityEnvCfg):
    sim: SimulationCfg = replace(
        _FLAT_DEFAULTS.sim, physics=FlatVelocityPhysicsCfg(newton_mjwarp=_H1_MJWARP, default=_H1_MJWARP)
    )
    scene: FlatVelocitySceneCfg = FlatVelocitySceneCfg(
        num_envs=4096,
        env_spacing=2.5,
        robot=replace(H1_MINIMAL_CFG, prim_path="{ENV_REGEX_NS}/Robot"),
        contact_forces=contact_forces_on("(torso_link|.*_ankle_link)"),
    )
    task: H1FlatTaskCfg = H1FlatTaskCfg()
