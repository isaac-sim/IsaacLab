# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Unitree G1 velocity tracking on flat ground."""

from isaaclab_experimental import mdp2
from isaaclab_experimental.mdp2 import mdp

from isaaclab.sim import SimulationCfg
from isaaclab.utils import configclass, replace

from isaaclab_assets import G1_MINIMAL_CFG

from ... import mdp as velocity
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
    scene,
)

ACTION_SCALE = {
    name: 0.25 * actuator.joint_effort_limit / actuator.stiffness
    for actuator in G1_MINIMAL_CFG.actuators.values()
    for name in actuator.joint_names_expr
}
FEET = ("left_ankle_roll_link", "right_ankle_roll_link")
ROOT_STATE = {"root_link_pose_w": robot.root_link_pose_w, "root_com_vel_w": robot.root_com_vel_w}
CLEARANCE = {"root_link_pose_w": robot.root_link_pose_w, "ground_height": mdp2.quantities.ground_height}
JOINT_DEVIATION = {"joint_pos": robot.joint_pos, "default_joint_pos": robot.default_joint_pos}

flat_mjwarp = FlatVelocityPhysicsCfg().newton_mjwarp
g1_mjwarp = replace(flat_mjwarp, solver_cfg=replace(flat_mjwarp.solver_cfg, njmax=95, nconmax=10))


@configclass
class ActionsCfg:
    joint_pos = mdp2.DirectAction(
        robot.joint_pos_target, scale=ACTION_SCALE, offset=robot.default_joint_pos, subset=joints
    )


@configclass
class CommandsCfg:
    base_velocity = replace(
        VELOCITY_TASK.commands.base_velocity,
        params={
            **VELOCITY_TASK.commands.base_velocity.params,
            "lin_vel_x": (0.0, 1.0),
            "lin_vel_y": (-0.5, 0.5),
        },
    )


@configclass
class QuantitiesCfg(shared.QuantitiesCfg):
    ground_height = mdp2.Quantity(velocity.origin_height, inputs={"env_origins": scene.env_origins})


@configclass
class ObservationsCfg:
    proprio: shared.PolicyCfg = shared.PolicyCfg()


@configclass
class RewardsCfg:
    track_lin_vel_xy_exp = mdp2.Reward(
        mdp.track_lin_vel_xy_yaw_frame_exp,
        inputs={**ROOT_STATE, "command": mdp2.commands.base_velocity},
        params={"std": 0.5},
        weight=2.0,
    )
    track_ang_vel_z_exp = mdp2.Reward(
        mdp.track_ang_vel_z_world_exp,
        inputs={"root_com_vel_w": robot.root_com_vel_w, "command": mdp2.commands.base_velocity},
        params={"std": 0.5},
        weight=2.0,
    )
    termination_penalty = mdp.is_terminated(weight=-200.0)
    ang_vel_xy_l2 = mdp2.Reward(mdp.ang_vel_xy_l2, inputs=ROOT_STATE, weight=-0.05)
    torso_ang_vel = mdp2.Reward(
        velocity.body_ang_vel_xy_l2,
        inputs={"body_com_vel_w": robot.body_com_vel_w, "body_ids": robot.bodies("torso_link")},
        weight=-0.1,
    )
    root_downward_speed = mdp2.Reward(
        velocity.downward_speed_l2,
        inputs={"root_com_vel_w": robot.root_com_vel_w},
        params={"speed_limit": 0.5},
        weight=-1.0,
    )
    flat_orientation_l2 = mdp2.Reward(
        mdp.flat_orientation_l2,
        inputs={"root_link_pose_w": robot.root_link_pose_w, "gravity_w": scene.gravity_w},
        weight=-1.0,
    )
    pelvis_height = mdp2.Reward(
        velocity.clearance_deficit_l2, inputs=CLEARANCE, params={"target_height": 0.65}, weight=-10.0
    )
    dof_torques_l2 = mdp2.Reward(
        mdp.joint_torques_l2,
        inputs={
            "applied_effort": robot.applied_effort,
            "joint_ids": robot.joints(".*_hip_.*", ".*_knee_joint", ".*_ankle_.*"),
        },
        weight=-1.5e-7,
    )
    dof_acc_l2 = mdp2.Reward(
        mdp.joint_acc_l2,
        inputs={"joint_acc": robot.joint_acc, "joint_ids": robot.joints(".*_hip_.*", ".*_knee_joint")},
        weight=-1.25e-7,
    )
    action_rate_l2 = mdp2.Reward(mdp.action_rate_l2, inputs={"actions": mdp2.last_action}, weight=-0.005)
    feet_air_time = mdp2.Reward(
        mdp.feet_air_time_positive_biped,
        inputs={
            "body_ids": contact_forces.bodies(*FEET),
            "command": mdp2.commands.base_velocity,
            "current_air_time": contact_forces.current_air_time,
            "current_contact_time": contact_forces.current_contact_time,
        },
        params={"threshold": 0.4, "overstay_scale": 0.0},
        weight=1.0,
    )
    feet_slide = mdp2.Reward(
        mdp.feet_slide,
        inputs={
            "body_com_vel_w": robot.body_com_vel_w,
            "net_normal_forces_w_history": contact_forces.net_normal_forces_w_history,
            "body_ids": robot.bodies(*FEET),
            "sensor_ids": contact_forces.bodies(*FEET),
        },
        weight=-0.5,
    )
    dof_pos_limits = mdp2.Reward(
        mdp.joint_pos_limits,
        inputs={
            "joint_pos": robot.joint_pos,
            "joint_ids": robot.joints(".*_ankle_.*"),
            "soft_joint_pos_limits": robot.soft_joint_pos_limits,
        },
        weight=-1.0,
    )
    joint_deviation_hip = mdp2.Reward(
        mdp.joint_deviation_l2,
        inputs={**JOINT_DEVIATION, "joint_ids": robot.joints(".*_hip_roll_joint", ".*_hip_yaw_joint")},
        weight=-1.0,
    )
    joint_deviation_arms = mdp2.Reward(
        mdp.joint_deviation_l1,
        inputs={**JOINT_DEVIATION, "joint_ids": robot.joints(".*_shoulder_.*", ".*_elbow_joint", ".*_wrist_.*")},
        weight=-0.1,
    )
    joint_deviation_torso = mdp2.Reward(
        mdp.joint_deviation_l2,
        inputs={**JOINT_DEVIATION, "joint_ids": robot.joints("waist_.*")},
        weight=-1.0,
    )


@configclass
class TerminationsCfg(shared.TerminationsCfg):
    base_contact = replace(
        VELOCITY_TASK.terminations.base_contact,
        inputs={
            **VELOCITY_TASK.terminations.base_contact.inputs,
            "body_ids": contact_forces.bodies("torso_link"),
        },
    )


@configclass
class EventsCfg(shared.EventsCfg):
    add_base_mass = replace(
        VELOCITY_TASK.events.add_base_mass,
        inputs={**VELOCITY_TASK.events.add_base_mass.inputs, "body_ids": robot.bodies("torso_link")},
    )
    base_com = None
    reset_robot_joints = replace(VELOCITY_TASK.events.reset_robot_joints, params={"scale": ((1.0, 1.0), (0.0, 0.0))})


@configclass
class G1FlatTaskCfg(shared.VelocityTaskCfg):
    actions: ActionsCfg = ActionsCfg()
    commands: CommandsCfg = CommandsCfg()
    quantities: QuantitiesCfg = QuantitiesCfg()
    observations: ObservationsCfg = ObservationsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventsCfg = EventsCfg()


@configclass
class G1FlatEnvCfg(FlatVelocityEnvCfg):
    sim: SimulationCfg = replace(
        FlatVelocityEnvCfg().sim, physics=FlatVelocityPhysicsCfg(newton_mjwarp=g1_mjwarp, default=g1_mjwarp)
    )
    scene: FlatVelocitySceneCfg = FlatVelocitySceneCfg(
        num_envs=4096,
        env_spacing=2.5,
        robot=replace(G1_MINIMAL_CFG, prim_path="{ENV_REGEX_NS}/Robot"),
        contact_forces=contact_forces_on("(pelvis|torso_link|.*_ankle_roll_link)"),
    )
    task: G1FlatTaskCfg = G1FlatTaskCfg()
