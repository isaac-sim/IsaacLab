# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import math

from isaaclab_newton.envs import mdp as newton_mdp

from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

from isaaclab_tasks.core.velocity import mdp

from ..mdp import rewards as g1_mdp
from .scene_cfg import PARTICLE_DEPTH


@configclass
class RewardsCfg:
    """Velocity and heading tracking, regularization, and gait terms that read the feet's contact with the sand."""

    # -- task
    track_lin_vel_xy = RewTerm(
        func=mdp.track_lin_vel_xy_yaw_frame_exp,
        weight=4.0,
        params={"command_name": "base_velocity", "std": math.sqrt(0.5)},
    )
    track_heading = RewTerm(
        func=g1_mdp.track_heading_world_exp,
        weight=4.0,
        params={"command_name": "base_velocity", "std": math.sqrt(0.5)},
    )
    track_ang_vel_z = RewTerm(
        func=mdp.track_ang_vel_z_world_exp,
        weight=1.0,
        params={"command_name": "base_velocity", "std": math.sqrt(0.5)},
    )

    # -- base
    termination_penalty = RewTerm(func=mdp.is_terminated, weight=-200.0)
    base_height = RewTerm(
        func=g1_mdp.base_height_l2,
        weight=-10.0,
        params={
            "target_height": 0.75,
            "sensor_cfg": SceneEntityCfg("height_scanner"),
            "particle_cfg": SceneEntityCfg("particle"),
            "particle_depth": PARTICLE_DEPTH,
        },
    )
    flat_orientation_l2 = RewTerm(func=mdp.flat_orientation_l2, weight=-10.0)
    lin_vel_z_l2 = RewTerm(func=mdp.lin_vel_z_l2, weight=-0.25)
    ang_vel_xy_l2 = RewTerm(func=mdp.ang_vel_xy_l2, weight=-0.25)

    # -- joints
    action_rate_l2_lower_body = RewTerm(
        func=g1_mdp.joint_action_rate_l2,
        weight=-0.05,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*_(hip|knee|ankle).*_joint"])},
    )
    action_rate_l2_upper_body = RewTerm(
        func=g1_mdp.joint_action_rate_l2,
        weight=-0.05,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=["(waist|.*_shoulder|.*_elbow|.*_wrist).*_joint"])},
    )
    energy = RewTerm(func=g1_mdp.energy, weight=-1e-3)
    dof_vel_l2 = RewTerm(func=mdp.joint_vel_l2, weight=-2e-4)
    dof_acc_l2 = RewTerm(func=mdp.joint_acc_l2, weight=-2.5e-7)
    dof_pos_limits = RewTerm(func=mdp.joint_pos_limits, weight=-2.0)
    joint_deviation = RewTerm(
        func=g1_mdp.variable_posture_l1,
        weight=-1.0,
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=".*"),
            "command_name": "base_velocity",
            "weight_standing": {".*": 0.5},
            "weight_walking": {
                ".*hip_pitch.*": 0.02,
                ".*hip_roll.*": 0.3,
                ".*hip_yaw.*": 0.08,
                ".*knee.*": 0.02,
                ".*ankle_pitch.*": 0.02,
                ".*ankle_roll.*": 0.02,
                ".*waist_yaw.*": 0.15,
                ".*waist_roll.*": 2.0,
                ".*waist_pitch.*": 2.0,
                ".*shoulder_pitch.*": 0.5,
                ".*elbow.*": 0.25,
                ".*shoulder_roll.*": 0.4,
                ".*shoulder_yaw.*": 0.35,
                ".*wrist.*": 0.5,
            },
            "weight_running": {
                ".*hip_pitch.*": 0.005,
                ".*hip_roll.*": 0.3,
                ".*hip_yaw.*": 0.08,
                ".*knee.*": 0.005,
                ".*ankle_pitch.*": 0.02,
                ".*ankle_roll.*": 0.02,
                ".*waist_yaw.*": 0.15,
                ".*waist_roll.*": 2.0,
                ".*waist_pitch.*": 2.0,
                ".*shoulder_pitch.*": 0.5,
                ".*elbow.*": 0.25,
                ".*shoulder_roll.*": 0.4,
                ".*shoulder_yaw.*": 0.35,
                ".*wrist.*": 0.5,
            },
            "walking_threshold": 0.05,
            "running_threshold": 2.0,
        },
    )

    # -- feet
    feet_roll = RewTerm(
        func=g1_mdp.feet_roll,
        weight=-1.0,
        params={"asset_cfg": SceneEntityCfg("robot", body_names=".*_ankle_roll_link", preserve_order=True)},
    )
    feet_roll_diff = RewTerm(
        func=g1_mdp.feet_roll_diff,
        weight=-1.0,
        params={"asset_cfg": SceneEntityCfg("robot", body_names=".*_ankle_roll_link", preserve_order=True)},
    )
    foot_distance = RewTerm(
        func=g1_mdp.foot_lateral_distance,
        weight=-2.0,
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*_ankle_roll_link", preserve_order=True),
            "ref_dist": 0.2,
        },
    )

    # -- gait, from the force of the sand on the feet
    feet_air_time = RewTerm(
        func=g1_mdp.feet_air_time_positive_biped,
        weight=2.0,
        params={
            "command_name": "base_velocity",
            "sensor_cfg": SceneEntityCfg("contact_sensor", body_names=".*_ankle_roll_link", preserve_order=True),
            "threshold": 0.5,
            "velocity_threshold": 0.05,
        },
    )
    no_fly = RewTerm(
        func=g1_mdp.no_fly,
        weight=-5.0,
        params={
            "command_name": "base_velocity",
            "sensor_cfg": SceneEntityCfg("contact_sensor", body_names=".*_ankle_roll_link", preserve_order=True),
            "velocity_threshold": 1.0,
        },
    )
    feet_slide = RewTerm(
        func=g1_mdp.feet_slide,
        weight=-0.25,
        params={
            "sensor_cfg": SceneEntityCfg("contact_sensor", body_names=".*_ankle_roll_link", preserve_order=True),
            "asset_cfg": SceneEntityCfg("robot", body_names=".*_ankle_roll_link", preserve_order=True),
        },
    )
    stance_foot_angle_penalty = RewTerm(
        func=g1_mdp.stance_foot_pitch,
        weight=-8.0,
        params={
            "sensor_cfg": SceneEntityCfg("contact_sensor", body_names=".*_ankle_roll_link", preserve_order=True),
            "asset_cfg": SceneEntityCfg("robot", body_names=".*_ankle_roll_link", preserve_order=True),
            "height_sensor_cfg": SceneEntityCfg("height_scanner"),
        },
    )
    contact_impulse = RewTerm(
        func=g1_mdp.contact_impulse,
        weight=-5e-3,
        params={
            "command_name": "base_velocity",
            "sensor_cfg": SceneEntityCfg("contact_sensor", body_names=".*_ankle_roll_link", preserve_order=True),
            "command_threshold": 0.05,
        },
    )
    foot_clearance = RewTerm(
        func=g1_mdp.foot_clearance,
        weight=5.0,
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*_ankle_roll_link", preserve_order=True),
            "target_height": 0.1,
            "std": 0.05,
            "tanh_mult": 2.0,
            "standing_position_foot_z": 0.03539,
            "left_sensor_cfg": SceneEntityCfg("left_foot_scanner"),
            "right_sensor_cfg": SceneEntityCfg("right_foot_scanner"),
            "particle_cfg": SceneEntityCfg("particle"),
            "particle_depth": PARTICLE_DEPTH,
        },
    )

    # -- must stay the last term: sets the reward of an environment whose simulation has diverged to zero
    solver_diverged = RewTerm(func=newton_mdp.zero_reward_on_solver_fault, weight=1.0)
