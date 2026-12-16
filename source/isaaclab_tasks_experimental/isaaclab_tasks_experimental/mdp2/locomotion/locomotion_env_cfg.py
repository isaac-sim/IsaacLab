# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Ant and Humanoid locomotion: run toward a target far along the x axis, without falling.

The robots share :data:`LOCOMOTION_TASK`, as the direct Ant and Humanoid environments share their environment class.
"""

from isaaclab_experimental import mdp2
from isaaclab_experimental.mdp2 import MISSING, mdp

from isaaclab.utils import configclass

from . import mdp as locomotion

robot = mdp2.Entity("robot")
joint_wrench = mdp2.Entity("joint_wrench")
scene = mdp2.Entity("scene")
joints = robot.joints(".*")


@configclass
class ActionsCfg:
    joint_effort: mdp2.Action | mdp2.DirectAction = MISSING


@configclass
class QuantitiesCfg:
    up = mdp2.Quantity(
        locomotion.base_up_proj, inputs={"root_link_pose_w": robot.root_link_pose_w, "gravity_w": scene.gravity_w}
    )
    heading = mdp2.Quantity(
        locomotion.base_heading_proj,
        inputs={"root_link_pose_w": robot.root_link_pose_w, "env_origins": scene.env_origins},
        params={"target_x": 1000.0, "target_y": 0.0},
    )
    success_rate = mdp2.Quantity(mdp.survival, inputs={"time_out": mdp2.time_out}, record=True)


@configclass
class PolicyCfg:
    base_height = mdp2.Observation(locomotion.base_height, inputs={"root_link_pose_w": robot.root_link_pose_w})
    base_lin_vel = mdp2.Observation(
        mdp.base_lin_vel,
        inputs={"root_link_pose_w": robot.root_link_pose_w, "root_com_vel_w": robot.root_com_vel_w},
    )
    base_ang_vel: mdp2.Observation = MISSING
    base_yaw_roll = mdp2.Observation(locomotion.base_yaw_roll, inputs={"root_link_pose_w": robot.root_link_pose_w})
    base_angle_to_target = mdp2.Observation(
        locomotion.base_angle_to_target,
        inputs={"root_link_pose_w": robot.root_link_pose_w, "env_origins": scene.env_origins},
        params={"target_x": 1000.0, "target_y": 0.0},
    )
    base_up_proj = mdp2.Observation(mdp.value, inputs={"value": mdp2.quantities.up})
    base_heading_proj = mdp2.Observation(mdp.value, inputs={"value": mdp2.quantities.heading})
    joint_pos_norm = mdp2.Observation(
        mdp.joint_pos_limit_normalized,
        inputs={
            "joint_pos": robot.joint_pos,
            "soft_joint_pos_limits": robot.soft_joint_pos_limits,
            "joint_ids": joints,
        },
    )
    joint_vel_rel: mdp2.Observation = MISSING
    feet_body_forces: mdp2.Observation = MISSING
    actions = mdp2.Observation(mdp.last_action, inputs={"actions": mdp2.last_action})


@configclass
class ObservationsCfg:
    policy: PolicyCfg = PolicyCfg()


@configclass
class RewardsCfg:
    progress = mdp2.Reward(
        locomotion.progress_reward,
        inputs={"root_link_pose_w": robot.root_link_pose_w, "env_origins": scene.env_origins},
        params={"target_x": 1000.0, "target_y": 0.0, "step_dt": mdp2.step_dt},
    )
    alive: mdp2.Reward = MISSING
    upright = mdp2.Reward(
        locomotion.upright_posture_bonus, inputs={"up": mdp2.quantities.up}, params={"threshold": 0.93}, weight=0.1
    )
    move_to_target = mdp2.Reward(
        locomotion.move_to_target_bonus,
        inputs={"heading": mdp2.quantities.heading},
        params={"threshold": 0.8},
        weight=0.5,
    )
    action_l2 = None
    energy: mdp2.Reward = MISSING
    joint_pos_limits: mdp2.Reward = MISSING
    terminating: mdp2.Reward = MISSING


@configclass
class TerminationsCfg:
    time_out: mdp2.Termination | mdp2.TimeLimit = MISSING
    torso_height: mdp2.Termination | mdp2.TimeLimit = MISSING


@configclass
class EventsCfg:
    reset_base = mdp2.Event(
        mdp.reset_root_state_uniform,
        inputs={
            "default_root_pose": robot.default_root_pose,
            "default_root_vel": robot.default_root_vel,
            "env_origins": scene.env_origins,
        },
        outputs={"root_link_pose_w": robot.root_link_pose_w, "root_com_vel_w": robot.root_com_vel_w},
        params={"pose_range": ((0.0, 0.0),) * 6, "velocity_range": ((0.0, 0.0),) * 6},
    )
    reset_robot_joints = mdp2.Event(
        mdp.reset_joints,
        inputs={
            "default_joint_pos": robot.default_joint_pos,
            "default_joint_vel": robot.default_joint_vel,
            "soft_joint_pos_limits": robot.soft_joint_pos_limits,
            "soft_joint_vel_limits": robot.soft_joint_vel_limits,
            "joint_ids": joints,
        },
        outputs={"joint_pos": robot.joint_pos, "joint_vel": robot.joint_vel},
        params={"offset": ((-0.2, 0.2), (-0.1, 0.1))},
    )


@configclass
class LocomotionTaskCfg(mdp2.TaskCfg):
    actions: ActionsCfg = ActionsCfg()
    quantities: QuantitiesCfg = QuantitiesCfg()
    observations: ObservationsCfg = ObservationsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventsCfg = EventsCfg()


LOCOMOTION_TASK = LocomotionTaskCfg()
