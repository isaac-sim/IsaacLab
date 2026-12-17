# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Franka pour actions and policy observations in checkpoint order."""

from isaaclab_experimental import mdp2
from isaaclab_experimental.mdp2 import mdp

from isaaclab.utils import configclass

from ... import policy
from ...scene import GRIPPER_OPEN_POSITION, TCP_BODY_NAME, TCP_OFFSET

EPISODE_LENGTH_S = 12.0
GRIPPER_CLOSE_POSITION = 0.021

robot = mdp2.Entity("robot")
scene = mdp2.Entity("scene")
source_cup = mdp2.Entity("source_cup")
target_cup = mdp2.Entity("target_cup")
arm = robot.joints("panda_joint.*")
fingers = robot.joints("panda_finger_joint.*")
hand = robot.bodies(TCP_BODY_NAME)
HAND = {"body_link_pose_w": robot.body_link_pose_w, "body_ids": hand}
GRASP = {**HAND, "cup_pose_w": source_cup.root_link_pose_w}


@configclass
class ActionsCfg:
    """Filtered joint deltas and one symmetric finger command."""

    arm_action = mdp2.Action(
        policy.arm_delta,
        inputs={"joint_pos": robot.joint_pos, "joint_ids": arm, "episode_length": mdp2.episode_length},
        outputs={"joint_pos_target": robot.joint_pos_target},
        params={"scale": 0.03, "alpha": 0.2},
    )
    gripper_action = mdp2.Action(
        policy.gripper,
        inputs={"joint_ids": fingers},
        outputs={"joint_pos_target": robot.joint_pos_target},
        params={
            "open_position": GRIPPER_OPEN_POSITION,
            "close_position": GRIPPER_CLOSE_POSITION,
            "alpha": 1.0 - 0.8 ** (1.0 / 3.0),
        },
        rate=mdp2.ActionRate.CONTROL,
    )


@configclass
class PolicyCfg:
    """Joint, grasp, and cup state visible to the actor."""

    arm_q = mdp2.uses.joint_pos_rel(arm, scale=0.3)
    arm_qd = mdp2.uses.joint_vel_rel(arm, scale=0.05)
    time_remaining = mdp2.Observation(
        policy.time_remaining,
        inputs={"episode_length": mdp2.episode_length},
        params={"episode_length_s": EPISODE_LENGTH_S, "step_dt": mdp2.step_dt},
    )
    pour_target_fraction = mdp2.Observation(mdp.value, inputs={"value": mdp2.commands.target})
    tcp_pose = mdp2.Observation(
        policy.tool_pose,
        inputs={**HAND, "root_link_pose_w": robot.root_link_pose_w},
        params={"tcp_offset": TCP_OFFSET},
    )
    cup_pose = mdp2.Observation(
        policy.cup_pose, inputs={"pose_w": source_cup.root_link_pose_w, "env_origins": scene.env_origins}
    )
    target_pose = mdp2.Observation(
        policy.cup_pose, inputs={"pose_w": target_cup.root_link_pose_w, "env_origins": scene.env_origins}
    )
    tcp_to_grasp_position_c = mdp2.Observation(
        policy.tcp_to_grasp, inputs=GRASP, params={"tcp_offset": TCP_OFFSET}, scale=10.0
    )
    grasp_to_tcp_quat = mdp2.Observation(policy.grasp_to_tcp_quat, inputs=GRASP)
    target_position_c = mdp2.Observation(
        policy.target_position,
        inputs={"cup_pose_w": source_cup.root_link_pose_w, "target_pose_w": target_cup.root_link_pose_w},
        scale=5.0,
    )
    finger_position = mdp2.Observation(
        mdp.joint_pos, inputs={"joint_pos": robot.joint_pos, "joint_ids": fingers}, scale=25.0
    )
    finger_velocity = mdp2.Observation(
        mdp.joint_vel, inputs={"joint_vel": robot.joint_vel, "joint_ids": fingers}, scale=5.0
    )
    gripper_target = mdp2.Observation(
        mdp.joint_pos,
        inputs={"joint_pos": robot.joint_pos_target, "joint_ids": robot.joints("panda_finger_joint1")},
        scale=25.0,
    )
    gripper_contact = mdp2.Observation(
        policy.contact,
        inputs={"joint_pos": robot.joint_pos, "joint_pos_target": robot.joint_pos_target, "joint_ids": fingers},
        scale=250.0,
    )
    last_action = mdp2.Observation(mdp.last_action, inputs={"actions": mdp2.last_action}, scale=0.2)
