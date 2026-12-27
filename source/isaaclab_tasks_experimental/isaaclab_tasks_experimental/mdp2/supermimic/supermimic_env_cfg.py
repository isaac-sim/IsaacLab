# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""SuperMimic on the Unitree G1: the BeyondMimic task with the observations of model-based learning."""

from isaaclab_experimental import mdp2
from isaaclab_experimental.mdp2 import mdp

from isaaclab.utils import configclass

from ..beyondmimic import beyondmimic_env_cfg as beyondmimic
from ..beyondmimic import mdp as tracking
from ..beyondmimic.beyondmimic_env_cfg import (
    REFERENCE_JOINTS,
    SELF_CONTACTS,
    BeyondMimicTaskCfg,
    G1BeyondMimicEnvCfg,
    bodies,
    joints,
    robot,
    scene,
)

ROOT_LINK_VEL = {
    "asset": robot,
    "root_link_pose_w": robot.root_link_pose_w,
    "root_com_vel_w": robot.root_com_vel_w,
}


@configclass
class PolicyCfg(beyondmimic.PolicyCfg):
    command = None


@configclass
class ActorGoalCfg:
    command = mdp2.Observation(tracking.motion_command, inputs=REFERENCE_JOINTS)


@configclass
class StateCfg:
    root_pos = mdp2.Observation(
        mdp.root_pos_w, inputs={"root_link_pose_w": robot.root_link_pose_w, "env_origins": scene.env_origins}
    )
    root_quat = mdp2.Observation(
        mdp.root_quat_w, inputs={"root_link_pose_w": robot.root_link_pose_w}, params={"make_quat_unique": False}
    )
    root_lin_vel = mdp2.Observation(tracking.root_link_vel_w, inputs=ROOT_LINK_VEL, params={"angular": False})
    root_ang_vel = mdp2.Observation(tracking.root_link_vel_w, inputs=ROOT_LINK_VEL, params={"angular": True})
    joint_pos = mdp2.Observation(mdp.joint_pos, inputs={"joint_pos": robot.joint_pos, "joint_ids": joints})
    joint_vel = mdp2.Observation(mdp.joint_vel, inputs={"joint_vel": robot.joint_vel, "joint_ids": joints})


@configclass
class GoalCfg:
    frame = mdp2.Observation(tracking.reference_frame, inputs={"motion_frame": mdp2.quantities.next_motion_frame})


@configclass
class ContextCfg:
    mass = mdp2.Observation(tracking.body_mass, inputs={"asset": robot, "body_ids": bodies})


@configclass
class LabelsCfg:
    self_collisions = mdp2.Observation(tracking.self_collision_events, inputs=SELF_CONTACTS, params={"threshold": 10.0})


@configclass
class ObservationsCfg:
    policy: PolicyCfg = PolicyCfg()
    actor_goal: ActorGoalCfg = ActorGoalCfg()
    state: StateCfg = StateCfg()
    goal: GoalCfg = GoalCfg()
    context: ContextCfg = ContextCfg()
    labels: LabelsCfg = LabelsCfg()


@configclass
class SuperMimicTaskCfg(BeyondMimicTaskCfg):
    observations: ObservationsCfg = ObservationsCfg()


@configclass
class G1SuperMimicEnvCfg(G1BeyondMimicEnvCfg):
    task: SuperMimicTaskCfg = SuperMimicTaskCfg()
