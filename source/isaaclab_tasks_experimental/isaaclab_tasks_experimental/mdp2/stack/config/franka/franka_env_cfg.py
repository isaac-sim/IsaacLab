# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Franka stack: stack three cubes into a tower with a parallel gripper."""

from isaaclab_experimental import mdp2
from isaaclab_experimental.mdp2 import mdp
from isaaclab_newton.sim.schemas import MujocoRigidBodyCfg
from isaaclab_ov.sim.schemas import PhysxRigidBodyCfg

from isaaclab.assets import ArticulationCfg
from isaaclab.utils import configclass, replace

from isaaclab_tasks_experimental.mdp2.lift import mdp as lift
from isaaclab_tasks_experimental.mdp2.lift.config.franka.franka_env_cfg import FRANKA_ROBOT_CFG

from ... import mdp as stack
from ... import stack_env_cfg as shared
from ...stack_env_cfg import (
    CUBE_SIZE,
    POSES,
    ROLES,
    STACK,
    VELOCITIES,
    StackEnvCfg,
    StackSceneCfg,
    StageGenerators,
    reset_bank,
    robot,
)

GRIPPER_OPEN = 0.04
TOOL_OFFSET = (0.0, 0.0, 0.1034)
HOME = {
    "panda_joint1": 0.085,
    "panda_joint2": 0.286,
    "panda_joint3": -0.077,
    "panda_joint4": -2.461,
    "panda_joint5": 0.056,
    "panda_joint6": 2.746,
    "panda_joint7": 0.745,
    "panda_finger_joint.*": GRIPPER_OPEN,
}

arm = robot.joints("panda_joint.*")
gripper = robot.joints("panda_finger_joint1")
fingers = robot.joints("panda_finger_joint.*")
hand = robot.bodies("panda_hand")

STAGES = StageGenerators(
    arm=arm,
    fingers=fingers,
    hand=hand,
    tool_offset=TOOL_OFFSET,
    gripper_open=GRIPPER_OPEN,
    grasp_range=((-0.01, 0.01), (0.0, 0.0), (TOOL_OFFSET[2] - 0.01, TOOL_OFFSET[2] + 0.025)),
    workspace=((0.35, 0.65), (-0.25, 0.25)),
)
GENERATORS = STAGES.stages()


@configclass
class FrankaStackSceneCfg(StackSceneCfg):
    """Franka with a parallel gripper and three cubes on a table."""

    robot: ArticulationCfg = replace(
        FRANKA_ROBOT_CFG,
        spawn=replace(
            FRANKA_ROBOT_CFG.spawn,
            rigid_props=[
                PhysxRigidBodyCfg(disable_gravity=True, max_depenetration_velocity=5.0),
                MujocoRigidBodyCfg(gravcomp=1.0),
            ],
        ),
        init_state=ArticulationCfg.InitialStateCfg(joint_pos=HOME),
        actuators={
            **FRANKA_ROBOT_CFG.actuators,
            "panda_hand": replace(FRANKA_ROBOT_CFG.actuators["panda_hand"], damping=30.0),
        },
    )


@configclass
class ActionsCfg:
    arm = mdp2.DirectAction(
        robot.joint_pos_target, subset=arm, scale=0.05, offset=robot.joint_pos, rate=mdp2.ActionRate.CONTROL
    )
    gripper = mdp2.Action(
        stack.latched_gripper,
        inputs={"joint_pos": robot.joint_pos, "joint_ids": gripper},
        outputs={"joint_pos_target": robot.joint_pos_target},
        params={"open_position": GRIPPER_OPEN, "close_position": 0.0, "band": 0.6},
    )


@configclass
class QuantitiesCfg(shared.QuantitiesCfg):
    tower = mdp2.Quantity(
        stack.tower,
        inputs={**POSES, **VELOCITIES, "joint_pos": robot.joint_pos, "joint_ids": fingers},
        params={
            "size": CUBE_SIZE,
            "xy_tolerance": 0.02,
            "z_tolerance": 0.01,
            "max_speed": 0.05,
            "min_opening": CUBE_SIZE / 2 + 0.003,
        },
    )
    abnormal_robot = mdp2.Quantity(
        lift.abnormal_robot,
        inputs={"joint_vel": robot.joint_vel, "joint_vel_limits": robot.joint_vel_limits, "joint_ids": arm},
        params={"factor": 2.0},
    )


@configclass
class PolicyCfg(shared.PolicyCfg):
    joint_pos = mdp2.Observation(mdp.joint_pos, inputs={"joint_pos": robot.joint_pos, "joint_ids": arm})
    joint_vel = mdp2.Observation(mdp.joint_vel, inputs={"joint_vel": robot.joint_vel, "joint_ids": arm})
    gripper = mdp2.Observation(
        mdp.joint_pos_normalized,
        inputs={"joint_pos": robot.joint_pos, "joint_ids": gripper},
        params={"zero": GRIPPER_OPEN, "one": 0.0},
    )
    hand_pose_b = mdp2.Observation(
        lift.body_state_b,
        inputs={
            "body_link_pose_w": robot.body_link_pose_w,
            "root_link_pose_w": robot.root_link_pose_w,
            "body_ids": hand,
        },
    )
    tool_to_next = mdp2.Observation(
        stack.tool_to_cube,
        inputs={"body_link_pose_w": robot.body_link_pose_w, **STACK, "body_ids": hand},
        params={"tool_offset": TOOL_OFFSET, "role": ROLES["next"]},
    )


@configclass
class ObservationsCfg(shared.ObservationsCfg):
    policy: PolicyCfg = PolicyCfg()


@configclass
class RewardsCfg(shared.RewardsCfg):
    joint_vel = mdp2.Reward(mdp.joint_vel_l2, inputs={"joint_vel": robot.joint_vel, "joint_ids": arm}, weight=-1e-3)


@configclass
class EventsCfg(shared.EventsCfg):
    reset = reset_bank(GENERATORS)


@configclass
class FrankaStackTaskCfg(shared.StackTaskCfg):
    actions: ActionsCfg = ActionsCfg()
    quantities: QuantitiesCfg = QuantitiesCfg()
    observations: ObservationsCfg = ObservationsCfg()
    rewards: RewardsCfg = RewardsCfg()
    events: EventsCfg = EventsCfg()


TASK = FrankaStackTaskCfg()


@configclass
class FrankaStackEnvCfg(StackEnvCfg):
    scene: FrankaStackSceneCfg = FrankaStackSceneCfg(num_envs=4096, env_spacing=2.5)
    task: FrankaStackTaskCfg = TASK
