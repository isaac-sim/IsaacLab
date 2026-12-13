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
from isaaclab_tasks_experimental.mdp2.lift import reset as lift_reset
from isaaclab_tasks_experimental.mdp2.lift.config.franka.franka_env_cfg import FRANKA_ROBOT_CFG

from ... import mdp as stack
from ... import reset
from ...stack_env_cfg import (
    CUBE,
    CUBE_SIZE,
    CUBES,
    POSES,
    ROLES,
    STACK,
    STACK_TASK,
    VELOCITIES,
    WORKSPACE,
    StackEnvCfg,
    StackSceneCfg,
    hold,
    on_cube,
    on_table,
    reset_bank,
    robot,
    scene,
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


@configclass
class FrankaStackSceneCfg(StackSceneCfg):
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


ARM_RESET = mdp2.Event(
    mdp.reset_joints,
    inputs={
        "default_joint_pos": robot.default_joint_pos,
        "default_joint_vel": robot.default_joint_vel,
        "soft_joint_pos_limits": robot.soft_joint_pos_limits,
        "soft_joint_vel_limits": robot.soft_joint_vel_limits,
        "joint_ids": arm,
    },
    outputs={"joint_pos": robot.joint_pos, "joint_vel": robot.joint_vel},
    params={"offset": ((-0.4, 0.4), (0.0, 0.0))},
)


def open_fingers(opening: tuple[float, float] = (GRIPPER_OPEN, GRIPPER_OPEN)) -> mdp2.Event:
    return mdp2.Event(
        lift_reset.reset_joints_shared_offset,
        inputs={
            "default_joint_pos": robot.default_joint_pos,
            "soft_joint_pos_limits": robot.soft_joint_pos_limits,
            "joint_ids": fingers,
        },
        outputs={"joint_pos": robot.joint_pos, "joint_vel": robot.joint_vel},
        params={"position_range": (opening[0] - GRIPPER_OPEN, opening[1] - GRIPPER_OPEN)},
    )


def under_tool(name: str, height: float = CUBE_SIZE / 2, xy_range: float = 0.01, yaw_range: float = 0.1) -> mdp2.Event:
    entity = CUBES[name][0]
    return mdp2.Event(
        reset.place_under_tool,
        inputs={"body_link_pose_w": robot.body_link_pose_w, "env_origins": scene.env_origins, "body_ids": hand},
        outputs={"object_pose_w": entity.root_link_pose_w, "object_vel_w": entity.root_com_vel_w},
        params={"tool_offset": TOOL_OFFSET, "height": height, "xy_range": xy_range, "yaw_range": yaw_range},
    )


def in_hand(name: str) -> mdp2.Event:
    entity = CUBES[name][0]
    return mdp2.Event(
        lift_reset.reset_to_grasp,
        inputs={"body_link_pose_w": robot.body_link_pose_w, "body_ids": hand, "joint_ids": fingers},
        outputs={
            "joint_pos": robot.joint_pos,
            "joint_vel": robot.joint_vel,
            "object_pose_w": entity.root_link_pose_w,
            "object_vel_w": entity.root_com_vel_w,
        },
        params={
            "grasps": ((CUBE, CUBE_SIZE / 2, (0.0, 0.0, 0.0, 1.0)),),
            "position_range": ((-0.01, 0.01), (0.0, 0.0), (TOOL_OFFSET[2] - 0.01, TOOL_OFFSET[2] + 0.025)),
            "probability": 1.0,
        },
    )


def generator(tool_height: tuple[float, float], grasped: bool = False, **placements: mdp2.Event) -> mdp2.TaskCfg:
    """A generator of start states: the arm at random, then the cubes placed by ``placements`` in order, kept where
    the hand points down with the tool in ``tool_height`` [m] above the table, and the state holds still, the fingers
    squeezing the cube they hold if ``grasped``."""
    return mdp2.TaskCfg(
        events={
            "arm": ARM_RESET,
            "fingers": open_fingers(),
            **placements,
            "hold": hold(robot.joints(".*")),
            "squeeze": hold(fingers, -CUBE_SIZE / 2) if grasped else None,
        },
        terminations={
            "tool_outside": mdp2.Termination(
                reset.tool_outside,
                inputs={"body_link_pose_w": robot.body_link_pose_w, "env_origins": scene.env_origins, "body_ids": hand},
                params={"tool_offset": TOOL_OFFSET, "max_tilt": 0.3, "tool_range": (*WORKSPACE, tool_height)},
            ),
            "crowded": mdp2.Termination(
                reset.cubes_crowded,
                inputs=POSES,
                params={"min_distance": 0.09, "size": CUBE_SIZE},
            ),
            "moving": mdp2.Termination(
                reset.moving,
                inputs={
                    **VELOCITIES,
                    "joint_vel": robot.joint_vel,
                    "episode_length": mdp2.episode_length,
                },
                params={"max_speed": 0.01, "max_joint_speed": 0.05, "after_steps": 6},
            ),
        },
    )


GENERATORS = {
    "table": generator((0.06, 0.25), cube_1=on_table("cube_1"), cube_2=on_table("cube_2"), cube_3=on_table("cube_3")),
    "reach_2": generator(
        (0.05, 0.2),
        fingers=open_fingers((0.8 * GRIPPER_OPEN, GRIPPER_OPEN)),
        cube_2=under_tool("cube_2", xy_range=0.1, yaw_range=0.785),
        cube_1=on_table("cube_1"),
        cube_3=on_table("cube_3"),
    ),
    "grasp_2": generator(
        (0.015, 0.06),
        cube_2=under_tool("cube_2"),
        cube_1=on_table("cube_1"),
        cube_3=on_table("cube_3"),
    ),
    "carry_2": generator(
        grasped=True,
        tool_height=(0.045, 0.25),
        cube_2=in_hand("cube_2"),
        cube_1=on_table("cube_1"),
        cube_3=on_table("cube_3"),
    ),
    "place_2": generator(
        grasped=True,
        tool_height=(0.1, 0.125),
        cube_2=in_hand("cube_2"),
        cube_1=under_tool("cube_1", xy_range=0.015),
        cube_3=on_table("cube_3"),
    ),
    "release_2": generator(
        (0.045, 0.12),
        fingers=open_fingers((CUBE_SIZE / 2, GRIPPER_OPEN)),
        cube_1=under_tool("cube_1"),
        cube_2=on_cube("cube_2", "cube_1", xy_range=0.015),
        cube_3=on_table("cube_3"),
    ),
    "reach_3": generator(
        (0.05, 0.2),
        fingers=open_fingers((0.8 * GRIPPER_OPEN, GRIPPER_OPEN)),
        cube_3=under_tool("cube_3", xy_range=0.1, yaw_range=0.785),
        cube_1=on_table("cube_1"),
        cube_2=on_cube("cube_2", "cube_1"),
    ),
    "grasp_3": generator(
        (0.015, 0.06),
        cube_3=under_tool("cube_3"),
        cube_1=on_table("cube_1"),
        cube_2=on_cube("cube_2", "cube_1"),
    ),
    "carry_3": generator(
        grasped=True,
        tool_height=(0.045, 0.25),
        cube_3=in_hand("cube_3"),
        cube_1=on_table("cube_1"),
        cube_2=on_cube("cube_2", "cube_1"),
    ),
    "place_3": generator(
        grasped=True,
        tool_height=(0.14, 0.165),
        cube_3=in_hand("cube_3"),
        cube_1=under_tool("cube_1", xy_range=0.015),
        cube_2=on_cube("cube_2", "cube_1"),
    ),
    "release_3": generator(
        (0.085, 0.16),
        fingers=open_fingers((CUBE_SIZE / 2, GRIPPER_OPEN)),
        cube_1=under_tool("cube_1"),
        cube_2=on_cube("cube_2", "cube_1"),
        cube_3=on_cube("cube_3", "cube_2", xy_range=0.015),
    ),
}
"""Generators of the start states of each stage of the stack, from cubes on the table to releasing the third."""

TASK = replace(
    STACK_TASK,
    actions={
        "arm": mdp2.DirectAction(
            robot.joint_pos_target, subset=arm, scale=0.05, offset=robot.joint_pos, rate=mdp2.ActionRate.CONTROL
        ),
        "gripper": mdp2.Action(
            stack.latched_gripper,
            inputs={"joint_pos": robot.joint_pos, "joint_ids": gripper},
            outputs={"joint_pos_target": robot.joint_pos_target},
            params={"open_position": GRIPPER_OPEN, "close_position": 0.0, "band": 0.6},
        ),
    },
    quantities={
        **STACK_TASK.quantities,
        "tower": mdp2.Quantity(
            stack.tower,
            inputs={**POSES, **VELOCITIES, "joint_pos": robot.joint_pos, "joint_ids": fingers},
            params={
                "size": CUBE_SIZE,
                "xy_tolerance": 0.02,
                "z_tolerance": 0.01,
                "max_speed": 0.05,
                "min_opening": CUBE_SIZE / 2 + 0.003,
            },
        ),
        "abnormal_robot": mdp2.Quantity(
            lift.abnormal_robot,
            inputs={"joint_vel": robot.joint_vel, "joint_vel_limits": robot.joint_vel_limits, "joint_ids": arm},
            params={"factor": 2.0},
        ),
    },
    observations={
        "policy": {
            **STACK_TASK.observations["policy"],
            "joint_pos": mdp2.Observation(mdp.joint_pos, inputs={"joint_pos": robot.joint_pos, "joint_ids": arm}),
            "joint_vel": mdp2.Observation(mdp.joint_vel, inputs={"joint_vel": robot.joint_vel, "joint_ids": arm}),
            "gripper": mdp2.Observation(
                mdp.joint_pos_normalized,
                inputs={"joint_pos": robot.joint_pos, "joint_ids": gripper},
                params={"zero": GRIPPER_OPEN, "one": 0.0},
            ),
            "hand_pose_b": mdp2.Observation(
                lift.body_state_b,
                inputs={
                    "body_link_pose_w": robot.body_link_pose_w,
                    "root_link_pose_w": robot.root_link_pose_w,
                    "body_ids": hand,
                },
            ),
            "tool_to_next": mdp2.Observation(
                stack.tool_to_cube,
                inputs={"body_link_pose_w": robot.body_link_pose_w, **STACK, "body_ids": hand},
                params={"tool_offset": TOOL_OFFSET, "role": ROLES["next"]},
            ),
        },
    },
    rewards={
        **STACK_TASK.rewards,
        "joint_vel": mdp2.Reward(
            mdp.joint_vel_l2, inputs={"joint_vel": robot.joint_vel, "joint_ids": arm}, weight=-1e-3
        ),
    },
    events={"reset": reset_bank(GENERATORS)},
)


@configclass
class FrankaStackEnvCfg(StackEnvCfg):
    scene: FrankaStackSceneCfg = FrankaStackSceneCfg(num_envs=4096, env_spacing=2.5)
    task: mdp2.TaskCfg = TASK
