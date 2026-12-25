# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""YAM stack: stack three cubes into a tower with a parallel gripper."""

from isaaclab_experimental import mdp2
from isaaclab_experimental.mdp2 import mdp
from isaaclab_newton.sim.schemas import NewtonArticulationCfg
from isaaclab_ov.sim.schemas import PhysxArticulationCfg

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg
from isaaclab.utils import configclass, replace

from isaaclab_tasks_experimental.mdp2.lift import mdp as lift
from isaaclab_tasks_experimental.mdp2.lift.config.yam.yam_env_cfg import GRASP_CENTER, GRIPPER_OPEN, YAM_ROBOT_CFG

from ... import mdp as stack
from ... import stack_env_cfg as shared
from ...stack_env_cfg import (
    CUBE_SIZE,
    DECIMATION,
    POSES,
    ROLES,
    SIM_DT,
    STACK,
    VELOCITIES,
    StackEnvCfg,
    StackPhysicsCfg,
    StackSceneCfg,
    StageGenerators,
    on_cube,
    reset_bank,
    robot,
)

arm = robot.joints("joint[1-6]")
gripper = robot.joints("left_finger")
fingers = robot.joints(".*_finger")
hand = robot.bodies("link_6")

STAGES = StageGenerators(
    arm=arm,
    fingers=fingers,
    hand=hand,
    tool_offset=GRASP_CENTER,
    gripper_open=GRIPPER_OPEN,
    grasp_range=((0.0, 0.0), (-0.008, 0.008), (GRASP_CENTER[2] - 0.01, GRASP_CENTER[2] + 0.015)),
    workspace=((0.22, 0.4), (-0.17, 0.17)),
)
GENERATORS = {
    **STAGES.stages(),
    # Between carrying a cube from anywhere and placing it from above the tower, which is far for this arm.
    "align_2": STAGES.generator(
        (0.1, 0.16),
        grasped=True,
        cube_2=STAGES.in_hand("cube_2"),
        cube_1=STAGES.under_tool("cube_1", xy_range=0.06),
        cube_3=STAGES.on_table("cube_3"),
    ),
    "align_3": STAGES.generator(
        (0.14, 0.2),
        grasped=True,
        cube_3=STAGES.in_hand("cube_3"),
        cube_1=STAGES.under_tool("cube_1", xy_range=0.06),
        cube_2=on_cube("cube_2", "cube_1"),
    ),
}

# Sized to the gains, so that exploration overcomes the dry friction of each joint.
ARM_SCALE = {"joint1": 0.08, "joint2": 0.2, "joint3": 0.25, "joint4": 0.06, "joint[5-6]": 0.12}


@configclass
class YamStackSceneCfg(StackSceneCfg):
    """YAM with a parallel gripper and three cubes on a table."""

    robot: ArticulationCfg = replace(
        YAM_ROBOT_CFG,
        # With fewer iterations, PhysX reports a speed for a cube that the fingers hold still.
        spawn=replace(
            YAM_ROBOT_CFG.spawn,
            articulation_props=[
                PhysxArticulationCfg(
                    enabled_self_collisions=False, solver_position_iteration_count=64, solver_velocity_iteration_count=0
                ),
                NewtonArticulationCfg(self_collision_enabled=False),
            ],
        ),
        init_state=ArticulationCfg.InitialStateCfg(
            pos=(0.0, 0.0, 0.01),
            joint_pos={
                "joint1": 0.0,
                "joint2": 1.6,
                "joint3": 1.23,
                "joint4": -1.19,
                "joint[5-6]": 0.0,
                ".*_finger": GRIPPER_OPEN,
            },
        ),
    )


# The boxes of the fingertips take up to 520 constraint rows with a cube between them.
NEWTON = replace(
    StackPhysicsCfg().newton_mjwarp, solver_cfg=replace(StackPhysicsCfg().newton_mjwarp.solver_cfg, njmax=640)
)
PHYSICS = replace(StackPhysicsCfg(), newton_mjwarp=NEWTON, default=NEWTON)


@configclass
class ActionsCfg:
    arm = mdp2.DirectAction(
        robot.joint_pos_target, subset=arm, scale=ARM_SCALE, offset=robot.joint_pos, rate=mdp2.ActionRate.CONTROL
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
        params={"tool_offset": GRASP_CENTER, "role": ROLES["next"]},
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
class YamStackTaskCfg(shared.StackTaskCfg):
    actions: ActionsCfg = ActionsCfg()
    quantities: QuantitiesCfg = QuantitiesCfg()
    observations: ObservationsCfg = ObservationsCfg()
    rewards: RewardsCfg = RewardsCfg()
    events: EventsCfg = EventsCfg()


TASK = YamStackTaskCfg()


@configclass
class YamStackEnvCfg(StackEnvCfg):
    scene: YamStackSceneCfg = YamStackSceneCfg(num_envs=4096, env_spacing=2.5)
    task: YamStackTaskCfg = TASK
    sim: sim_utils.SimulationCfg = sim_utils.SimulationCfg(dt=SIM_DT, render_interval=DECIMATION, physics=PHYSICS)
