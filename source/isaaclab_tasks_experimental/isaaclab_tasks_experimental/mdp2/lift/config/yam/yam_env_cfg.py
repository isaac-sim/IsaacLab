# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""YAM lift: grasp a cube from a table with a parallel gripper and carry it to a commanded position."""

from isaaclab_experimental import mdp2
from isaaclab_experimental.mdp2 import mdp

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, RigidObjectCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.utils import configclass, replace

from isaaclab_tasks.utils import preset

from isaaclab_assets.robots import YAM_CFG

from ... import lift_env_cfg as shared
from ... import mdp as lift
from ... import reset
from ...lift_env_cfg import (
    CUBE,
    DECIMATION,
    LIFT_TASK,
    RESET_OBJECT,
    SIM_DT,
    LiftEnvCfg,
    LiftPhysicsCfg,
    LiftSceneCfg,
    fingertip_contacts,
    fraction,
    noise,
    reset_bank,
    robot,
    target,
)

YAM_ROBOT_CFG = replace(
    YAM_CFG,
    prim_path="{ENV_REGEX_NS}/Robot",
    spawn=replace(YAM_CFG.spawn, variants={"Physics": preset(default="mujoco", ovphysx="physx")}),
)

GRIPPER_OPEN = 0.0475
# Center of the fingertip pads in the frame of the last link.
GRASP_CENTER = (0.0, 0.0, 0.1362)

arm = robot.joints("joint[1-6]")
gripper = robot.joints(".*_finger")
hand = robot.bodies("link_6")
thumb = fingertip_contacts.bodies("left_finger")
fingers = fingertip_contacts.bodies("right_finger")
motion_penalty = {"weight": -0.1, "scale": mdp2.quantities.motion_penalty_scale}


@configclass
class YamLiftSceneCfg(LiftSceneCfg):
    robot: ArticulationCfg = replace(
        YAM_ROBOT_CFG,
        init_state=ArticulationCfg.InitialStateCfg(
            pos=(-0.2, 0.0, 0.265),
            rot=(0.0, 0.0, 1.0, 0.0),
            joint_pos={
                "joint1": 0.0,
                "joint2": 1.68,
                "joint3": 1.32,
                "joint4": -1.21,
                "joint[5-6]": 0.0,
                ".*_finger": GRIPPER_OPEN,
            },
        ),
    )
    object: RigidObjectCfg = replace(
        LiftSceneCfg().object, init_state=RigidObjectCfg.InitialStateCfg(pos=(-0.5, 0.0, 0.282))
    )
    fingertip_contacts = ContactSensorCfg(
        prim_path=(
            "{ENV_REGEX_NS}/Robot/Geometry/arm/link_1/link_2/link_3/link_4/link_5/link_6/(left_finger|right_finger)"
        ),
        filter_prim_paths_expr=["{ENV_REGEX_NS}/Object"],
    )


# The small fingertip pads hold the cube by friction alone.
NEWTON = replace(
    LiftPhysicsCfg().newton_mjwarp,
    solver_cfg=replace(LiftPhysicsCfg().newton_mjwarp.solver_cfg, cone="elliptic", impratio=10.0),
)
PHYSICS = replace(LiftPhysicsCfg(), newton_mjwarp=NEWTON, default=NEWTON)


@configclass
class GeneratorEventsCfg:
    reset_robot_joints = mdp.reset_joints(robot.joints("joint[1-5]"), offset=((-0.1, 0.1), (0.0, 0.0)))
    reset_robot_wrist_joint = mdp.reset_joints(robot.joints("joint6"), offset=((-1.5, 1.5), (0.0, 0.0)))
    reset_gripper_width = mdp2.Event(
        reset.reset_joints_shared_offset,
        inputs={
            "default_joint_pos": robot.default_joint_pos,
            "soft_joint_pos_limits": robot.soft_joint_pos_limits,
            "joint_ids": gripper,
        },
        outputs={"joint_pos": robot.joint_pos, "joint_vel": robot.joint_vel},
        params={"position_range": (-0.01, 0.0)},
    )
    reset_object = replace(
        RESET_OBJECT,
        params={
            **RESET_OBJECT.params,
            "pose_range": ((-0.08, 0.08), (-0.1, 0.1), (0.0, 0.0), (0.0, 0.0), (0.0, 0.0), (-0.785, 0.785)),
        },
    )
    # The cube starts between the open fingers and falls onto the table, unless they close on it in time.
    reset_object_to_grasp = mdp2.Event(
        reset.reset_to_grasp,
        inputs={"body_link_pose_w": robot.body_link_pose_w, "body_ids": hand, "joint_ids": gripper},
        outputs={
            "joint_pos": robot.joint_pos,
            "joint_vel": robot.joint_vel,
            "object_pose_w": target.root_link_pose_w,
            "object_vel_w": target.root_com_vel_w,
        },
        params={
            "grasps": ((CUBE, 0.035, (0.0, 0.0, 0.0, 1.0)),),
            "position_range": ((0.0, 0.0), (-0.002, 0.002), (GRASP_CENTER[2], GRASP_CENTER[2])),
            "probability": 0.5,
        },
    )


@configclass
class GeneratorTaskCfg(mdp2.TaskCfg):
    events: GeneratorEventsCfg = GeneratorEventsCfg()


GENERATOR = GeneratorTaskCfg()
RESET = reset_bank(GENERATOR)


@configclass
class ActionsCfg:
    action = mdp2.DirectAction(
        robot.joint_pos_target,
        subset=robot.joints("joint[1-6]", "left_finger"),
        scale={"joint[1-6]": 0.1, "left_finger": 0.02},
        offset=robot.joint_pos,
    )


@configclass
class CommandsCfg:
    object_pose = mdp2.Command(
        mdp.uniform_pose_command,
        resampling_time_range=(4.0, 6.0),
        params={
            "pose_range": ((0.22, 0.42), (-0.2, 0.2), (0.15, 0.35), (0.0, 0.0), (0.0, 0.0), (0.0, 0.0)),
            "make_quat_unique": False,
        },
    )


@configclass
class QuantitiesCfg(shared.QuantitiesCfg):
    thumb_force = mdp2.Quantity(
        lift.max_contact_force,
        inputs={"normal_force_matrix_w": fingertip_contacts.normal_force_matrix_w, "body_ids": thumb},
    )
    finger_force = mdp2.Quantity(
        lift.max_contact_force,
        inputs={"normal_force_matrix_w": fingertip_contacts.normal_force_matrix_w, "body_ids": fingers},
    )
    abnormal_robot = mdp2.Quantity(
        lift.abnormal_robot,
        inputs={"joint_vel": robot.joint_vel, "joint_vel_limits": robot.joint_vel_limits, "joint_ids": arm},
    )
    motion_penalty_scale = mdp2.Quantity(
        mdp.interpolate,
        inputs={"fraction": fraction},
        params={"initial": 1e-3, "final": 0.1},
        record="Curriculum/motion_penalty_scale",
    )


@configclass
class ProprioCfg(shared.ProprioCfg):
    hand_tips_state_b = mdp2.Observation(
        lift.body_state_b,
        inputs={
            "body_link_pose_w": robot.body_link_pose_w,
            "root_link_pose_w": robot.root_link_pose_w,
            "body_ids": robot.bodies("link_6", ".*_finger"),
        },
        noise=noise(0.01),
        clip=(-2.0, 2.0),
        history_length=5,
    )


@configclass
class ObservationsCfg(shared.ObservationsCfg):
    proprio: ProprioCfg = ProprioCfg()


@configclass
class RewardsCfg(shared.RewardsCfg):
    fingers_to_object = mdp2.Reward(
        lift.object_ee_distance,
        inputs={
            "body_link_pose_w": robot.body_link_pose_w,
            "body_ids": hand,
            "object_pose_w": target.root_link_pose_w,
            "thumb_force": mdp2.quantities.thumb_force,
            "finger_force": mdp2.quantities.finger_force,
        },
        params={"std": 0.1, "contact_threshold": 1.0, "offset": GRASP_CENTER, "no_contact_scale": 1.0},
        weight=3.0,
    )
    good_finger_contact = replace(LIFT_TASK.rewards.good_finger_contact, weight=0.75)
    action_rate = mdp2.Reward(mdp.action_rate_l2, inputs={"actions": mdp2.last_action}, **motion_penalty)
    joint_vel = mdp2.Reward(mdp.joint_vel_l2, inputs={"joint_vel": robot.joint_vel, "joint_ids": arm}, **motion_penalty)


@configclass
class EventsCfg(shared.EventsCfg):
    # The joint dynamics are identified, so they vary less than those of the other robots.
    joint_stiffness_and_damping = replace(
        LIFT_TASK.events.joint_stiffness_and_damping,
        inputs={"asset": robot, "joint_ids": arm},
        params={
            "stiffness_distribution_params": (0.8, 1.25),
            "damping_distribution_params": (0.8, 1.25),
            "operation": "scale",
        },
    )
    joint_friction = replace(
        LIFT_TASK.events.joint_friction,
        inputs={"asset": robot, "joint_ids": arm},
        params={"friction_distribution_params": (0.8, 1.25), "operation": "scale"},
    )
    finger_closing_speed = None
    # Sampling by success would starve the starts on the table, which all fail at first.
    reset = replace(RESET, params={**RESET.params, "sampler": None})


@configclass
class YamLiftTaskCfg(shared.LiftTaskCfg):
    actions: ActionsCfg = ActionsCfg()
    commands: CommandsCfg = CommandsCfg()
    quantities: QuantitiesCfg = QuantitiesCfg()
    observations: ObservationsCfg = ObservationsCfg()
    rewards: RewardsCfg = RewardsCfg()
    events: EventsCfg = EventsCfg()


@configclass
class YamLiftEnvCfg(LiftEnvCfg):
    sim: sim_utils.SimulationCfg = sim_utils.SimulationCfg(dt=SIM_DT, render_interval=DECIMATION, physics=PHYSICS)
    scene: YamLiftSceneCfg = YamLiftSceneCfg(num_envs=4096, env_spacing=2.0)
    task: YamLiftTaskCfg = YamLiftTaskCfg()
