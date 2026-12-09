# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Franka lift: grasp an object from a table with a parallel gripper and carry it to a commanded position."""

from isaaclab_experimental import mdp2
from isaaclab_experimental.mdp2 import mdp

from isaaclab.assets import ArticulationCfg, RigidObjectCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.sim import MeshCapsuleCfg, MeshCuboidCfg, MeshSphereCfg
from isaaclab.utils import configclass, replace

from isaaclab_tasks.utils import preset

from isaaclab_assets.robots import FRANKA_PANDA_CFG

from ... import mdp as lift
from ...clearance import slab_clearance
from ...lift_env_cfg import (
    LIFT_TASK,
    OBJECT_PHYSICS,
    RESET_STATE_GENERATOR,
    LiftEnvCfg,
    LiftSceneCfg,
    fingertip_contacts,
    fraction,
    joints,
    noise,
    robot,
    scene,
    target,
    with_reset_states,
)

FRANKA_ROBOT_CFG = replace(
    FRANKA_PANDA_CFG,
    prim_path="{ENV_REGEX_NS}/Robot",
    spawn=replace(
        FRANKA_PANDA_CFG.spawn,
        variants={**FRANKA_PANDA_CFG.spawn.variants, "Physics": preset(default="mujoco", ovphysx="physx")},
        activate_contact_sensors=True,
    ),
    init_state=replace(FRANKA_PANDA_CFG.init_state, rot=(0.0, 0.0, 1.0, 0.0)),
    actuators={
        "panda_arm": replace(
            FRANKA_PANDA_CFG.actuators["panda_arm"],
            actuator_velocity_limit={"panda_joint[1-4]": 2.175, "panda_joint[5-7]": 2.61},
            stiffness={"panda_joint[1-4]": 600.0, "panda_joint5": 250.0, "panda_joint6": 150.0, "panda_joint7": 50.0},
            damping={"panda_joint[1-4]": 50.0, "panda_joint5": 30.0, "panda_joint6": 25.0, "panda_joint7": 15.0},
            armature={"panda_joint[1-2]": 0.6057, "panda_joint[3-4]": 0.4625, "panda_joint[5-7]": 0.2055},
        ),
        "panda_hand": replace(
            FRANKA_PANDA_CFG.actuators["panda_hand"],
            joint_effort_limit=70.0,
            actuator_velocity_limit=0.2,
            joint_velocity_limit=2.0,
            stiffness=350.0,
            damping=175.0,
            armature=0.1,
        ),
        "panda_finger2_passive": replace(
            FRANKA_PANDA_CFG.actuators["panda_finger2_passive"],
            joint_effort_limit=1.0,
            actuator_velocity_limit=0.2,
            joint_velocity_limit=2.0,
            armature=0.1,
        ),
    },
)

GOAL_RANGE = ((0.3, 0.7), (-0.25, 0.25), (0.55, 0.95))

GRASPS = (
    (MeshCuboidCfg(size=(0.05, 0.05, 0.05), **OBJECT_PHYSICS), 0.026, (0.0, 0.0, 0.0, 1.0)),
    (MeshCuboidCfg(size=(0.025, 0.05, 0.05), **OBJECT_PHYSICS), 0.026, (0.0, 0.0, 0.0, 1.0)),
    (MeshCuboidCfg(size=(0.025, 0.025, 0.05), **OBJECT_PHYSICS), 0.0135, (0.0, 0.0, 0.0, 1.0)),
    (MeshCuboidCfg(size=(0.01, 0.05, 0.05), **OBJECT_PHYSICS), 0.026, (0.0, 0.0, 0.0, 1.0)),
    (MeshSphereCfg(radius=0.02, **OBJECT_PHYSICS), 0.021, (0.0, 0.0, 0.0, 1.0)),
    (MeshCapsuleCfg(radius=0.025, height=0.1, **OBJECT_PHYSICS), 0.026, (0.0, 2.0**-0.5, 0.0, 2.0**-0.5)),
    (MeshCapsuleCfg(radius=0.025, height=0.2, **OBJECT_PHYSICS), 0.026, (0.0, 2.0**-0.5, 0.0, 2.0**-0.5)),
    (MeshCapsuleCfg(radius=0.01, height=0.2, **OBJECT_PHYSICS), 0.011, (0.0, 2.0**-0.5, 0.0, 2.0**-0.5)),
)

arm = robot.joints("panda_joint.*")
gripper = robot.joints("panda_finger_joint.*")
hand = robot.bodies(".*finger")
thumb = fingertip_contacts.bodies("panda_leftfinger")
fingers = fingertip_contacts.bodies("panda_rightfinger")
motion_penalty = {"weight": -0.1, "scale": mdp2.quantities.motion_penalty_scale}


@configclass
class FrankaLiftSceneCfg(LiftSceneCfg):
    robot: ArticulationCfg = FRANKA_ROBOT_CFG
    object: RigidObjectCfg = replace(
        LiftSceneCfg().object,
        spawn=replace(LiftSceneCfg().object.spawn, assets_cfg=[shape for shape, _, _ in GRASPS]),
    )
    fingertip_contacts = ContactSensorCfg(
        prim_path=(
            "{ENV_REGEX_NS}/Robot/Geometry/panda_link0/panda_link1/panda_link2/panda_link3/panda_link4/panda_link5"
            "/panda_link6/panda_link7/panda_hand/panda_(left|right)finger"
        ),
        filter_prim_paths_expr=["{ENV_REGEX_NS}/Object"],
    )


GENERATOR = replace(
    RESET_STATE_GENERATOR,
    terminations={
        **RESET_STATE_GENERATOR.terminations,
        "robot_table_clearance": mdp2.Termination(
            slab_clearance,
            inputs={
                "robot": robot,
                "target": target,
                "body_link_pose_w": robot.body_link_pose_w,
                "body_ids": robot.bodies("panda_link[1-7]", "panda_hand", ".*finger"),
                "object_pose_w": target.root_link_pose_w,
                "env_origins": scene.env_origins,
            },
            params={
                "obstacle_slabs": (((-0.95, -0.15), (-0.75, 0.75), 0.255), (None, None, 0.0)),
                "min_clearance": 0.02,
            },
        ),
    },
    events={
        "reset_robot_joints": mdp2.Event(
            mdp.reset_joints,
            inputs={
                "default_joint_pos": robot.default_joint_pos,
                "default_joint_vel": robot.default_joint_vel,
                "soft_joint_pos_limits": robot.soft_joint_pos_limits,
                "soft_joint_vel_limits": robot.soft_joint_vel_limits,
                "joint_ids": arm,
            },
            outputs={"joint_pos": robot.joint_pos, "joint_vel": robot.joint_vel},
            params={"offset": ((-0.5, 0.5), (0.0, 0.0))},
        ),
        "reset_robot_wrist_joint": mdp2.Event(
            mdp.reset_joints,
            inputs={
                "default_joint_pos": robot.default_joint_pos,
                "default_joint_vel": robot.default_joint_vel,
                "soft_joint_pos_limits": robot.soft_joint_pos_limits,
                "soft_joint_vel_limits": robot.soft_joint_vel_limits,
                "joint_ids": robot.joints("panda_joint7"),
            },
            outputs={"joint_pos": robot.joint_pos, "joint_vel": robot.joint_vel},
            params={"offset": ((-3.0, 3.0), (0.0, 0.0))},
        ),
        "reset_gripper_width": mdp2.Event(
            lift.reset_joints_shared_offset,
            inputs={
                "default_joint_pos": robot.default_joint_pos,
                "soft_joint_pos_limits": robot.soft_joint_pos_limits,
                "joint_ids": gripper,
            },
            outputs={"joint_pos": robot.joint_pos, "joint_vel": robot.joint_vel},
            params={"position_range": (-0.04, 0.0)},
        ),
        "reset_object": RESET_STATE_GENERATOR.events["reset_object"],
        "reset_object_to_target": mdp2.Event(
            lift.reset_to_grasp,
            inputs={
                "body_link_pose_w": robot.body_link_pose_w,
                "body_ids": robot.bodies("panda_hand"),
                "joint_ids": gripper,
            },
            outputs={
                "joint_pos": robot.joint_pos,
                "joint_vel": robot.joint_vel,
                "object_pose_w": target.root_link_pose_w,
                "object_vel_w": target.root_com_vel_w,
            },
            params={
                "grasps": GRASPS,
                "position_range": ((-0.002, 0.002), (-0.002, 0.002), (0.1, 0.1)),
                "probability": 0.75,
            },
        ),
    },
)

TASK = replace(
    LIFT_TASK,
    commands={
        "object_pose": mdp2.Command(
            mdp.uniform_pose_command,
            resampling_time_range=(4.0, 6.0),
            params={
                "pose_range": (*GOAL_RANGE, (-3.14, 3.14), (-3.14, 3.14), (0.0, 0.0)),
                "make_quat_unique": False,
            },
        ),
    },
    quantities={
        **LIFT_TASK.quantities,
        "thumb_force": mdp2.Quantity(
            lift.max_contact_force,
            inputs={"normal_force_matrix_w": fingertip_contacts.normal_force_matrix_w, "body_ids": thumb},
        ),
        "finger_force": mdp2.Quantity(
            lift.max_contact_force,
            inputs={"normal_force_matrix_w": fingertip_contacts.normal_force_matrix_w, "body_ids": fingers},
        ),
        "abnormal_robot": mdp2.Quantity(
            lift.abnormal_robot,
            inputs={"joint_vel": robot.joint_vel, "joint_vel_limits": robot.joint_vel_limits, "joint_ids": arm},
            params={"factor": 2.0},
        ),
        "motion_penalty_scale": mdp2.Quantity(
            mdp.interpolate,
            inputs={"fraction": fraction},
            params={"initial": 1e-3, "final": 1.0},
            record="Curriculum/motion_penalty_scale",
        ),
    },
    observations={
        **LIFT_TASK.observations,
        "proprio": {
            **LIFT_TASK.observations["proprio"],
            "hand_tips_state_b": mdp2.Observation(
                lift.body_state_b,
                inputs={
                    "body_link_pose_w": robot.body_link_pose_w,
                    "root_link_pose_w": robot.root_link_pose_w,
                    "body_ids": hand,
                },
                noise=noise(0.01),
                clip=(-2.0, 2.0),
                history_length=5,
            ),
        },
    },
    rewards={
        **LIFT_TASK.rewards,
        "fingers_to_object": mdp2.Reward(
            lift.object_ee_distance,
            inputs={
                "body_link_pose_w": robot.body_link_pose_w,
                "body_ids": hand,
                "object_pose_w": target.root_link_pose_w,
                "thumb_force": mdp2.quantities.thumb_force,
                "finger_force": mdp2.quantities.finger_force,
            },
            params={"std": 0.4, "contact_threshold": 1.0},
            weight=0.05,
        ),
        "good_finger_contact": replace(LIFT_TASK.rewards["good_finger_contact"], weight=0.75),
        "action_rate": mdp2.Reward(mdp.action_rate_l2, inputs={"actions": mdp2.last_action}, **motion_penalty),
        "joint_vel": mdp2.Reward(
            mdp.joint_vel_l2, inputs={"joint_vel": robot.joint_vel, "joint_ids": joints}, **motion_penalty
        ),
    },
    events={
        **with_reset_states(LIFT_TASK, GENERATOR),
        "joint_stiffness_and_damping": replace(
            LIFT_TASK.events["joint_stiffness_and_damping"], inputs={"asset": robot, "joint_ids": arm}
        ),
        "finger_closing_speed": mdp2.Event(
            mdp.randomize_actuator_gains,
            mode=mdp2.EventMode.STARTUP,
            inputs={"asset": robot, "joint_ids": robot.joints("panda_finger_joint1")},
            params={
                "damping_distribution_params": (
                    0.0,
                    FRANKA_ROBOT_CFG.actuators["panda_hand"].stiffness * 0.1 / 0.01
                    - FRANKA_ROBOT_CFG.actuators["panda_hand"].damping,
                ),
                "operation": "add",
            },
        ),
    },
)


@configclass
class FrankaLiftEnvCfg(LiftEnvCfg):
    scene: FrankaLiftSceneCfg = FrankaLiftSceneCfg(num_envs=4096, env_spacing=3)
    task: mdp2.TaskCfg = TASK

    def play_mode(self) -> None:
        super().play_mode()
        self.task = replace(self.task, events={**self.task.events, "finger_closing_speed": None})
