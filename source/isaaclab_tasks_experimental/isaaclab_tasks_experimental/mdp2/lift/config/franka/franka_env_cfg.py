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

from isaaclab_tasks.core.lift.config.franka.franka_env_cfg import FRANKA_PANDA_LIFT_CFG
from isaaclab_tasks.utils import preset

from ... import mdp as lift
from ...clearance import slab_clearance
from ...lift_env_cfg import (
    LIFT_TASK,
    OBJECT_PHYSICS,
    RESET_STATE_GENERATOR,
    LiftEnvCfg,
    LiftSceneCfg,
    fingertip_contacts,
    grasp,
    joint_limits,
    joints,
    noise,
    object_state,
    robot,
    robot_state,
    scene,
    target,
    with_reset_states,
)

GOAL_RANGE = ((0.3, 0.7), (-0.25, 0.25), (0.55, 0.95))
"""Ranges of the commanded object position x, y, and z in the robot's root frame [m], which faces the table."""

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
"""The objects the gripper can hold, with their finger openings [m] and orientations in the hand frame [xyzw]."""

arm = robot.joints("panda_joint.*")
gripper = robot.joints("panda_finger_joint.*")
hand = robot.bodies(".*finger")
thumb = fingertip_contacts.bodies("panda_leftfinger")
fingers = fingertip_contacts.bodies("panda_rightfinger")

# The motion penalties grow a thousandfold with the curriculum's difficulty, which MDP1 ramps from the start.
fraction = mdp2.term_state("events.adr", "fraction")
motion_penalty = {"weight": -0.1, "scale": mdp2.quantities.motion_penalty_scale}


@configclass
class FrankaLiftSceneCfg(LiftSceneCfg):
    """A Franka next to a table with one of 8 objects it can grasp, and object contacts on its fingers."""

    robot: ArticulationCfg = replace(
        FRANKA_PANDA_LIFT_CFG,
        prim_path="{ENV_REGEX_NS}/Robot",
        spawn=replace(
            FRANKA_PANDA_LIFT_CFG.spawn,
            variants={
                **FRANKA_PANDA_LIFT_CFG.spawn.variants,
                "Physics": preset(default="mujoco", ovphysx="physx"),
            },
            activate_contact_sensors=True,
        ),
        # The base turns 180 degrees about z to face the table.
        init_state=replace(FRANKA_PANDA_LIFT_CFG.init_state, rot=(0.0, 0.0, 1.0, 0.0)),
    )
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
                # Everything but the arm's base, which stands on the ground.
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
            inputs={**joint_limits, "joint_ids": arm},
            outputs=robot_state,
            params={"offset": ((-0.5, 0.5), (0.0, 0.0))},
        ),
        "reset_robot_wrist_joint": mdp2.Event(
            mdp.reset_joints,
            inputs={**joint_limits, "joint_ids": robot.joints("panda_joint7")},
            outputs=robot_state,
            params={"offset": ((-3.0, 3.0), (0.0, 0.0))},
        ),
        # The fingers are one mechanical joint: independent draws would break the constraint that couples them.
        "reset_gripper_width": mdp2.Event(
            lift.reset_joints_shared_offset,
            inputs={
                "default_joint_pos": robot.default_joint_pos,
                "soft_joint_pos_limits": robot.soft_joint_pos_limits,
                "joint_ids": gripper,
            },
            outputs=robot_state,
            params={"position_range": (-0.04, 0.0)},
        ),
        "reset_object": RESET_STATE_GENERATOR.events["reset_object"],
        # Three quarters of the generated states start with the object between the fingers, aligned to grasp, 10 cm
        # along the hand's z axis. The rest start on the table, so that success counts table picks too.
        "reset_object_to_target": mdp2.Event(
            lift.reset_to_grasp,
            inputs={
                "body_link_pose_w": robot.body_link_pose_w,
                "body_ids": robot.bodies("panda_hand"),
                "joint_ids": gripper,
            },
            outputs={**robot_state, **object_state},
            params={
                "grasps": GRASPS,
                "position_range": ((-0.002, 0.002), (-0.002, 0.002), (0.1, 0.1)),
                "probability": 0.75,
            },
        ),
    },
)
"""The reset states of the Franka, taken as harvested: spreading them would discard the starts near a grasp."""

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
        # The left finger plays the thumb.
        "thumb_force": mdp2.Quantity(
            lift.max_contact_force,
            inputs={"normal_force_matrix_w": fingertip_contacts.normal_force_matrix_w, "body_ids": thumb},
        ),
        "finger_force": mdp2.Quantity(
            lift.max_contact_force,
            inputs={"normal_force_matrix_w": fingertip_contacts.normal_force_matrix_w, "body_ids": fingers},
        ),
        # The arm's speed limits are the policy's, not the solver's: only twice the solver's is unstable physics.
        "abnormal_robot": mdp2.Quantity(
            lift.abnormal_robot,
            inputs={"joint_vel": robot.joint_vel, "joint_vel_limits": robot.joint_vel_limits, "joint_ids": arm},
            params={"factor": 2.0},
        ),
        "motion_penalty_scale": mdp2.Quantity(
            mdp.interpolate, inputs={"fraction": fraction}, params={"initial": 1e-3, "final": 1.0}, record=True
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
                **grasp,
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
        # The finger closing speed owns the fingers' damping: the arm's randomization would cancel the grip force.
        "joint_stiffness_and_damping": replace(
            LIFT_TASK.events["joint_stiffness_and_damping"], inputs={"asset": robot, "joint_ids": arm}
        ),
        # Closing speed is stiffness * action scale / damping: dampings from the actuator's to 0.01 m/s. The driven
        # finger only, since damping the mimic finger drags the pair asymmetrically.
        "finger_closing_speed": mdp2.Event(
            mdp.randomize_actuator_gains,
            mode=mdp2.EventMode.STARTUP,
            inputs={"asset": robot, "joint_ids": robot.joints("panda_finger_joint1")},
            params={
                "damping_distribution_params": (
                    0.0,
                    FRANKA_PANDA_LIFT_CFG.actuators["panda_hand"].stiffness * 0.1 / 0.01
                    - FRANKA_PANDA_LIFT_CFG.actuators["panda_hand"].damping,
                ),
                "operation": "add",
            },
        ),
    },
)


@configclass
class FrankaLiftEnvCfg(LiftEnvCfg):
    """Configuration of the Franka lift environment."""

    scene: FrankaLiftSceneCfg = FrankaLiftSceneCfg(num_envs=4096, env_spacing=3)
    task: mdp2.TaskCfg = TASK

    def play_mode(self):
        """Play at the gripper's datasheet speed: the hand's damping caps closing at 0.2 m/s."""
        super().play_mode()
        self.task = replace(self.task, events={**self.task.events, "finger_closing_speed": None})
