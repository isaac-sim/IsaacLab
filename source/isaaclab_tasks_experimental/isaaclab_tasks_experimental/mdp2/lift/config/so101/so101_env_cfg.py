# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""SO-101 lift: grasp a 3 cm cube from a table with a single-jaw gripper and carry it to a commanded position."""

from isaaclab_experimental import mdp2
from isaaclab_experimental.mdp2 import mdp
from isaaclab_newton.sim.schemas import MujocoCollisionCfg, NewtonCollisionCfg
from isaaclab_ov.sim.spawners.materials import PhysxRigidBodyMaterialCfg

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg, RigidObjectCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.utils import configclass, replace

from isaaclab_tasks.utils import preset

from isaaclab_assets.robots import SO101_CFG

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
    noise,
    reset_bank,
    robot,
    target,
)

# Center of the cube held between the jaws, and of a pre-grasp 3 mm clear of the static jaw, in the gripper's frame.
GRASP_CENTER = (0.0071, -0.0002, -0.110)
PREGRASP_CENTER = (0.0101, -0.0002, -0.110)

SO101_CUBE = replace(
    CUBE,
    size=(0.03, 0.03, 0.03),
    mass_props=sim_utils.MassCfg(mass=0.05),
    # A softer contact lets the jaw sink into the small cube, and the rotating jaw then squeezes it out.
    physics_material=PhysxRigidBodyMaterialCfg(
        static_friction=0.5, compliant_contact_stiffness=1.0e5, compliant_contact_damping=100.0
    ),
    collision_props=[*CUBE.collision_props, MujocoCollisionCfg(priority=1, solref=(0.01, 1.0))],
)

arm = robot.joints("shoulder_.*", "elbow_flex", "wrist_.*")
gripper = robot.joints("gripper")
jaws = robot.bodies("gripper", "moving_jaw_so101_v1")
thumb = fingertip_contacts.bodies("gripper")
fingers = fingertip_contacts.bodies("moving_jaw_so101_v1")


@configclass
class SO101LiftSceneCfg(LiftSceneCfg):
    robot: ArticulationCfg = replace(
        SO101_CFG,
        prim_path="{ENV_REGEX_NS}/Robot",
        spawn=replace(
            SO101_CFG.spawn,
            variants={**SO101_CFG.spawn.variants, "Physics": preset(default="physics", ovphysx="physx")},
            make_uninstanceable=True,
            collision_props={
                "/(gripper|moving_jaw_so101_v1)/collisions/.*": [NewtonCollisionCfg(contact_margin=0.0015)]
            },
        ),
        # A stiff jaw saturates its effort limit on a small error and squeezes the cube out.
        actuators={
            "arm": ImplicitActuatorCfg(
                joint_names_expr=["shoulder_.*", "elbow_flex", "wrist_.*"], stiffness=None, damping=None
            ),
            "gripper": ImplicitActuatorCfg(joint_names_expr=["gripper"], stiffness=20.0, damping=1.0),
        },
        init_state=replace(SO101_CFG.init_state, pos=(-0.16, 0.2, 0.22492), rot=(0.0, 0.0, -(2**-0.5), 2**-0.5)),
    )
    object: RigidObjectCfg = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Object",
        spawn=SO101_CUBE,
        init_state=RigidObjectCfg.InitialStateCfg(pos=(-0.43, 0.2, 0.272)),
    )
    fingertip_contacts = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/(gripper|moving_jaw_so101_v1)",
        filter_prim_paths_expr=["{ENV_REGEX_NS}/Object"],
    )


@configclass
class SO101LiftPhysicsCfg(LiftPhysicsCfg):
    # Pyramidal friction cones at unit impedance ratio let a held cube slip out of the rotating jaw.
    newton_mjwarp = replace(
        LiftPhysicsCfg().newton_mjwarp,
        solver_cfg=replace(LiftPhysicsCfg().newton_mjwarp.solver_cfg, cone="elliptic", impratio=100.0),
    )
    default = newton_mjwarp


GENERATOR = mdp2.TaskCfg(
    events={
        "reset_object": replace(
            RESET_OBJECT,
            params={
                **RESET_OBJECT.params,
                "pose_range": ((-0.025, 0.025), (-0.025, 0.025), (0.0, 0.0), (0.0, 0.0), (0.0, 0.0), (-0.785, 0.785)),
            },
        ),
        "reset_robot_joints": mdp2.Event(
            mdp.reset_joints,
            inputs={
                "default_joint_pos": robot.default_joint_pos,
                "default_joint_vel": robot.default_joint_vel,
                "soft_joint_pos_limits": robot.soft_joint_pos_limits,
                "soft_joint_vel_limits": robot.soft_joint_vel_limits,
                "joint_ids": robot.joints("shoulder_.*", "elbow_flex", "wrist_flex", "gripper"),
            },
            outputs={"joint_pos": robot.joint_pos, "joint_vel": robot.joint_vel},
            params={"offset": ((-0.2, 0.2), (0.0, 0.0))},
        ),
        "reset_robot_wrist_joint": mdp2.Event(
            mdp.reset_joints,
            inputs={
                "default_joint_pos": robot.default_joint_pos,
                "default_joint_vel": robot.default_joint_vel,
                "soft_joint_pos_limits": robot.soft_joint_pos_limits,
                "soft_joint_vel_limits": robot.soft_joint_vel_limits,
                "joint_ids": robot.joints("wrist_roll"),
            },
            outputs={"joint_pos": robot.joint_pos, "joint_vel": robot.joint_vel},
            params={"offset": ((-0.5, 0.5), (0.0, 0.0))},
        ),
        # Most episodes start with the cube between the open jaws: random actions rarely close the small jaw on it.
        "reset_object_to_grasp": mdp2.Event(
            reset.reset_to_grasp,
            inputs={
                "body_link_pose_w": robot.body_link_pose_w,
                "body_ids": robot.bodies("gripper"),
                "joint_ids": gripper,
            },
            outputs={
                "joint_pos": robot.joint_pos,
                "joint_vel": robot.joint_vel,
                "object_pose_w": target.root_link_pose_w,
                "object_vel_w": target.root_com_vel_w,
            },
            params={
                "grasps": ((SO101_CUBE, 0.26, (0.0, 0.0, 0.0, 1.0)),),
                "position_range": tuple((center - 0.002, center + 0.002) for center in PREGRASP_CENTER),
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
                "pose_range": ((-0.025, 0.025), (-0.295, -0.245), (0.15, 0.2), (0.0, 0.0), (0.0, 0.0), (0.0, 0.0)),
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
        # The jaw's speed spikes on contact: only the arm's ends the episode.
        "abnormal_robot": mdp2.Quantity(
            lift.abnormal_robot,
            inputs={"joint_vel": robot.joint_vel, "joint_vel_limits": robot.soft_joint_vel_limits, "joint_ids": arm},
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
                    "body_ids": jaws,
                },
                noise=noise(0.01),
                clip=(-2.0, 2.0),
                history_length=5,
            ),
        },
    },
    rewards={
        **LIFT_TASK.rewards,
        # Both jaw origins are 8-10 cm from the grasp, and random actions rarely touch the small cube: reaching is
        # measured from the grasp point and paid in full before contact.
        "fingers_to_object": mdp2.Reward(
            lift.object_ee_distance,
            inputs={
                "body_link_pose_w": robot.body_link_pose_w,
                "body_ids": robot.bodies("gripper"),
                "object_pose_w": target.root_link_pose_w,
                "thumb_force": mdp2.quantities.thumb_force,
                "finger_force": mdp2.quantities.finger_force,
            },
            params={"std": 0.1, "contact_threshold": 1.0, "offset": GRASP_CENTER, "no_contact_scale": 1.0},
            weight=0.5,
        ),
        "good_finger_contact": replace(LIFT_TASK.rewards["good_finger_contact"], weight=0.75),
    },
    terminations={
        **LIFT_TASK.terminations,
        "object_out_of_bound": replace(
            LIFT_TASK.terminations["object_out_of_bound"],
            params={
                "in_bound_range": ((-0.65, 0.25), (-0.25, 0.65), (0.2, 0.75)),
                "final_in_bound_range": ((-0.65, 0.25), (-0.25, 0.65), (0.2, 0.75)),
            },
        ),
    },
    events={
        **LIFT_TASK.events,
        "finger_closing_speed": None,
        "reset": reset_bank(GENERATOR),
    },
)


@configclass
class SO101LiftEnvCfg(LiftEnvCfg):
    sim: sim_utils.SimulationCfg = sim_utils.SimulationCfg(
        dt=SIM_DT, render_interval=DECIMATION, physics=SO101LiftPhysicsCfg()
    )
    scene: SO101LiftSceneCfg = SO101LiftSceneCfg(num_envs=4096, env_spacing=2.0)
    task: mdp2.TaskCfg = TASK
