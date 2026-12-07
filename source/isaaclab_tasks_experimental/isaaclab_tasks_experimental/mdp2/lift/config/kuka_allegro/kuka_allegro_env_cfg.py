# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Kuka Allegro lift: grasp an object from a table and carry it to a commanded position."""

from isaaclab_experimental import mdp2
from isaaclab_experimental.mdp2 import mdp
from isaaclab_ov.physics import OvPhysxCfg

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.utils import configclass, replace

from isaaclab_assets.robots.kuka_allegro import KUKA_ALLEGRO_CFG, KUKA_ALLEGRO_FRICTION_REPLACEMENTS

from ... import mdp as lift
from ...clearance import slab_clearance
from ...lift_env_cfg import (
    DECIMATION,
    LIFT_TASK,
    RESET_STATE_GENERATOR,
    SIM_DT,
    LiftEnvCfg,
    LiftPhysicsCfg,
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

GOAL_RANGE = ((-0.7, -0.3), (-0.25, 0.25), (0.55, 0.95))
"""Ranges of the commanded object position x, y, and z in the robot's root frame [m]."""

hand = robot.bodies("palm_link", ".*_tip")
thumb = fingertip_contacts.bodies("thumb_link_3")
fingers = fingertip_contacts.bodies("(index|middle|ring)_link_3")


@configclass
class KukaAllegroLiftSceneCfg(LiftSceneCfg):
    """A Kuka arm with an Allegro hand next to a table with one of 16 objects, and object contacts on the fingertips."""

    robot: ArticulationCfg = replace(KUKA_ALLEGRO_CFG, prim_path="{ENV_REGEX_NS}/Robot")
    fingertip_contacts = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/ee_link/(index|middle|ring|thumb)_link_3",
        filter_prim_paths_expr=["{ENV_REGEX_NS}/Object"],
    )


@configclass
class KukaAllegroLiftPhysicsCfg(LiftPhysicsCfg):
    """Physics presets of the Kuka Allegro lift task, with the asset's joint friction migration."""

    ovphysx: OvPhysxCfg = replace(
        LiftPhysicsCfg().ovphysx, legacy_joint_friction_replacements=KUKA_ALLEGRO_FRICTION_REPLACEMENTS
    )


GENERATOR = replace(
    RESET_STATE_GENERATOR,
    observations={
        "descriptor": {
            "grasp_travel_distance": mdp2.Observation(
                lift.grasp_travel_distance,
                inputs={
                    "body_link_pose_w": robot.body_link_pose_w,
                    "body_ids": hand,
                    "root_link_pose_w": robot.root_link_pose_w,
                    "object_pose_w": target.root_link_pose_w,
                },
                params={"goal_center": tuple((low + high) / 2 for low, high in GOAL_RANGE)},
            ),
        },
    },
    terminations={
        **RESET_STATE_GENERATOR.terminations,
        "robot_table_clearance": mdp2.Termination(
            slab_clearance,
            inputs={
                "robot": robot,
                "target": target,
                "body_link_pose_w": robot.body_link_pose_w,
                # Everything but the arm's base, which stands on the ground; finger links are also *_link_N.
                "body_ids": robot.bodies("(?!iiwa7_link_0$).*"),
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
        **RESET_STATE_GENERATOR.events,
        "reset_robot_joints": mdp2.Event(
            mdp.reset_joints,
            inputs={**joint_limits, "joint_ids": joints},
            outputs=robot_state,
            params={"offset": ((-0.5, 0.5), (0.0, 0.0))},
        ),
        "reset_robot_wrist_joint": mdp2.Event(
            mdp.reset_joints,
            inputs={**joint_limits, "joint_ids": robot.joints("iiwa7_joint_7")},
            outputs=robot_state,
            params={"offset": ((-3.0, 3.0), (0.0, 0.0))},
        ),
        # A quarter of the generated states start with the object at the palm, whose pose the joint resets changed: the
        # scene commits them first, since the palm pose is derived from the joint state.
        "reset_object_to_target": mdp2.Event(
            lift.reset_to_target,
            inputs={"body_link_pose_w": robot.body_link_pose_w, "body_ids": robot.bodies("palm_link")},
            outputs=object_state,
            params={"position_range": ((0.03, 0.07), (-0.04, 0.04), (0.02, 0.08)), "probability": 0.25},
        ),
    },
)
"""The reset states of the Kuka Allegro, spread over how far the hand and then the object travel."""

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
            inputs={"joint_vel": robot.joint_vel, "joint_vel_limits": robot.soft_joint_vel_limits, "joint_ids": joints},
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
    },
    events={
        **with_reset_states(LIFT_TASK, GENERATOR),
        # The armature sets the effort-to-inertia ratio, so this randomizes how fast the fingers close.
        "finger_closing_speed": mdp2.Event(
            mdp.randomize_joint_parameters,
            mode=mdp2.EventMode.STARTUP,
            inputs={"asset": robot, "joint_ids": robot.joints("(index|middle|ring|thumb)_joint_(0|1|2|3)")},
            params={
                "armature_distribution_params": (0.1, 1.0),
                "operation": "scale",
                "distribution": "log_uniform",
            },
        ),
    },
)


@configclass
class KukaAllegroLiftEnvCfg(LiftEnvCfg):
    """Configuration of the Kuka Allegro lift environment."""

    sim: sim_utils.SimulationCfg = sim_utils.SimulationCfg(
        dt=SIM_DT, render_interval=DECIMATION, physics=KukaAllegroLiftPhysicsCfg()
    )
    scene: KukaAllegroLiftSceneCfg = KukaAllegroLiftSceneCfg(num_envs=4096, env_spacing=3)
    task: mdp2.TaskCfg = TASK
