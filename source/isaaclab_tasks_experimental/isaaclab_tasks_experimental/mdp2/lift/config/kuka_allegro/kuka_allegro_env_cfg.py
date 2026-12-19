# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Kuka Allegro lift: grasp one of many objects from a table and carry it to a commanded position.

Unlike the cube of the parallel grippers, the hand lifts heterogeneous shapes, which it sees as point clouds, from
start states of a reset bank that rejects draws where the hand, the object, and the table overlap.
"""

from isaaclab_experimental import mdp2
from isaaclab_experimental.mdp2 import mdp

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, RigidObjectCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.sim import MeshCapsuleCfg, MeshConeCfg, MeshCuboidCfg, MeshSphereCfg
from isaaclab.utils import configclass, replace

from isaaclab_assets.robots.kuka_allegro import KUKA_ALLEGRO_CFG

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
    joints,
    noise,
    reset_bank,
    robot,
    scene,
    target,
)

GOAL_RANGE = ((-0.7, -0.3), (-0.25, 0.25), (0.55, 0.95))
SHAPE_PHYSICS = {"physics_material": CUBE.physics_material, "collision_props": CUBE.collision_props[1:]}

hand = robot.bodies("palm_link", ".*_tip")
thumb = fingertip_contacts.bodies("thumb_link_3")
fingers = fingertip_contacts.bodies("(index|middle|ring)_link_3")


@configclass
class KukaAllegroLiftSceneCfg(LiftSceneCfg):
    robot: ArticulationCfg = replace(KUKA_ALLEGRO_CFG, prim_path="{ENV_REGEX_NS}/Robot")
    object: RigidObjectCfg = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Object",
        spawn=sim_utils.MultiAssetSpawnerCfg(
            assets_cfg=[
                MeshCuboidCfg(size=(0.05, 0.1, 0.1), **SHAPE_PHYSICS),
                MeshCuboidCfg(size=(0.05, 0.05, 0.1), **SHAPE_PHYSICS),
                MeshCuboidCfg(size=(0.025, 0.1, 0.1), **SHAPE_PHYSICS),
                MeshCuboidCfg(size=(0.025, 0.05, 0.1), **SHAPE_PHYSICS),
                MeshCuboidCfg(size=(0.025, 0.025, 0.1), **SHAPE_PHYSICS),
                MeshCuboidCfg(size=(0.01, 0.1, 0.1), **SHAPE_PHYSICS),
                MeshSphereCfg(radius=0.05, **SHAPE_PHYSICS),
                MeshSphereCfg(radius=0.025, **SHAPE_PHYSICS),
                MeshCapsuleCfg(radius=0.04, height=0.025, **SHAPE_PHYSICS),
                MeshCapsuleCfg(radius=0.04, height=0.01, **SHAPE_PHYSICS),
                MeshCapsuleCfg(radius=0.04, height=0.1, **SHAPE_PHYSICS),
                MeshCapsuleCfg(radius=0.025, height=0.1, **SHAPE_PHYSICS),
                MeshCapsuleCfg(radius=0.025, height=0.2, **SHAPE_PHYSICS),
                MeshCapsuleCfg(radius=0.01, height=0.2, **SHAPE_PHYSICS),
                MeshConeCfg(radius=0.05, height=0.1, **SHAPE_PHYSICS),
                MeshConeCfg(radius=0.025, height=0.1, **SHAPE_PHYSICS),
            ],
            rigid_props=CUBE.rigid_props,
            collision_props=[
                sim_utils.UsdPhysicsCollisionCfg(),
                sim_utils.UsdPhysicsMeshCollisionCfg(mesh_approximation_name="convexHull"),
            ],
            mass_props=CUBE.mass_props,
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(-0.55, 0.1, 0.35)),
    )
    fingertip_contacts = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/ee_link/(index|middle|ring|thumb)_link_3",
        filter_prim_paths_expr=["{ENV_REGEX_NS}/Object"],
    )


@configclass
class GeneratorDescriptorCfg:
    grasp_travel_distance = mdp2.Observation(
        reset.grasp_travel_distance,
        inputs={
            "body_link_pose_w": robot.body_link_pose_w,
            "body_ids": hand,
            "root_link_pose_w": robot.root_link_pose_w,
            "object_pose_w": target.root_link_pose_w,
        },
        params={"goal_center": tuple((low + high) / 2 for low, high in GOAL_RANGE)},
    )


@configclass
class GeneratorObservationsCfg:
    descriptor: GeneratorDescriptorCfg = GeneratorDescriptorCfg()


@configclass
class GeneratorTerminationsCfg:
    object_robot_clearance = mdp2.Termination(
        reset.mesh_clearance,
        inputs={
            "robot": robot,
            "target": target,
            "body_link_pose_w": robot.body_link_pose_w,
            "body_ids": robot.bodies(".*"),
            "object_pose_w": target.root_link_pose_w,
        },
        params={"min_clearance": 0.0},
    )
    robot_table_clearance = mdp2.Termination(
        reset.slab_clearance,
        inputs={
            "robot": robot,
            "target": target,
            "body_link_pose_w": robot.body_link_pose_w,
            "body_ids": robot.bodies("(?!iiwa7_link_0$).*"),
            "object_pose_w": target.root_link_pose_w,
            "env_origins": scene.env_origins,
        },
        params={
            "obstacle_slabs": (((-0.95, -0.15), (-0.75, 0.75), 0.255), (None, None, 0.0)),
            "min_clearance": 0.02,
        },
    )


@configclass
class GeneratorEventsCfg:
    reset_robot_joints = mdp2.Event(
        mdp.reset_joints,
        inputs={
            "default_joint_pos": robot.default_joint_pos,
            "default_joint_vel": robot.default_joint_vel,
            "soft_joint_pos_limits": robot.soft_joint_pos_limits,
            "soft_joint_vel_limits": robot.soft_joint_vel_limits,
            "joint_ids": joints,
        },
        outputs={"joint_pos": robot.joint_pos, "joint_vel": robot.joint_vel},
        params={"offset": ((-0.5, 0.5), (0.0, 0.0))},
    )
    reset_robot_wrist_joint = mdp2.Event(
        mdp.reset_joints,
        inputs={
            "default_joint_pos": robot.default_joint_pos,
            "default_joint_vel": robot.default_joint_vel,
            "soft_joint_pos_limits": robot.soft_joint_pos_limits,
            "soft_joint_vel_limits": robot.soft_joint_vel_limits,
            "joint_ids": robot.joints("iiwa7_joint_7"),
        },
        outputs={"joint_pos": robot.joint_pos, "joint_vel": robot.joint_vel},
        params={"offset": ((-3.0, 3.0), (0.0, 0.0))},
    )
    reset_object = replace(
        RESET_OBJECT,
        params={
            **RESET_OBJECT.params,
            "pose_range": ((-0.2, 0.2), (-0.2, 0.2), (0.0, 0.4), (-3.14, 3.14), (-3.14, 3.14), (-3.14, 3.14)),
        },
    )
    reset_object_to_target = mdp2.Event(
        reset.reset_to_target,
        inputs={"body_link_pose_w": robot.body_link_pose_w, "body_ids": robot.bodies("palm_link")},
        outputs={"object_pose_w": target.root_link_pose_w, "object_vel_w": target.root_com_vel_w},
        params={"position_range": ((0.03, 0.07), (-0.04, 0.04), (0.02, 0.08)), "probability": 0.25},
    )


@configclass
class GeneratorTaskCfg(mdp2.TaskCfg):
    observations: GeneratorObservationsCfg = GeneratorObservationsCfg()
    terminations: GeneratorTerminationsCfg = GeneratorTerminationsCfg()
    events: GeneratorEventsCfg = GeneratorEventsCfg()


GENERATOR = GeneratorTaskCfg()


@configclass
class CommandsCfg:
    object_pose = mdp2.Command(
        mdp.uniform_pose_command,
        resampling_time_range=(4.0, 6.0),
        params={
            "pose_range": (*GOAL_RANGE, (-3.14, 3.14), (-3.14, 3.14), (0.0, 0.0)),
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
        inputs={"joint_vel": robot.joint_vel, "joint_vel_limits": robot.soft_joint_vel_limits, "joint_ids": joints},
    )


@configclass
class ProprioCfg(shared.ProprioCfg):
    hand_tips_state_b = mdp2.Observation(
        lift.body_state_b,
        inputs={
            "body_link_pose_w": robot.body_link_pose_w,
            "root_link_pose_w": robot.root_link_pose_w,
            "body_ids": hand,
        },
        noise=noise(0.01),
        clip=(-2.0, 2.0),
        history_length=5,
    )


@configclass
class PerceptionCfg:
    object_point_cloud = mdp2.Observation(
        lift.object_point_cloud_b,
        inputs={"root_link_pose_w": robot.root_link_pose_w, "object_pose_w": target.root_link_pose_w},
        params={"num_points": 64},
        noise=noise(0.01),
        clip=(-2.0, 2.0),
        history_length=5,
    )


@configclass
class ObservationsCfg(shared.ObservationsCfg):
    proprio: ProprioCfg = ProprioCfg()
    perception: PerceptionCfg = PerceptionCfg()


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
        params={"std": 0.4, "contact_threshold": 1.0, "offset": (0.0, 0.0, 0.0), "no_contact_scale": 0.1},
        weight=0.05,
    )


@configclass
class TerminationsCfg(shared.TerminationsCfg):
    object_out_of_bound = replace(
        LIFT_TASK.terminations.object_out_of_bound,
        params={
            "in_bound_range": ((-1.5, 0.5), (-2.0, 2.0), (0.3, 2.0)),
            "final_in_bound_range": ((-1.5, 0.5), (-2.0, 2.0), (0.0, 2.0)),
        },
    )


@configclass
class EventsCfg(shared.EventsCfg):
    object_physics_inertia = replace(
        LIFT_TASK.events.object_physics_inertia,
        params={"inertia_distribution_params": (0.01, 0.01), "operation": "add", "diagonal_only": True},
    )
    reset = reset_bank(GENERATOR)
    finger_closing_speed = mdp2.Event(
        mdp.randomize_joint_parameters,
        mode=mdp2.EventMode.STARTUP,
        inputs={"asset": robot, "joint_ids": robot.joints("(index|middle|ring|thumb)_joint_(0|1|2|3)")},
        params={
            "armature_distribution_params": (0.1, 1.0),
            "operation": "scale",
            "distribution": "log_uniform",
        },
    )


@configclass
class KukaAllegroLiftTaskCfg(shared.LiftTaskCfg):
    commands: CommandsCfg = CommandsCfg()
    quantities: QuantitiesCfg = QuantitiesCfg()
    observations: ObservationsCfg = ObservationsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventsCfg = EventsCfg()


TASK = KukaAllegroLiftTaskCfg()


@configclass
class KukaAllegroLiftEnvCfg(LiftEnvCfg):
    sim: sim_utils.SimulationCfg = sim_utils.SimulationCfg(
        dt=SIM_DT, render_interval=DECIMATION, physics=LiftPhysicsCfg()
    )
    scene: KukaAllegroLiftSceneCfg = KukaAllegroLiftSceneCfg(num_envs=4096, env_spacing=3)
    task: KukaAllegroLiftTaskCfg = TASK
