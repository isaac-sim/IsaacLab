# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Unitree G1 velocity tracking on rough terrain with a height scan."""

from isaaclab_experimental import mdp2
from isaaclab_experimental.mdp2 import mdp
from isaaclab_newton.physics import NewtonCfg
from isaaclab_newton.sensors.ray_caster import NewtonRaycastSensorCfg

from isaaclab.sensors import patterns
from isaaclab.sim import SimulationCfg
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass, replace

from isaaclab_tasks.utils import PresetCfg

from ... import mdp as velocity
from ... import velocity_env_cfg as shared
from ...velocity_env_cfg import GROUND_MATERIAL, FlatVelocitySceneCfg, contact_forces, robot, scene
from . import flat_env_cfg as flat
from .terrains import G1_ROUGH_TERRAINS_CFG

FLAT = flat.G1FlatEnvCfg()
CLEARANCE = {"root_link_pose_w": robot.root_link_pose_w, "ground_height": mdp2.quantities.ground_height}

height_scanner = mdp2.Entity("height_scanner")
rough_mjwarp = replace(flat.g1_mjwarp, solver_cfg=replace(flat.g1_mjwarp.solver_cfg, njmax=300, nconmax=100))


@configclass
class CommandsCfg:
    base_velocity = replace(
        FLAT.task.commands.base_velocity,
        params={**FLAT.task.commands.base_velocity.params, "lin_vel_y": (0.0, 0.0)},
    )


@configclass
class QuantitiesCfg(shared.QuantitiesCfg):
    ground_height = mdp2.Quantity(velocity.ground_height, inputs={"ray_hits_w": height_scanner.ray_hits_w})
    distance = mdp2.Quantity(
        mdp.distance_from_origin,
        inputs={"root_link_pose_w": robot.root_link_pose_w, "env_origins": scene.env_origins},
    )
    demote_distance = mdp2.Quantity(
        mdp.commanded_distance,
        inputs={"command": mdp2.commands.base_velocity},
        params={"duration": FLAT.task.terminations.time_out.episode_length_s, "fraction": 0.5},
    )
    terrain_level = mdp2.Quantity(
        mdp.episode_mean,
        inputs={"value": mdp2.term_state("events.terrain_levels", "level")},
        record="Curriculum/terrain_levels",
    )


@configclass
class HeightScanCfg:
    height_scan = mdp2.Observation(
        mdp.height_scan,
        inputs={"pos_w": height_scanner.pos_w, "ray_hits_w": height_scanner.ray_hits_w},
        params={"offset": 0.5},
        noise=mdp2.UniformNoise(-0.1, 0.1),
        clip=(-1.0, 1.0),
    )


@configclass
class ObservationsCfg(flat.ObservationsCfg):
    height_scan: HeightScanCfg = HeightScanCfg()


@configclass
class RewardsCfg(flat.RewardsCfg):
    pelvis_height = mdp2.Reward(
        velocity.clearance_deficit_l2, inputs=CLEARANCE, params={"target_height": 0.65}, weight=-10.0
    )
    feet_support_edge = mdp2.Reward(
        velocity.feet_overhang,
        inputs={
            "body_link_pose_w": robot.body_link_pose_w,
            "net_forces_w": contact_forces.net_forces_w,
            "body_ids": robot.bodies(*flat.FEET),
            "sensor_ids": contact_forces.bodies(*flat.FEET),
        },
        params={
            "sole_size": (0.2031, 0.0655, 0.0185),
            "sole_offset": (0.0359, 0.0, -0.0252),
            "min_force": 20.0,
        },
        weight=-5.0,
    )


@configclass
class TerminationsCfg(flat.TerminationsCfg):
    base_height = mdp2.Termination(
        velocity.clearance_below,
        inputs={**CLEARANCE, "fraction": mdp2.term_state("events.base_height", "fraction")},
        params={"minimum_height": 0.4},
    )


@configclass
class EventsCfg:
    # Update the terrain origins before the robot resets at its new origin.
    terrain_levels = mdp2.Event(
        mdp.terrain_levels,
        inputs={
            "distance": mdp2.quantities.distance,
            "level_origins": scene.level_origins,
            "demote_distance": mdp2.quantities.demote_distance,
        },
        outputs={"env_origins": scene.env_origins},
        params={"promote_distance": G1_ROUGH_TERRAINS_CFG.size[0] / 2},
    )
    base_height = mdp2.Event(mdp.step_threshold, inputs={"steps": mdp2.steps}, params={"num_steps": 12000})
    physics_material = FLAT.task.events.physics_material
    add_base_mass = FLAT.task.events.add_base_mass
    reset_base = FLAT.task.events.reset_base
    reset_robot_joints = FLAT.task.events.reset_robot_joints
    push_robot = FLAT.task.events.push_robot


@configclass
class G1RoughTaskCfg(flat.G1FlatTaskCfg):
    commands: CommandsCfg = CommandsCfg()
    quantities: QuantitiesCfg = QuantitiesCfg()
    observations: ObservationsCfg = ObservationsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventsCfg = EventsCfg()


@configclass
class RoughPhysicsCfg(PresetCfg):
    """Newton only: the height scan's ray caster needs a Newton model."""

    newton_mjwarp: NewtonCfg = rough_mjwarp
    default: NewtonCfg = newton_mjwarp


@configclass
class G1RoughSceneCfg(FlatVelocitySceneCfg):
    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="generator",
        terrain_generator=G1_ROUGH_TERRAINS_CFG,
        physics_material=GROUND_MATERIAL,
        max_init_terrain_level=5,
    )
    robot = FLAT.scene.robot
    contact_forces = FLAT.scene.contact_forces
    height_scanner = NewtonRaycastSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/torso_link",
        offset=NewtonRaycastSensorCfg.OffsetCfg(pos=(0.0, 0.0, 20.0)),
        ray_alignment="yaw",
        pattern_cfg=patterns.GridPatternCfg(resolution=0.1, size=(1.6, 1.0)),
        global_world_only=True,
    )


@configclass
class G1RoughEnvCfg(flat.G1FlatEnvCfg):
    sim: SimulationCfg = replace(FLAT.sim, physics=RoughPhysicsCfg())
    scene: G1RoughSceneCfg = G1RoughSceneCfg(num_envs=4096, env_spacing=2.5)
    task: G1RoughTaskCfg = G1RoughTaskCfg()
