# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""ANYmal D velocity tracking along mountain-bike trails."""

from isaaclab_experimental import mdp2
from isaaclab_experimental.mdp2 import mdp
from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg, NewtonCollisionPipelineCfg, NewtonShapeCfg
from isaaclab_newton.sensors.ray_caster import NewtonRaycastSensorCfg

from isaaclab.sensors import patterns
from isaaclab.sim import PreviewSurfaceCfg, SimulationCfg
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass, replace

from isaaclab_contrib.terrains.config import TRAIL_TERRAINS_CFG

from isaaclab_tasks.utils import PresetCfg

from isaaclab_assets.robots.anymal import ANYMAL_D_CFG

from ... import mdp as velocity
from ... import velocity_env_cfg as flat
from ...velocity_env_cfg import (
    DECIMATION,
    GROUND_MATERIAL,
    SIM_DT,
    FlatVelocitySceneCfg,
    contact_forces_on,
    robot,
    scene,
)
from . import flat_env_cfg as anymal_d
from .flat_env_cfg import TASK as FLAT_TASK
from .flat_env_cfg import AnymalDFlatEnvCfg

height_scanner = mdp2.Entity("height_scanner")
TRAIL = next(iter(TRAIL_TERRAINS_CFG.sub_terrains.values()))
GOAL_DISTANCE = (
    TRAIL_TERRAINS_CFG.size[0] - 2.0 * TRAIL.border_width - 1.5 * TRAIL.platform_length - TRAIL.spawn_offset + 1.0
)
"""Distance along +x from the spawn to a meter onto the goal platform [m]."""
EPISODE_LENGTH_S = 45.0


@configclass
class CommandsCfg:
    base_velocity = replace(
        FLAT_TASK.commands.base_velocity,
        params={
            **FLAT_TASK.commands.base_velocity.params,
            "lin_vel_x": (0.7, 1.0),
            "lin_vel_y": (0.0, 0.0),
            "heading": (0.0, 0.0),
        },
    )


@configclass
class QuantitiesCfg:
    distance = mdp2.Quantity(
        mdp.distance_from_origin,
        inputs={"root_link_pose_w": robot.root_link_pose_w, "env_origins": scene.env_origins},
        record=True,
    )
    # Half the commanded distance over an episode, like MDP1's terrain_levels_vel.
    demote_distance = mdp2.Quantity(
        mdp.commanded_distance,
        inputs={"command": mdp2.commands.base_velocity},
        params={"duration": EPISODE_LENGTH_S, "fraction": 0.5},
    )


@configclass
class PolicyCfg(flat.PolicyCfg):
    height_scan = mdp2.Observation(
        mdp.height_scan,
        inputs={"pos_w": height_scanner.pos_w, "ray_hits_w": height_scanner.ray_hits_w},
        params={"offset": 0.5},
        noise=mdp2.UniformNoise(-0.1, 0.1),
        clip=(-1.0, 1.0),
    )


@configclass
class ObservationsCfg:
    policy: PolicyCfg = PolicyCfg()


@configclass
class RewardsCfg(anymal_d.RewardsCfg):
    dof_torques_l2 = replace(FLAT_TASK.rewards.dof_torques_l2, weight=-1.0e-5)
    feet_air_time = replace(FLAT_TASK.rewards.feet_air_time, weight=0.125)
    flat_orientation_l2 = None


@configclass
class TerminationsCfg(flat.TerminationsCfg):
    time_out = mdp2.TimeLimit(episode_length_s=EPISODE_LENGTH_S)
    goal_reached = mdp2.Termination(
        velocity.passed,
        inputs={"root_link_pose_w": robot.root_link_pose_w, "env_origins": scene.env_origins},
        params={"distance": GOAL_DISTANCE},
        time_out=True,
    )


@configclass
class EventsCfg:
    # Update terrain origins before the flat task resets the robot at its new origin.
    terrain_levels = mdp2.Event(
        mdp.terrain_levels,
        inputs={
            "distance": mdp2.quantities.distance,
            "level_origins": scene.level_origins,
            "demote_distance": mdp2.quantities.demote_distance,
        },
        outputs={"env_origins": scene.env_origins},
        params={"promote_distance": GOAL_DISTANCE},
    )
    physics_material = FLAT_TASK.events.physics_material
    add_base_mass = FLAT_TASK.events.add_base_mass
    base_com = FLAT_TASK.events.base_com
    reset_base = replace(
        FLAT_TASK.events.reset_base,
        params={
            **FLAT_TASK.events.reset_base.params,
            # Spawn on the trail's center line.
            "pose_range": ((-0.5, 0.5), (0.0, 0.0), (0.0, 0.0), (0.0, 0.0), (0.0, 0.0), (-0.5, 0.5)),
        },
    )
    reset_robot_joints = FLAT_TASK.events.reset_robot_joints
    push_robot = FLAT_TASK.events.push_robot


@configclass
class AnymalDTrailTaskCfg(anymal_d.AnymalDFlatTaskCfg):
    commands: CommandsCfg = CommandsCfg()
    quantities: QuantitiesCfg = QuantitiesCfg()
    observations: ObservationsCfg = ObservationsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventsCfg = EventsCfg()


TASK = AnymalDTrailTaskCfg()
"""The flat task with rough-terrain reward weights, commanded along +x towards the goal platform."""


@configclass
class TrailPhysicsCfg(PresetCfg):
    """Newton only: the height scan's ray caster needs a Newton model."""

    newton_mjwarp: NewtonCfg = NewtonCfg(
        # Trail meshes need about 40 constraints per world; larger limits slow the solver.
        solver_cfg=MJWarpSolverCfg(
            njmax=200,
            nconmax=50,
            integrator="implicitfast",
            cone="elliptic",
            impratio=100.0,
            use_mujoco_contacts=False,
        ),
        collision_cfg=NewtonCollisionPipelineCfg(max_triangle_pairs=2_500_000),
        num_substeps=2,
        default_shape_cfg=NewtonShapeCfg(ke=160000.0, kd=1100.0),
    )
    default: NewtonCfg = newton_mjwarp


@configclass
class TrailSceneCfg(FlatVelocitySceneCfg):
    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="generator",
        terrain_generator=TRAIL_TERRAINS_CFG,
        physics_material=GROUND_MATERIAL,
        # Matte, colored by the trail's vertex colors.
        visual_material=PreviewSurfaceCfg(diffuse_color_primvar="displayColor", roughness=1.0),
        max_init_terrain_level=1,
    )
    height_scanner = NewtonRaycastSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/base",
        offset=NewtonRaycastSensorCfg.OffsetCfg(pos=(0.0, 0.0, 20.0)),
        ray_alignment="yaw",
        pattern_cfg=patterns.GridPatternCfg(resolution=0.1, size=[1.6, 1.0]),
        global_world_only=True,
    )


@configclass
class AnymalDTrailEnvCfg(AnymalDFlatEnvCfg):
    """ANYmal D velocity tracking along trails, with a height scan and a terrain curriculum."""

    sim: SimulationCfg = SimulationCfg(
        dt=SIM_DT, render_interval=DECIMATION, physics=TrailPhysicsCfg(), physics_material=GROUND_MATERIAL
    )
    scene: TrailSceneCfg = TrailSceneCfg(
        num_envs=4096,
        env_spacing=2.5,
        robot=replace(
            ANYMAL_D_CFG,
            prim_path="{ENV_REGEX_NS}/Robot",
            spawn=replace(ANYMAL_D_CFG.spawn, variants={"Colliders": "minimal"}),
            init_state=replace(ANYMAL_D_CFG.init_state, pos=(0.0, 0.0, 0.65)),
        ),
        contact_forces=contact_forces_on("(base|.*_FOOT)"),
    )
    task: AnymalDTrailTaskCfg = TASK
