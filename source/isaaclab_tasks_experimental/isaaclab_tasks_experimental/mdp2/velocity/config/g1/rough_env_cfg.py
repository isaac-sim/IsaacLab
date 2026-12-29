# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Unitree G1 velocity tracking on rough terrain."""

from isaaclab_experimental import mdp2
from isaaclab_experimental.mdp2 import mdp
from isaaclab_newton.physics import NewtonCfg
from isaaclab_newton.sensors.ray_caster import NewtonRaycastSensorCfg

from isaaclab.sensors import patterns
from isaaclab.sim import SimulationCfg
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.terrains.config.rough import ROUGH_TERRAINS_CFG
from isaaclab.utils import configclass, replace

from isaaclab_tasks.utils import PresetCfg

from ... import velocity_env_cfg as shared
from ...velocity_env_cfg import GROUND_MATERIAL, VELOCITY_TASK, FlatVelocitySceneCfg, robot, scene
from . import flat_env_cfg as flat

height_scanner = mdp2.Entity("height_scanner")

_FLAT = flat.G1FlatEnvCfg()
_COMMAND = _FLAT.task.commands.base_velocity
_REWARDS = _FLAT.task.rewards
_MJWARP = _FLAT.sim.physics.newton_mjwarp


@configclass
class CommandsCfg:
    base_velocity = replace(_COMMAND, params={**_COMMAND.params, "lin_vel_y": (0.0, 0.0)})


@configclass
class QuantitiesCfg(shared.QuantitiesCfg):
    distance = mdp2.Quantity(
        mdp.distance_from_origin,
        inputs={"root_link_pose_w": robot.root_link_pose_w, "env_origins": scene.env_origins},
    )
    demote_distance = mdp2.Quantity(
        mdp.commanded_distance,
        inputs={"command": mdp2.commands.base_velocity},
        params={"duration": VELOCITY_TASK.terminations.time_out.episode_length_s, "fraction": 0.5},
    )
    terrain_level = mdp2.Quantity(
        mdp.episode_mean,
        inputs={"value": mdp2.term_state("events.terrain_levels", "level")},
        record="Curriculum/terrain_levels",
    )


@configclass
class PolicyCfg(shared.PolicyCfg):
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
class RewardsCfg(flat.RewardsCfg):
    track_ang_vel_z_exp = replace(_REWARDS.track_ang_vel_z_exp, weight=2.0)
    lin_vel_z_l2 = None
    dof_torques_l2 = replace(
        _REWARDS.dof_torques_l2,
        inputs={
            **_REWARDS.dof_torques_l2.inputs,
            "joint_ids": robot.joints(".*_hip_.*", ".*_knee_joint", ".*_ankle_.*"),
        },
        weight=-1.5e-7,
    )
    dof_acc_l2 = replace(_REWARDS.dof_acc_l2, weight=-1.25e-7)
    feet_air_time = replace(_REWARDS.feet_air_time, weight=0.25)


@configclass
class EventsCfg:
    # Update terrain origins before the robot is reset at its new origin.
    terrain_levels = mdp2.Event(
        mdp.terrain_levels,
        inputs={
            "distance": mdp2.quantities.distance,
            "level_origins": scene.level_origins,
            "demote_distance": mdp2.quantities.demote_distance,
        },
        outputs={"env_origins": scene.env_origins},
        params={"promote_distance": ROUGH_TERRAINS_CFG.size[0] / 2},
    )
    physics_material = _FLAT.task.events.physics_material
    add_base_mass = _FLAT.task.events.add_base_mass
    reset_base = _FLAT.task.events.reset_base
    reset_robot_joints = _FLAT.task.events.reset_robot_joints
    push_robot = _FLAT.task.events.push_robot


@configclass
class G1RoughTaskCfg(flat.G1FlatTaskCfg):
    commands: CommandsCfg = CommandsCfg()
    quantities: QuantitiesCfg = QuantitiesCfg()
    observations: ObservationsCfg = ObservationsCfg()
    rewards: RewardsCfg = RewardsCfg()
    events: EventsCfg = EventsCfg()


@configclass
class RoughPhysicsCfg(PresetCfg):
    """Newton only: the height scan's ray caster needs a Newton model."""

    newton_mjwarp: NewtonCfg = replace(_MJWARP, solver_cfg=replace(_MJWARP.solver_cfg, njmax=300, nconmax=100))
    default: NewtonCfg = newton_mjwarp


@configclass
class G1RoughSceneCfg(FlatVelocitySceneCfg):
    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="generator",
        terrain_generator=replace(ROUGH_TERRAINS_CFG, curriculum=True),
        physics_material=GROUND_MATERIAL,
        max_init_terrain_level=5,
    )
    height_scanner = NewtonRaycastSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/torso_link",
        offset=NewtonRaycastSensorCfg.OffsetCfg(pos=(0.0, 0.0, 20.0)),
        ray_alignment="yaw",
        pattern_cfg=patterns.GridPatternCfg(resolution=0.1, size=[1.6, 1.0]),
        global_world_only=True,
    )


@configclass
class G1RoughEnvCfg(flat.G1FlatEnvCfg):
    sim: SimulationCfg = replace(_FLAT.sim, physics=RoughPhysicsCfg())
    scene: G1RoughSceneCfg = G1RoughSceneCfg(
        num_envs=4096,
        env_spacing=2.5,
        robot=_FLAT.scene.robot,
        contact_forces=_FLAT.scene.contact_forces,
    )
    task: G1RoughTaskCfg = G1RoughTaskCfg()
