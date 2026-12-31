# Copyright (c) 2022-2027, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Shared MDP2 configuration for flat-ground velocity tracking."""

from __future__ import annotations

import math

from isaaclab_experimental import mdp2
from isaaclab_experimental.envs import MDP2RLEnvCfg
from isaaclab_experimental.mdp2 import MISSING, mdp
from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg, NewtonCollisionPipelineCfg, NewtonShapeCfg
from isaaclab_ov.physics import OvPhysxCfg

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass, replace

from isaaclab_tasks.utils import PresetCfg

SIM_DT = 0.005
DECIMATION = 4
GROUND_MATERIAL = sim_utils.PhysxRigidBodyMaterialCfg(
    friction_combine_mode="multiply", restitution_combine_mode="multiply", static_friction=1.0, dynamic_friction=1.0
)

robot = mdp2.Entity("robot")
contact_forces = mdp2.Entity("contact_forces")
scene = mdp2.Entity("scene")
joints = robot.joints(".*")
bodies = robot.bodies(".*")
base = robot.bodies("base")
feet = contact_forces.bodies(".*_foot")
base_contact = contact_forces.bodies("base")


def contact_forces_on(bodies: str) -> ContactSensorCfg:
    """The velocity tasks' contact sensor on the robot bodies whose names match ``bodies``.

    Pass a pattern that matches only the bodies with colliders: the others never report a contact.
    """
    return ContactSensorCfg(
        prim_path=f"{{ENV_REGEX_NS}}/Robot/{bodies}", history_length=3, track_air_time=True, update_period=SIM_DT
    )


@configclass
class FlatVelocitySceneCfg(InteractiveSceneCfg):
    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="plane",
        physics_material=GROUND_MATERIAL,
    )
    robot: ArticulationCfg = MISSING
    contact_forces = contact_forces_on("[^/]*")
    sky_light = AssetBaseCfg(prim_path="/World/skyLight", spawn=sim_utils.DomeLightCfg(intensity=750.0))


@configclass
class FlatVelocityPhysicsCfg(PresetCfg):
    ovphysx: OvPhysxCfg = OvPhysxCfg(gpu_max_rigid_patch_count=10 * 2**15)

    newton_mjwarp: NewtonCfg = NewtonCfg(
        solver_cfg=MJWarpSolverCfg(
            njmax=65,
            nconmax=35,
            integrator="implicitfast",
            use_mujoco_contacts=False,
        ),
        collision_cfg=NewtonCollisionPipelineCfg(max_triangle_pairs=2_500_000),
        num_substeps=2,
        default_shape_cfg=NewtonShapeCfg(ke=160000.0, kd=1100.0),
    )
    default: NewtonCfg = newton_mjwarp


def _without_pushes(task: mdp2.TaskCfg) -> mdp2.TaskCfg:
    subtasks = {name: _without_pushes(subtask) for name, subtask in task.subtasks.items()}
    events = (
        replace(task.events, push_robot=None)
        if not isinstance(task.events, dict)
        else {**task.events, "push_robot": None}
    )
    return replace(task, events=events, subtasks=subtasks)


@configclass
class ActionsCfg:
    joint_pos = mdp2.DirectAction(robot.joint_pos_target, scale=0.25, offset=robot.default_joint_pos)


@configclass
class CommandsCfg:
    base_velocity = mdp.heading_velocity_command_steered_on_resample(
        robot,
        lin_vel_x=(-1.0, 1.0),
        lin_vel_y=(-1.0, 1.0),
        ang_vel_z=(-1.0, 1.0),
        heading=(-math.pi, math.pi),
        rel_standing_envs=0.02,
        rel_heading_envs=1.0,
        heading_control_stiffness=0.5,
        resampling_time_range=(10.0, 10.0),
    )


@configclass
class QuantitiesCfg:
    lin_vel_xy_error = mdp.lin_vel_xy_command_error(robot, mdp2.commands.base_velocity)
    ang_vel_z_error = mdp.ang_vel_z_command_error(robot, mdp2.commands.base_velocity)
    error_vel_xy = mdp.episode_mean(mdp2.quantities.lin_vel_xy_error, record="Metrics/base_velocity/error_vel_xy")
    error_vel_yaw = mdp.episode_mean(mdp2.quantities.ang_vel_z_error, record="Metrics/base_velocity/error_vel_yaw")
    success_rate = mdp.below(
        mdp2.quantities.error_vel_xy, mdp2.quantities.error_vel_yaw, first_max=0.5, second_max=0.4, record=True
    )


@configclass
class PolicyCfg:
    base_lin_vel = mdp.base_lin_vel(robot, noise=mdp2.UniformNoise(-0.1, 0.1))
    base_ang_vel = mdp.base_ang_vel(robot, noise=mdp2.UniformNoise(-0.2, 0.2))
    projected_gravity = mdp.projected_gravity(robot, noise=mdp2.UniformNoise(-0.05, 0.05))
    velocity_commands = mdp.generated_commands(mdp2.commands.base_velocity)
    joint_pos = mdp.joint_pos_rel(joints, noise=mdp2.UniformNoise(-0.01, 0.01))
    joint_vel = mdp.joint_vel_rel(joints, noise=mdp2.UniformNoise(-1.5, 1.5))
    actions = mdp.last_action()


@configclass
class ObservationsCfg:
    policy: PolicyCfg = PolicyCfg()


@configclass
class RewardsCfg:
    track_lin_vel_xy_exp = mdp.track_lin_vel_xy_exp(robot, mdp2.commands.base_velocity, std=math.sqrt(0.25), weight=1.5)
    track_ang_vel_z_exp = mdp.track_ang_vel_z_exp(robot, mdp2.commands.base_velocity, std=math.sqrt(0.25), weight=0.75)
    lin_vel_z_l2 = mdp.lin_vel_z_l2(robot, weight=-2.0)
    ang_vel_xy_l2 = mdp.ang_vel_xy_l2(robot, weight=-0.05)
    dof_torques_l2 = mdp.joint_torques_l2(joints, weight=-2.0e-4)
    dof_acc_l2 = mdp.joint_acc_l2(joints, weight=-2.5e-7)
    action_rate_l2 = mdp.action_rate_l2(weight=-0.005)
    feet_air_time = mdp.feet_air_time(feet, mdp2.commands.base_velocity, threshold=0.5, weight=0.25)
    flat_orientation_l2 = mdp.flat_orientation_l2(robot, weight=-2.5)


@configclass
class TerminationsCfg:
    time_out = mdp2.TimeLimit(episode_length_s=20.0)
    base_contact = mdp.illegal_contact(base_contact, threshold=1.0)


@configclass
class EventsCfg:
    physics_material = mdp.randomize_rigid_body_material(
        bodies, friction_range=(0.8, 0.8), restitution_range=(0.0, 0.0), num_buckets=64, mode=mdp2.EventMode.STARTUP
    )
    add_base_mass = mdp.randomize_rigid_body_mass(
        base,
        mass_distribution_params=(1 / 1.25, 1.25),
        operation="scale",
        distribution="log_uniform",
        mode=mdp2.EventMode.STARTUP,
    )
    base_com = mdp.randomize_rigid_body_com(
        base, com_range=((-0.05, 0.05), (-0.05, 0.05), (-0.01, 0.01)), mode=mdp2.EventMode.STARTUP
    )
    reset_base = mdp.reset_root_state_uniform(
        robot,
        pose_range=((-0.5, 0.5), (-0.5, 0.5), (0.0, 0.0), (0.0, 0.0), (0.0, 0.0), (-3.14, 3.14)),
        velocity_range=((-0.5, 0.5),) * 6,
    )
    reset_robot_joints = mdp.reset_joints(joints, scale=((0.5, 1.5), (0.0, 0.0)))
    push_robot = mdp.push_by_setting_velocity(
        robot,
        velocity_range=((-0.5, 0.5), (-0.5, 0.5), (0.0, 0.0), (0.0, 0.0), (0.0, 0.0), (0.0, 0.0)),
        interval_range_s=(10.0, 15.0),
    )


@configclass
class VelocityTaskCfg(mdp2.TaskCfg):
    actions: ActionsCfg = ActionsCfg()
    commands: CommandsCfg = CommandsCfg()
    quantities: QuantitiesCfg = QuantitiesCfg()
    observations: ObservationsCfg = ObservationsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventsCfg = EventsCfg()


VELOCITY_TASK = VelocityTaskCfg()


@configclass
class FlatVelocityEnvCfg(MDP2RLEnvCfg):
    sim: sim_utils.SimulationCfg = sim_utils.SimulationCfg(
        dt=SIM_DT,
        render_interval=DECIMATION,
        physics=FlatVelocityPhysicsCfg(),
        physics_material=GROUND_MATERIAL,
    )
    scene: FlatVelocitySceneCfg = FlatVelocitySceneCfg(num_envs=4096, env_spacing=2.5)
    decimation: int = DECIMATION

    def play_mode(self) -> None:
        super().play_mode()
        self.scene.num_envs = 16
        self.task = _without_pushes(self.task)
