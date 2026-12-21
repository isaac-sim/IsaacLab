# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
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
    return replace(task, events={**task.events, "push_robot": None}, subtasks=subtasks)


VELOCITY_ERROR_INPUTS = {
    "command": mdp2.commands.base_velocity,
    "root_link_pose_w": robot.root_link_pose_w,
    "root_com_vel_w": robot.root_com_vel_w,
}

VELOCITY_TASK = mdp2.TaskCfg(
    actions={
        "joint_pos": mdp2.DirectAction(robot.joint_pos_target, scale=0.25, offset=robot.default_joint_pos),
    },
    commands={
        "base_velocity": mdp2.Command(
            mdp.heading_velocity_command_steered_on_resample,
            inputs={"root_link_pose_w": robot.root_link_pose_w},
            resampling_time_range=(10.0, 10.0),
            params={
                "lin_vel_x": (-1.0, 1.0),
                "lin_vel_y": (-1.0, 1.0),
                "ang_vel_z": (-1.0, 1.0),
                "heading": (-math.pi, math.pi),
                "rel_standing_envs": 0.02,
                "rel_heading_envs": 1.0,
                "heading_control_stiffness": 0.5,
            },
        ),
    },
    quantities={
        "lin_vel_xy_error": mdp2.Quantity(mdp.lin_vel_xy_command_error, inputs=VELOCITY_ERROR_INPUTS),
        "ang_vel_z_error": mdp2.Quantity(mdp.ang_vel_z_command_error, inputs=VELOCITY_ERROR_INPUTS),
        "error_vel_xy": mdp2.Quantity(
            mdp.episode_mean,
            inputs={"value": mdp2.quantities.lin_vel_xy_error},
            record="Metrics/base_velocity/error_vel_xy",
        ),
        "error_vel_yaw": mdp2.Quantity(
            mdp.episode_mean,
            inputs={"value": mdp2.quantities.ang_vel_z_error},
            record="Metrics/base_velocity/error_vel_yaw",
        ),
        "success_rate": mdp2.Quantity(
            mdp.below,
            inputs={"first": mdp2.quantities.error_vel_xy, "second": mdp2.quantities.error_vel_yaw},
            params={"first_max": 0.5, "second_max": 0.4},
            record=True,
        ),
    },
    observations={
        "policy": {
            "base_lin_vel": mdp2.Observation(
                mdp.base_lin_vel,
                inputs={"root_link_pose_w": robot.root_link_pose_w, "root_com_vel_w": robot.root_com_vel_w},
                noise=mdp2.UniformNoise(-0.1, 0.1),
            ),
            "base_ang_vel": mdp2.Observation(
                mdp.base_ang_vel,
                inputs={"root_link_pose_w": robot.root_link_pose_w, "root_com_vel_w": robot.root_com_vel_w},
                noise=mdp2.UniformNoise(-0.2, 0.2),
            ),
            "projected_gravity": mdp2.Observation(
                mdp.projected_gravity,
                inputs={"root_link_pose_w": robot.root_link_pose_w, "gravity_w": scene.gravity_w},
                noise=mdp2.UniformNoise(-0.05, 0.05),
            ),
            "velocity_commands": mdp2.Observation(
                mdp.generated_commands, inputs={"command": mdp2.commands.base_velocity}
            ),
            "joint_pos": mdp2.Observation(
                mdp.joint_pos_rel,
                inputs={
                    "joint_pos": robot.joint_pos,
                    "default_joint_pos": robot.default_joint_pos,
                    "joint_ids": joints,
                },
                noise=mdp2.UniformNoise(-0.01, 0.01),
            ),
            "joint_vel": mdp2.Observation(
                mdp.joint_vel_rel,
                inputs={
                    "joint_vel": robot.joint_vel,
                    "default_joint_vel": robot.default_joint_vel,
                    "joint_ids": joints,
                },
                noise=mdp2.UniformNoise(-1.5, 1.5),
            ),
            "actions": mdp2.Observation(mdp.last_action, inputs={"actions": mdp2.last_action}),
        }
    },
    rewards={
        "track_lin_vel_xy_exp": mdp2.Reward(
            mdp.track_lin_vel_xy_exp,
            inputs={
                "root_link_pose_w": robot.root_link_pose_w,
                "root_com_vel_w": robot.root_com_vel_w,
                "command": mdp2.commands.base_velocity,
            },
            params={"std": math.sqrt(0.25)},
            weight=1.5,
        ),
        "track_ang_vel_z_exp": mdp2.Reward(
            mdp.track_ang_vel_z_exp,
            inputs={
                "root_link_pose_w": robot.root_link_pose_w,
                "root_com_vel_w": robot.root_com_vel_w,
                "command": mdp2.commands.base_velocity,
            },
            params={"std": math.sqrt(0.25)},
            weight=0.75,
        ),
        "lin_vel_z_l2": mdp2.Reward(
            mdp.lin_vel_z_l2,
            inputs={"root_link_pose_w": robot.root_link_pose_w, "root_com_vel_w": robot.root_com_vel_w},
            weight=-2.0,
        ),
        "ang_vel_xy_l2": mdp2.Reward(
            mdp.ang_vel_xy_l2,
            inputs={"root_link_pose_w": robot.root_link_pose_w, "root_com_vel_w": robot.root_com_vel_w},
            weight=-0.05,
        ),
        "dof_torques_l2": mdp2.Reward(
            mdp.joint_torques_l2, inputs={"applied_effort": robot.applied_effort, "joint_ids": joints}, weight=-2.0e-4
        ),
        "dof_acc_l2": mdp2.Reward(
            mdp.joint_acc_l2, inputs={"joint_acc": robot.joint_acc, "joint_ids": joints}, weight=-2.5e-7
        ),
        "action_rate_l2": mdp2.Reward(mdp.action_rate_l2, inputs={"actions": mdp2.last_action}, weight=-0.005),
        "feet_air_time": mdp2.Reward(
            mdp.feet_air_time,
            inputs={
                "current_contact_time": contact_forces.current_contact_time,
                "last_air_time": contact_forces.last_air_time,
                "command": mdp2.commands.base_velocity,
                "body_ids": feet,
            },
            params={"threshold": 0.5, "step_dt": mdp2.step_dt},
            weight=0.25,
        ),
        "flat_orientation_l2": mdp2.Reward(
            mdp.flat_orientation_l2,
            inputs={"root_link_pose_w": robot.root_link_pose_w, "gravity_w": scene.gravity_w},
            weight=-2.5,
        ),
    },
    terminations={
        "time_out": mdp2.TimeLimit(episode_length_s=20.0),
        "base_contact": mdp2.Termination(
            mdp.illegal_contact,
            inputs={
                "net_normal_forces_w_history": contact_forces.net_normal_forces_w_history,
                "body_ids": base_contact,
            },
            params={"threshold": 1.0},
        ),
    },
    events={
        "physics_material": mdp2.Event(
            mdp.randomize_rigid_body_material,
            mode=mdp2.EventMode.STARTUP,
            inputs={"asset": robot, "body_ids": bodies},
            params={"friction_range": (0.8, 0.8), "restitution_range": (0.0, 0.0), "num_buckets": 64},
        ),
        "add_base_mass": mdp2.Event(
            mdp.randomize_rigid_body_mass,
            mode=mdp2.EventMode.STARTUP,
            inputs={"asset": robot, "body_ids": base},
            params={
                "mass_distribution_params": (1 / 1.25, 1.25),
                "operation": "scale",
                "distribution": "log_uniform",
            },
        ),
        "base_com": mdp2.Event(
            mdp.randomize_rigid_body_com,
            mode=mdp2.EventMode.STARTUP,
            inputs={"asset": robot, "body_ids": base},
            params={"com_range": ((-0.05, 0.05), (-0.05, 0.05), (-0.01, 0.01))},
        ),
        "reset_base": mdp2.Event(
            mdp.reset_root_state_uniform,
            inputs={
                "default_root_pose": robot.default_root_pose,
                "default_root_vel": robot.default_root_vel,
                "env_origins": scene.env_origins,
            },
            outputs={"root_link_pose_w": robot.root_link_pose_w, "root_com_vel_w": robot.root_com_vel_w},
            params={
                "pose_range": ((-0.5, 0.5), (-0.5, 0.5), (0.0, 0.0), (0.0, 0.0), (0.0, 0.0), (-3.14, 3.14)),
                "velocity_range": ((-0.5, 0.5),) * 6,
            },
        ),
        "reset_robot_joints": mdp2.Event(
            mdp.reset_joints,
            inputs={
                "default_joint_pos": robot.default_joint_pos,
                "default_joint_vel": robot.default_joint_vel,
                "soft_joint_pos_limits": robot.soft_joint_pos_limits,
                "soft_joint_vel_limits": robot.soft_joint_vel_limits,
                "joint_ids": joints,
            },
            outputs={"joint_pos": robot.joint_pos, "joint_vel": robot.joint_vel},
            params={"scale": ((0.5, 1.5), (0.0, 0.0))},
        ),
        "push_robot": mdp2.Event(
            mdp.push_by_setting_velocity,
            outputs={"root_com_vel_w": robot.root_com_vel_w},
            mode=mdp2.EventMode.INTERVAL,
            interval_range_s=(10.0, 15.0),
            params={"velocity_range": ((-0.5, 0.5), (-0.5, 0.5), (0.0, 0.0), (0.0, 0.0), (0.0, 0.0), (0.0, 0.0))},
        ),
    },
)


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
