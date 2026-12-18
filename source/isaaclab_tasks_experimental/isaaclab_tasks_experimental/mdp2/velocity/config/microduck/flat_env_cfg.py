# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause


"""Flat-ground MicroDuck velocity tracking with Newton BAM servos or OVPhysX position drives."""

import math

from isaaclab_experimental import mdp2
from isaaclab_experimental.mdp2 import mdp
from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg, NewtonCollisionPipelineCfg, NewtonShapeCfg
from isaaclab_ov.physics import OvPhysxCfg
from isaaclab_ov.sim.schemas import PhysxArticulationCfg

from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.sim import SimulationCfg
from isaaclab.sim.spawners.materials import RigidBodyMaterialBaseCfg
from isaaclab.utils import configclass, replace

from isaaclab_assets.robots.microduck import MICRODUCK_CFG

from ...velocity_env_cfg import (
    VELOCITY_TASK,
    FlatVelocityEnvCfg,
    FlatVelocitySceneCfg,
    PresetCfg,
    contact_forces,
    scene,
)
from . import mdp as microduck

robot = mdp2.Entity("robot")
q = mdp2.quantities
velocity = mdp2.commands.base_velocity
bias = mdp2.term_state("events.encoder_bias", "bias")
command_inputs = {"steps": mdp2.steps}
base = VELOCITY_TASK.events
trunk = robot.bodies("trunk_base")
feet = robot.bodies("ankle_left", "ankle_right")
root = {"root_link_pose_w": robot.root_link_pose_w, "root_com_vel_w": robot.root_com_vel_w}
gravity = {"root_link_pose_w": robot.root_link_pose_w, "gravity_w": scene.gravity_w}


def _vector(fn, width, init=None, **kwargs):
    return mdp2.Term(torch=fn, shape=("worlds", width), init=init, **kwargs)


def _read(field, width):
    return mdp2.Observation(_vector(microduck.identity, width), inputs={"value": field})


def _contact(field, shape):
    return mdp2.Quantity(
        mdp2.Term(torch=microduck.foot_sensor, shape=("worlds", 2, *shape), init=microduck.feet),
        inputs={"value": field},
    )


def _com(body_ids, max_offset=0.01):
    return mdp2.Event(
        mdp2.Term(
            torch=microduck.randomize_com,
            init=microduck.init_com,
            random=True,
            state={"com": mdp2.State(("worlds", "body_ids", 7), persistent=True)},
        ),
        inputs={"asset": robot, "body_ids": body_ids, "steps": mdp2.steps},
        params={"max_offset": max_offset},
    )


COMMANDS = {
    "base_velocity": mdp2.Command(
        _vector(microduck.sample_velocity, 3, random=True), inputs=command_inputs, resampling_time_range=(3.0, 8.0)
    ),
    "head_pose": mdp2.Command(
        _vector(microduck.sample_head, 4, microduck.head_bounds, random=True),
        inputs=command_inputs,
        resampling_time_range=(2.0, 5.0),
    ),
    "body_pose": mdp2.Command(_vector(microduck.sample_body, 6, random=True), resampling_time_range=(2.0, 5.0)),
}
QUANTITIES = {
    "position": mdp2.Quantity(_vector(microduck.encoders, 14, microduck.servos), inputs={"robot": robot}),
    "head_error": mdp2.Quantity(
        _vector(microduck.head_error, 4), inputs={"pos": q.position, "goal": mdp2.commands.head_pose}
    ),
    "moving": mdp2.Quantity(mdp2.Term(torch=microduck.moving), inputs={"command": velocity}),
    "height": mdp2.Quantity(
        _vector(microduck.foot_height, 2, microduck.feet),
        inputs={"value": robot.body_link_pose_w, "origins": scene.env_origins},
    ),
    "speed": mdp2.Quantity(_vector(microduck.foot_speed, 2, microduck.feet), inputs={"robot": robot}),
    "air": _contact(contact_forces.current_air_time, ()),
    "contact": _contact(contact_forces.current_contact_time, ()),
    "forces": _contact(contact_forces.net_forces_w, (3,)),
    "action_penalty": mdp2.Quantity(mdp2.Term(torch=microduck.action_penalty), inputs=command_inputs),
    "bias_penalty": mdp2.Quantity(mdp2.Term(torch=microduck.bias_penalty), inputs=command_inputs),
}
IMU = _vector(
    mdp2.Implementation(microduck.imu, update=microduck.update_imu, reset=microduck.reset_imu),
    6,
    microduck.mount,
    random=True,
    state={
        "mounting": mdp2.State(("worlds", 4), persistent=True),
        "lag": mdp2.State(("worlds", 2)),
        "phase": mdp2.State(("worlds", 2)),
        "previous": mdp2.State(("worlds", 2, 3)),
    },
)
ACTIONS = mdp2.Observation(mdp.last_action, inputs={"actions": mdp2.last_action})
POSE = {
    "head_pose_commands": _read(mdp2.commands.head_pose, 4),
    "body_pose_commands": _read(mdp2.commands.body_pose, 6),
}
POLICY = {
    "imu": mdp2.Observation(IMU, params={"noise": True}, inputs={"robot": robot, "age": mdp2.episode_length}),
    "joint_pos": mdp2.Observation(
        _vector(microduck.encoders, 14, microduck.servos),
        inputs={"robot": robot, "bias": bias},
        noise=mdp2.UniformNoise(-0.001, 0.001),
    ),
    "joint_vel": mdp2.Observation(
        _vector(
            mdp2.Implementation(microduck.delayed_velocity, update=microduck.remember_velocity),
            14,
            microduck.servos,
            state={"previous": mdp2.State(("worlds", 14))},
        ),
        inputs={"robot": robot, "age": mdp2.episode_length},
        noise=mdp2.UniformNoise(-0.25, 0.25),
    ),
    "actions": ACTIONS,
    "velocity_commands": _read(velocity, 3),
    **POSE,
}
CRITIC = {
    "base_lin_vel": mdp2.Observation(mdp.base_lin_vel, inputs=root),
    "base_ang_vel": mdp2.Observation(mdp.base_ang_vel, inputs=root),
    "projected_gravity": mdp2.Observation(mdp.projected_gravity, inputs=gravity),
    "joint_pos": _read(q.position, 14),
    "joint_vel": mdp2.Observation(_vector(microduck.velocity, 14, microduck.servos), inputs={"robot": robot}),
    "actions": ACTIONS,
    "velocity_commands": _read(velocity, 3),
    "foot_height": _read(q.height, 2),
    "foot_air_time": _read(q.air, 2),
    "foot_contact": mdp2.Observation(_vector(microduck.foot_contact, 2), inputs={"forces": q.forces}),
    "foot_contact_forces": mdp2.Observation(_vector(microduck.foot_contact_forces, 6), inputs={"forces": q.forces}),
    **POSE,
}
REWARDS = {
    "track_lin_vel": mdp2.Reward(
        mdp2.Term(torch=microduck.track_xy), inputs={"command": velocity, "robot": robot}, weight=4.0
    ),
    "track_ang_vel": mdp2.Reward(
        mdp.track_ang_vel_z_world_exp,
        inputs={"command": velocity, "root_com_vel_w": robot.root_com_vel_w},
        params={"std": 0.35},
        weight=4.0,
    ),
    "upright": mdp2.Reward(mdp2.Term(torch=microduck.upright), inputs={"robot": robot}, weight=2.0),
    "pose": mdp2.Reward(
        mdp2.Term(torch=microduck.pose, init=microduck.pose_scales),
        inputs={"command": velocity, "position": q.position},
    ),
    "body_ang_vel": mdp2.Reward(mdp.ang_vel_xy_l2, inputs=root, weight=-0.05),
    "dof_pos_limits": mdp2.Reward(
        mdp.joint_pos_limits,
        inputs={
            "joint_pos": robot.joint_pos,
            "soft_joint_pos_limits": robot.soft_joint_pos_limits,
            "joint_ids": robot.joints(".*"),
        },
        weight=-1.0,
    ),
    "action_rate_l2": mdp2.Reward(
        mdp.action_rate_l2, inputs={"actions": mdp2.last_action}, weight=-1.0, scale=q.action_penalty
    ),
    "air_time": mdp2.Reward(mdp2.Term(torch=microduck.air_time), inputs={"air": q.air, "moving": q.moving}, weight=3.0),
    "foot_clearance": mdp2.Reward(
        mdp2.Term(torch=microduck.foot_clearance),
        inputs={"height": q.height, "speed": q.speed, "moving": q.moving},
        weight=-2.0,
    ),
    "foot_slip": mdp2.Reward(
        mdp2.Term(torch=microduck.foot_slip),
        inputs={"speed": q.speed, "contact": q.contact, "moving": q.moving},
        weight=-0.1,
    ),
    "self_collisions": mdp2.Reward(
        mdp2.Term(torch=microduck.collision),
        inputs={"force": mdp2.Entity("self_collision").force_matrix_w},
        weight=-1.0,
    ),
    "head_pose_tracking": mdp2.Reward(
        mdp2.Term(torch=microduck.head_pose_tracking), inputs={"error": q.head_error}, weight=2.0
    ),
    "head_pose_bias": mdp2.Reward(
        mdp2.Term(torch=microduck.head_bias, state={"ema": mdp2.State(("worlds", 4))}),
        inputs={"error": q.head_error},
        weight=-1.0,
        scale=q.bias_penalty,
    ),
}
EVENTS = {
    "encoder_bias": mdp2.Event(
        mdp2.Term(
            torch=microduck.calibrate, state={"bias": mdp2.State(("worlds", 14), persistent=True)}, capturable=False
        ),
        mode=mdp2.EventMode.STARTUP,
    ),
    "foot_friction": mdp2.Event(
        mdp.randomize_rigid_body_material,
        mode=mdp2.EventMode.STARTUP,
        inputs={"asset": robot, "body_ids": feet},
        params={"friction_range": (0.7, 1.3), "restitution_range": (0.0, 0.0), "num_buckets": 64},
    ),
    "mass_inertia": mdp2.Event(
        mdp.randomize_rigid_body_mass,
        mode=mdp2.EventMode.STARTUP,
        inputs={"asset": robot, "body_ids": trunk},
        params={"mass_distribution_params": (0.95, 1.05), "operation": "scale"},
    ),
    "reset_base": replace(
        base["reset_base"],
        params={
            "pose_range": ((-0.5, 0.5), (-0.5, 0.5), (-0.005, 0.005), (0.0, 0.0), (0.0, 0.0), (-3.14, 3.14)),
            "velocity_range": ((0.0, 0.0),) * 6,
        },
    ),
    "reset_robot_joints": replace(base["reset_robot_joints"], params={"offset": ((0.0, 0.0), (0.0, 0.0))}),
    "randomize_com": _com(trunk, max_offset=0.015),
    "randomize_head_com": _com(robot.bodies("neck", "neck_pitch(_[0-9]+)?", "yaw_roll_motion", "jaw_soft")),
    "randomize_joint_friction": mdp2.Event(mdp2.Term(torch=microduck.friction, random=True), inputs={"robot": robot}),
    "randomize_armature": mdp2.Event(
        mdp.randomize_joint_parameters,
        inputs={"asset": robot, "joint_ids": robot.joints(".*")},
        params={"armature_distribution_params": (0.9, 1.1), "operation": "scale"},
    ),
    "push_robot": replace(
        base["push_robot"],
        interval_range_s=(3.0, 6.0),
        params={"velocity_range": ((-0.3, 0.3), (-0.3, 0.3)) + ((0.0, 0.0),) * 4},
    ),
}
TASK = mdp2.TaskCfg(
    actions={
        "joint_pos": mdp2.Action(
            _vector(microduck.apply, 14, microduck.servos),
            inputs={"robot": robot, "bias": bias},
            outputs={"target": robot.joint_pos_target},
        )
    },
    commands=COMMANDS,
    quantities=QUANTITIES,
    observations={"policy": POLICY, "critic": CRITIC},
    rewards=REWARDS,
    events=EVENTS,
    terminations={
        "time_out": mdp2.TimeLimit(episode_length_s=20.0),
        "fell_over": mdp2.Termination(mdp.bad_orientation, inputs=gravity, params={"limit_angle": math.radians(70.0)}),
        "nan_state": mdp2.Termination(
            mdp2.Term(torch=microduck.nan_state),
            inputs={
                "pos": robot.joint_pos,
                "vel": robot.joint_vel,
                "pose": robot.root_link_pose_w,
                "twist": robot.root_com_vel_w,
                "forces": contact_forces.net_forces_w,
            },
        ),
    },
)


@configclass
class MicroDuckSceneCfg(FlatVelocitySceneCfg):
    """Flat terrain with ankle contacts and a filtered foot-to-foot collision sensor."""

    robot = MICRODUCK_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
    contact_forces = ContactSensorCfg(
        update_period=0.005,
        prim_path="{ENV_REGEX_NS}/Robot/Geometry/trunk_base(/.*/(ankle_left|ankle_right))?",
        history_length=3,
        track_air_time=True,
    )
    # The walking USD enables sole colliders only, so self-contact is foot against foot.
    self_collision = ContactSensorCfg(
        update_period=0.005,
        prim_path="{ENV_REGEX_NS}/Robot/Geometry/trunk_base/.*/ankle_left",
        filter_prim_paths_expr=["{ENV_REGEX_NS}/Robot/Geometry/trunk_base/.*/ankle_right"],
    )


@configclass
class MicroDuckScenePresetCfg(PresetCfg):
    """Select the actuator and sensor setup for each backend."""

    default = MicroDuckSceneCfg(num_envs=4096, env_spacing=2.0)
    ovphysx = replace(
        default,
        robot=replace(
            default.robot,
            spawn=replace(default.robot.spawn, articulation_props=PhysxArticulationCfg(enabled_self_collisions=True)),
            actuators={
                "servos": ImplicitActuatorCfg(
                    joint_names_expr=[".*"],
                    stiffness=0.8,
                    damping=0.06,
                    joint_effort_limit=0.64,
                    joint_velocity_limit=20.0,
                )
            },
        ),
        contact_forces=replace(
            default.contact_forces, prim_path="{ENV_REGEX_NS}/Robot/Geometry/trunk_base/.*/(ankle_left|ankle_right)"
        ),
    )


@configclass
class MicroDuckTaskCfg(PresetCfg):
    """Select gait rewards and randomization for the active drive model."""

    default = TASK
    ovphysx = replace(
        TASK,
        rewards={
            **REWARDS,
            # Require sustained support from the opposite foot to discourage hopping.
            "air_time": mdp2.Reward(
                mdp2.Term(torch=microduck.supported_swing),
                inputs={"air": q.air, "contact": q.contact, "moving": q.moving},
                weight=3.0,
            ),
        },
        # OVPhysX has no BAM drive and can only randomize materials for the entire articulation.
        events={
            name: event for name, event in EVENTS.items() if name not in ("randomize_joint_friction", "foot_friction")
        },
    )


@configclass
class MicroDuckSimCfg(PresetCfg):
    """Run four 5 ms physics steps per action, using MJWarp by default."""

    newton_mjwarp = SimulationCfg(
        dt=0.005,
        render_interval=4,
        use_newton_actuators=True,
        physics=NewtonCfg(
            solver_cfg=MJWarpSolverCfg(
                njmax=96,
                nconmax=16,
                # microduck_rl's 10 iterations stop some contact solves short; MJWarp exits once every world converges.
                iterations=100,
                # The original 20-step budget exhausts line search with the current MJWarp solver.
                ls_iterations=50,
                cone="pyramidal",
                impratio=1.0,
                integrator="implicitfast",
                use_mujoco_contacts=False,
            ),
            collision_cfg=NewtonCollisionPipelineCfg(max_triangle_pairs=2500000),
            default_shape_cfg=NewtonShapeCfg(margin=0.0),
            num_substeps=1,
        ),
        physics_material=RigidBodyMaterialBaseCfg(static_friction=1.0, dynamic_friction=1.0),
    )
    default = newton_mjwarp
    ovphysx = replace(default, physics=OvPhysxCfg(), use_newton_actuators=False)


@configclass
class MicroDuckVelocityFlatEnvCfg(FlatVelocityEnvCfg):
    """Track planar velocity at 50 Hz with Newton BAM servos or OVPhysX implicit drives."""

    sim: SimulationCfg = MicroDuckSimCfg()
    scene: MicroDuckSceneCfg = MicroDuckScenePresetCfg()
    decimation: int = 4
    task: mdp2.TaskCfg = MicroDuckTaskCfg()
    backend: mdp2.Backend = mdp2.Backend.TORCH

    def play_mode(self) -> None:
        """Disable pushes and additive sensor noise while retaining hardware latency."""
        super().play_mode()
        self.task.observations["policy"]["imu"].params = {"noise": False}
