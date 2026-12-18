# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import math

from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

from isaaclab_tasks.core.velocity import mdp

from ..mdp import events as g1_mdp
from .scene_cfg import PARTICLE_DEPTH


@configclass
class EventsCfg:
    """Randomization of the robot and of the sand at startup and reset, and pushes while the robot walks."""

    # startup
    physics_material = EventTerm(
        func=mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*ankle_roll.*"),
            "static_friction_range": (0.6, 1.0),
            "dynamic_friction_range": (0.2, 0.6),
            "restitution_range": (0.0, 0.0),
            "num_buckets": 64,
        },
    )
    add_base_mass = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="torso_link"),
            "mass_distribution_params": (0.0, 5.0),
            "operation": "add",
        },
    )

    # reset
    reset_base = EventTerm(
        func=g1_mdp.reset_root_state_on_terrain,
        mode="reset",
        params={
            "sensor_cfg": SceneEntityCfg("height_scanner"),
            "particle_cfg": SceneEntityCfg("particle"),
            "particle_depth": PARTICLE_DEPTH,
            "pose_range": {"x": (-0.5, 0.5), "y": (-0.5, 0.5), "yaw": (-math.pi, math.pi)},
            "velocity_range": {
                "x": (-0.5, 0.5),
                "y": (-0.5, 0.5),
                "z": (-0.5, 0.5),
                "roll": (-0.5, 0.5),
                "pitch": (-0.5, 0.5),
                "yaw": (-0.5, 0.5),
            },
        },
    )
    reset_robot_joints = EventTerm(
        func=mdp.reset_joints_by_scale,
        mode="reset",
        params={"position_range": (0.5, 1.5), "velocity_range": (0.0, 0.0)},
    )
    scale_actuator_gains = EventTerm(
        func=mdp.randomize_actuator_gains,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=".*"),
            "operation": "scale",
            "distribution": "uniform",
            "stiffness_distribution_params": (0.9, 1.1),
            "damping_distribution_params": (0.9, 1.1),
        },
    )
    mpm_material = EventTerm(
        func=g1_mdp.randomize_mpm_material,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("particle"),
            "parameter_ranges": {
                "friction": (0.3, 0.9),
                "density": (1000.0, 3000.0),
                "poisson_ratio": (0.3, 0.3),
            },
            "distribution": "uniform",
        },
    )
    mpm_material_log = EventTerm(
        func=g1_mdp.randomize_mpm_material,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("particle"),
            "parameter_ranges": {
                "young_modulus": (1.0e7, 1.0e9),
                "yield_pressure": (1.0e8, 1.0e9),
            },
            "distribution": "log_uniform",
        },
    )

    # interval
    push_robot = EventTerm(
        func=mdp.push_by_setting_velocity,
        mode="interval",
        interval_range_s=(10.0, 15.0),
        params={"velocity_range": {"x": (-1.0, 1.0), "y": (-1.0, 1.0)}},
    )
