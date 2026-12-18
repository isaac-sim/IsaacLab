# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""MicroDuck whole-body, foot and head tracking with native Newton BAM servos."""

from __future__ import annotations

from dataclasses import MISSING
from typing import Literal

from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg, NewtonCollisionPipelineCfg, NewtonShapeCfg

from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.sensors import ContactSensorCfg
from isaaclab.sim import SimulationCfg
from isaaclab.utils import configclass, replace
from isaaclab.utils.assets import ISAACLAB_NUCLEUS_DIR

from isaaclab_assets.robots.microduck import MICRODUCK_CFG

from ... import mdp
from ...mdp.commands_cfg import MotionCommandCfg
from ...motion_tracking_env_cfg import (
    ActionsCfg,
    CommandsCfg,
    EventCfg,
    MotionTrackingEnvCfg,
    MotionTrackingSceneCfg,
    RewardsCfg,
    TerminationsCfg,
)


@configclass
class MicroDuckMotionCommandCfg(MotionCommandCfg):
    """MicroDuck reference bodies, velocity convention and reset perturbations."""

    body_name_map: dict[str, str] = {"neck_pitch_1": "neck_pitch"}
    input_velocity_point: Literal["link", "com"] = "link"

    asset_name: str = "robot"
    motion_file: str = f"{ISAACLAB_NUCLEUS_DIR}/Motions/MicroDuck/v1/microduck_hiphop_shuffle.npz"
    resampling_time_range: tuple[float, float] = (1.0e9, 1.0e9)
    anchor_body_name: str = "trunk_base"
    body_names: list[str] = [
        "trunk_base",
        "yaw2roll",
        "hip_l",
        "upper_leg_left",
        "leg",
        "ankle_left",
        "neck",
        "neck_pitch_1",
        "yaw_roll_motion",
        "jaw_soft",
        "bearing_roll",
        "hip_l_2",
        "upper_leg_right",
        "leg_2",
        "ankle_right",
    ]
    pose_range: dict[str, tuple[float, float]] = {
        "x": (-0.02, 0.02),
        "y": (-0.02, 0.02),
        "z": (-0.003, 0.003),
        "roll": (-0.05, 0.05),
        "pitch": (-0.05, 0.05),
        "yaw": (-0.1, 0.1),
    }
    velocity_range: dict[str, tuple[float, float]] = {
        "x": (-0.05, 0.05),
        "y": (-0.05, 0.05),
        "z": (-0.02, 0.02),
        "roll": (-0.2, 0.2),
        "pitch": (-0.2, 0.2),
        "yaw": (-0.2, 0.2),
    }
    joint_position_range: tuple[float, float] = (-0.03, 0.03)


@configclass
class MicroDuckTrackingSceneCfg(MotionTrackingSceneCfg):
    """MicroDuck's articulated body and foot-to-foot contact sensor."""

    robot = replace(MICRODUCK_CFG, prim_path="{ENV_REGEX_NS}/Robot", soft_joint_pos_limit_factor=1.0)
    self_collision = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/Geometry/trunk_base/.*/ankle_left",
        filter_prim_paths_expr=["{ENV_REGEX_NS}/Robot/Geometry/trunk_base/.*/ankle_right"],
        history_length=4,
    )
    # sense only the bodies with colliders: the others never report a contact
    contact_forces = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/Geometry/trunk_base/.*/(ankle_left|ankle_right)",
        history_length=3,
        track_air_time=True,
    )


@configclass
class MicroDuckTrackingActionsCfg(ActionsCfg):
    """Servo position targets in the articulation's native joint order."""

    joint_pos = replace(ActionsCfg().joint_pos, scale=0.25)


@configclass
class MicroDuckTrackingRewardsCfg(RewardsCfg):
    """Track each foot and the head in addition to the shared whole-body rewards."""

    motion_global_anchor_pos = replace(
        RewardsCfg().motion_global_anchor_pos, params={"command_name": "motion", "std": 0.05}
    )
    motion_body_pos = replace(RewardsCfg().motion_body_pos, params={"command_name": "motion", "std": 0.05})
    motion_body_lin_vel = replace(RewardsCfg().motion_body_lin_vel, params={"command_name": "motion", "std": 0.25})
    motion_feet_pos = RewTerm(
        func=mdp.motion_relative_body_position_error_exp,
        weight=4.0,
        params={"command_name": "motion", "body_indices": MISSING, "std": 0.02, "per_body": True},
    )
    motion_head_pos = RewTerm(
        func=mdp.motion_relative_body_position_error_exp,
        weight=4.0,
        params={"command_name": "motion", "body_indices": MISSING, "std": 0.02, "per_body": True},
    )
    action_rate_l2 = replace(RewardsCfg().action_rate_l2, weight=-0.05)
    self_collisions = replace(
        RewardsCfg().self_collisions,
        weight=-1.0,
        params={"sensor_cfg": SceneEntityCfg("self_collision"), "threshold": 0.1},
    )


@configclass
class MicroDuckTrackingTerminationsCfg(TerminationsCfg):
    """Control foot tracking tolerance separately from head tracking tolerance."""

    anchor_pos = replace(TerminationsCfg().anchor_pos, params={"command_name": "motion", "threshold": 0.15})
    ee_body_pos = replace(
        TerminationsCfg().ee_body_pos,
        params={"command_name": "motion", "threshold": 0.18, "body_names": ["jaw_soft"]},
    )
    feet_pos = DoneTerm(
        func=mdp.bad_motion_body_pos_z_only,
        params={"command_name": "motion", "body_names": ["ankle_left", "ankle_right"], "threshold": 0.09},
    )


@configclass
class MicroDuckTrackingEventCfg(EventCfg):
    """MicroDuck contact material and trunk mass randomization without pushes."""

    physics_material = replace(
        EventCfg().physics_material,
        params={
            **EventCfg().physics_material.params,
            "static_friction_range": (0.7, 1.3),
            "dynamic_friction_range": (0.7, 1.3),
        },
    )
    base_mass = replace(
        EventCfg().base_mass,
        params={
            **EventCfg().base_mass.params,
            "asset_cfg": SceneEntityCfg("robot", body_names="trunk_base"),
            "mass_distribution_params": (0.95, 1.05),
        },
    )
    push_robot = None


@configclass
class MicroDuckMotionTrackingEnvCfg(MotionTrackingEnvCfg):
    """Whole-body tracking at 50 Hz using MicroDuck's 200 Hz BAM dynamics."""

    scene: MicroDuckTrackingSceneCfg = MicroDuckTrackingSceneCfg(num_envs=4096, env_spacing=1.0)
    actions: MicroDuckTrackingActionsCfg = MicroDuckTrackingActionsCfg()
    commands: CommandsCfg = CommandsCfg(motion=MicroDuckMotionCommandCfg())
    rewards: MicroDuckTrackingRewardsCfg = MicroDuckTrackingRewardsCfg()
    terminations: MicroDuckTrackingTerminationsCfg = MicroDuckTrackingTerminationsCfg()
    events: MicroDuckTrackingEventCfg = MicroDuckTrackingEventCfg()
    sim: SimulationCfg = SimulationCfg(
        physics=NewtonCfg(
            solver_cfg=MJWarpSolverCfg(
                njmax=96,
                nconmax=16,
                iterations=100,
                ls_iterations=50,
                cone="pyramidal",
                impratio=1.0,
                integrator="implicitfast",
                use_mujoco_contacts=False,
            ),
            collision_cfg=NewtonCollisionPipelineCfg(max_triangle_pairs=2500000),
            default_shape_cfg=NewtonShapeCfg(margin=0.0),
            num_substeps=1,
        )
    )

    def __post_init__(self):
        super().__post_init__()
        self.episode_length_s = 14.0
        self.rewards.motion_feet_pos.params["body_indices"] = [
            self.commands.motion.body_names.index(name) for name in ("ankle_left", "ankle_right")
        ]
        self.rewards.motion_head_pos.params["body_indices"] = [self.commands.motion.body_names.index("jaw_soft")]
