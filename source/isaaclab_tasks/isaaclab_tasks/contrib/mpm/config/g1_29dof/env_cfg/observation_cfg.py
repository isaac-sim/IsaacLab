# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass
from isaaclab.utils.noise import UniformNoiseCfg as Unoise

from isaaclab_tasks.core.velocity import mdp

from ..mdp import observations as g1_mdp

HISTORY_LENGTH = 10
"""Steps of history in the policy, critic and privileged observations."""


@configclass
class PolicyCfg(ObsGroup):
    """Noisy proprioception of the actor."""

    base_ang_vel = ObsTerm(func=mdp.base_ang_vel, noise=Unoise(n_min=-0.2, n_max=0.2), scale=0.25)
    projected_gravity = ObsTerm(func=mdp.projected_gravity)
    joint_pos = ObsTerm(func=mdp.joint_pos_rel, noise=Unoise(n_min=-0.01, n_max=0.01))
    joint_vel = ObsTerm(func=mdp.joint_vel_rel, noise=Unoise(n_min=-1.5, n_max=1.5), scale=0.05)
    actions = ObsTerm(func=mdp.last_action)

    def __post_init__(self):
        self.enable_corruption = True
        self.concatenate_terms = True
        self.history_length = HISTORY_LENGTH


@configclass
class CriticCfg(ObsGroup):
    """Proprioception of the critic, without noise."""

    base_ang_vel = ObsTerm(func=mdp.base_ang_vel, scale=0.25)
    base_quat = ObsTerm(func=mdp.root_quat_w, params={"make_quat_unique": True})
    joint_pos = ObsTerm(func=mdp.joint_pos_rel)
    joint_vel = ObsTerm(func=mdp.joint_vel_rel, scale=0.05)
    actions = ObsTerm(func=mdp.last_action)

    def __post_init__(self):
        self.concatenate_terms = True
        self.history_length = HISTORY_LENGTH


@configclass
class CommandCfg(ObsGroup):
    """The velocity command, for the actor and the critic."""

    velocity_commands = ObsTerm(func=mdp.generated_commands, params={"command_name": "base_velocity"})

    def __post_init__(self):
        self.concatenate_terms = True


@configclass
class PrivilegedCfg(ObsGroup):
    """What only the critic knows: the base velocity, the state of the feet and the material of the particles."""

    base_lin_vel = ObsTerm(func=mdp.base_lin_vel)
    foot_height = ObsTerm(
        func=g1_mdp.foot_height, params={"asset_cfg": SceneEntityCfg("robot", body_names=".*_ankle_roll_link")}
    )
    foot_contact = ObsTerm(
        func=g1_mdp.foot_contact,
        params={"sensor_cfg": SceneEntityCfg("contact_sensor", body_names=".*_ankle_roll_link")},
    )
    foot_contact_force = ObsTerm(
        func=g1_mdp.foot_contact_force,
        params={
            "sensor_cfg": SceneEntityCfg("contact_sensor", body_names=".*_ankle_roll_link"),
            "force_filter_threshold": 5.0,
        },
    )
    foot_air_time = ObsTerm(
        func=g1_mdp.foot_air_time,
        params={"sensor_cfg": SceneEntityCfg("contact_sensor", body_names=".*_ankle_roll_link")},
    )
    particle_friction = ObsTerm(
        func=g1_mdp.particle_material, params={"asset_cfg": SceneEntityCfg("particle"), "name": "friction"}
    )
    particle_density = ObsTerm(
        func=g1_mdp.particle_material,
        params={"asset_cfg": SceneEntityCfg("particle"), "name": "density"},
        scale=1.0e-3,
    )
    particle_young_modulus = ObsTerm(
        func=g1_mdp.particle_material,
        params={"asset_cfg": SceneEntityCfg("particle"), "name": "young_modulus", "log": True},
        scale=0.1,
    )
    particle_yield_pressure = ObsTerm(
        func=g1_mdp.particle_material,
        params={"asset_cfg": SceneEntityCfg("particle"), "name": "yield_pressure", "log": True},
        scale=0.1,
    )

    def __post_init__(self):
        self.concatenate_terms = True
        self.history_length = HISTORY_LENGTH


@configclass
class ObservationsCfg:
    """The actor reads ``policy`` and ``command``; the critic reads ``critic``, ``command`` and ``privileged``."""

    policy: PolicyCfg = PolicyCfg()
    critic: CriticCfg = CriticCfg()
    command: CommandCfg = CommandCfg()
    privileged: PrivilegedCfg = PrivilegedCfg()
