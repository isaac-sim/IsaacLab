# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Unitree A1 velocity tracking on flat ground."""

from isaaclab.sim import SimulationCfg
from isaaclab.utils import configclass, replace

from isaaclab_assets.robots.unitree import UNITREE_A1_CFG

from ... import velocity_env_cfg as shared
from ...velocity_env_cfg import (
    VELOCITY_TASK,
    FlatVelocityEnvCfg,
    FlatVelocityPhysicsCfg,
    FlatVelocitySceneCfg,
    contact_forces,
    contact_forces_on,
    robot,
)

base = robot.bodies("trunk")
_ACTION_RATE = VELOCITY_TASK.rewards.action_rate_l2
_BASE_CONTACT = VELOCITY_TASK.terminations.base_contact
_BASE_MASS = VELOCITY_TASK.events.add_base_mass
_BASE_COM = VELOCITY_TASK.events.base_com

_FLAT_DEFAULTS = FlatVelocityEnvCfg()
_FLAT_MJWARP = FlatVelocityPhysicsCfg().newton_mjwarp
_A1_MJWARP = replace(_FLAT_MJWARP, solver_cfg=replace(_FLAT_MJWARP.solver_cfg, njmax=60, nconmax=30))


@configclass
class RewardsCfg(shared.RewardsCfg):
    action_rate_l2 = replace(_ACTION_RATE, weight=-0.01)


@configclass
class TerminationsCfg(shared.TerminationsCfg):
    base_contact = replace(_BASE_CONTACT, inputs={**_BASE_CONTACT.inputs, "body_ids": contact_forces.bodies("trunk")})


@configclass
class EventsCfg(shared.EventsCfg):
    add_base_mass = replace(_BASE_MASS, inputs={**_BASE_MASS.inputs, "body_ids": base})
    base_com = replace(_BASE_COM, inputs={**_BASE_COM.inputs, "body_ids": base})


@configclass
class UnitreeA1FlatTaskCfg(shared.VelocityTaskCfg):
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventsCfg = EventsCfg()


TASK = UnitreeA1FlatTaskCfg()


@configclass
class UnitreeA1FlatEnvCfg(FlatVelocityEnvCfg):
    sim: SimulationCfg = replace(
        _FLAT_DEFAULTS.sim, physics=FlatVelocityPhysicsCfg(newton_mjwarp=_A1_MJWARP, default=_A1_MJWARP)
    )
    scene: FlatVelocitySceneCfg = replace(
        _FLAT_DEFAULTS.scene,
        robot=replace(UNITREE_A1_CFG, prim_path="{ENV_REGEX_NS}/Robot"),
        contact_forces=contact_forces_on("(trunk|.*_thigh|.*_calf|.*_foot)"),
    )
    task: UnitreeA1FlatTaskCfg = TASK
