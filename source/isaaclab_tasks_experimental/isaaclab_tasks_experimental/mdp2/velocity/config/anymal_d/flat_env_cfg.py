# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""ANYmal D velocity tracking on flat ground, with its learned actuator network."""

from isaaclab.sim import SimulationCfg
from isaaclab.utils import configclass, replace

from isaaclab_assets.robots.anymal import ANYMAL_D_CFG

from ...velocity_env_cfg import (
    FlatVelocityEnvCfg,
    FlatVelocityPhysicsCfg,
    FlatVelocitySceneCfg,
    contact_forces_on,
)
from .. import anymal as shared

_FLAT_DEFAULTS = FlatVelocityEnvCfg()
_FLAT_MJWARP = FlatVelocityPhysicsCfg().newton_mjwarp
_ANYMAL_D_MJWARP = replace(
    _FLAT_MJWARP, solver_cfg=replace(_FLAT_MJWARP.solver_cfg, njmax=60, nconmax=25, cone="elliptic", impratio=100.0)
)


@configclass
class RewardsCfg(shared.RewardsCfg):
    undesired_contacts = None


@configclass
class AnymalDFlatTaskCfg(shared.AnymalFlatTaskCfg):
    rewards: RewardsCfg = RewardsCfg()


TASK = AnymalDFlatTaskCfg()


@configclass
class AnymalDFlatEnvCfg(FlatVelocityEnvCfg):
    sim: SimulationCfg = replace(
        _FLAT_DEFAULTS.sim, physics=FlatVelocityPhysicsCfg(newton_mjwarp=_ANYMAL_D_MJWARP, default=_ANYMAL_D_MJWARP)
    )
    scene: FlatVelocitySceneCfg = FlatVelocitySceneCfg(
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
    task: AnymalDFlatTaskCfg = TASK
