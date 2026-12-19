# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""ANYmal C velocity tracking on flat ground, with its learned actuator network."""

from isaaclab.sim import SimulationCfg
from isaaclab.utils import configclass, replace

from isaaclab_assets.robots.anymal import ANYMAL_C_CFG

from ...velocity_env_cfg import (
    FlatVelocityEnvCfg,
    FlatVelocityPhysicsCfg,
    FlatVelocitySceneCfg,
    contact_forces_on,
)
from ..anymal import AnymalFlatTaskCfg

_FLAT_DEFAULTS = FlatVelocityEnvCfg()
_FLAT_MJWARP = FlatVelocityPhysicsCfg().newton_mjwarp
_ANYMAL_C_MJWARP = replace(
    _FLAT_MJWARP, solver_cfg=replace(_FLAT_MJWARP.solver_cfg, njmax=120, nconmax=15, cone="elliptic", impratio=100.0)
)


TASK = AnymalFlatTaskCfg()


@configclass
class AnymalCFlatEnvCfg(FlatVelocityEnvCfg):
    sim: SimulationCfg = replace(
        _FLAT_DEFAULTS.sim, physics=FlatVelocityPhysicsCfg(newton_mjwarp=_ANYMAL_C_MJWARP, default=_ANYMAL_C_MJWARP)
    )
    scene: FlatVelocitySceneCfg = FlatVelocitySceneCfg(
        num_envs=4096,
        env_spacing=2.5,
        robot=replace(ANYMAL_C_CFG, prim_path="{ENV_REGEX_NS}/Robot"),
        contact_forces=contact_forces_on("(base|.*_THIGH|.*_SHANK|.*_FOOT)"),
    )
    task: AnymalFlatTaskCfg = TASK
