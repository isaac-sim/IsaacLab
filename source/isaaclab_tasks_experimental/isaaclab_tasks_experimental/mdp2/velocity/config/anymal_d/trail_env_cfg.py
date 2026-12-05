# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""ANYmal D velocity tracking along mountain-bike trails."""

from isaaclab_experimental import mdp2

from isaaclab.sim import SimulationCfg
from isaaclab.utils import configclass, replace

from isaaclab_contrib.terrains.config import TRAIL_TERRAINS_CFG

from isaaclab_tasks.core.velocity.velocity_env_cfg import MySceneCfg, RoughPhysicsCfg

from ..velocity_flat import FlatVelocityPhysicsCfg
from .flat_env_cfg import TASK as FLAT_TASK
from .flat_env_cfg import AnymalDFlatMDP2EnvCfg

_FLAT_SCENE = AnymalDFlatMDP2EnvCfg().scene
_ROUGH_MJWARP = RoughPhysicsCfg().newton_mjwarp
_MJWARP = replace(_ROUGH_MJWARP, solver_cfg=replace(_ROUGH_MJWARP.solver_cfg, cone="elliptic", impratio=100.0))

TASK = replace(
    FLAT_TASK,
    commands={
        "base_velocity": replace(
            FLAT_TASK.commands["base_velocity"],
            params={
                **FLAT_TASK.commands["base_velocity"].params,
                "lin_vel_x": (0.3, 1.0),
                "lin_vel_y": (0.0, 0.0),
                "heading": (0.0, 0.0),
            },
        ),
    },
    rewards={
        **FLAT_TASK.rewards,
        "dof_torques_l2": replace(FLAT_TASK.rewards["dof_torques_l2"], weight=-1.0e-5),
        "feet_air_time": replace(FLAT_TASK.rewards["feet_air_time"], weight=0.125),
        "flat_orientation_l2": None,
    },
    # Long enough to reach the goal platform at 1 m/s, short enough not to walk off the end of the terrain.
    terminations={**FLAT_TASK.terminations, "time_out": mdp2.TimeLimit(episode_length_s=35.0)},
    events={
        **FLAT_TASK.events,
        "reset_base": replace(
            FLAT_TASK.events["reset_base"],
            params={
                **FLAT_TASK.events["reset_base"].params,
                # Platforms are as narrow as the trail, so spawns stay on its center line.
                "pose_range": ((-0.5, 0.5), (0.0, 0.0), (0.0, 0.0), (0.0, 0.0), (0.0, 0.0), (-0.5, 0.5)),
            },
        ),
    },
)
"""The flat task with the rough-terrain reward weights, commanded along +x, from the start platform towards the goal."""


@configclass
class AnymalDTrailMDP2EnvCfg(AnymalDFlatMDP2EnvCfg):
    """Velocity tracking with ANYmal D along trails.

    The policy is blind and the terrain has no level curriculum: worlds spawn on the start platforms of trails of all
    difficulties and are commanded along +x, the direction of the goal.
    """

    sim: SimulationCfg = replace(
        AnymalDFlatMDP2EnvCfg().sim, physics=FlatVelocityPhysicsCfg(newton_mjwarp=_MJWARP, default=_MJWARP)
    )
    scene: MySceneCfg = replace(
        _FLAT_SCENE,
        terrain=replace(
            _FLAT_SCENE.terrain,
            terrain_type="generator",
            terrain_generator=TRAIL_TERRAINS_CFG,
            max_init_terrain_level=None,
        ),
    )
    task: mdp2.TaskCfg = TASK
