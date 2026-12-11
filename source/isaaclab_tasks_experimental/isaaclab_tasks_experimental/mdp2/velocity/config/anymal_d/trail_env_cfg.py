# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""ANYmal D velocity tracking along mountain-bike trails."""

import warp as wp
from isaaclab_experimental import mdp2
from isaaclab_experimental.mdp2 import mdp
from isaaclab_newton.physics import NewtonCfg
from isaaclab_newton.sensors.ray_caster import NewtonRaycastSensorCfg

from isaaclab.sensors import patterns
from isaaclab.sim import SimulationCfg
from isaaclab.utils import configclass, replace

from isaaclab_contrib.terrains import TrailMaterialCfg
from isaaclab_contrib.terrains.config import TRAIL_TERRAINS_CFG

from isaaclab_tasks.utils import PresetCfg

from ...velocity_env_cfg import FlatVelocitySceneCfg, robot, scene
from .flat_env_cfg import TASK as FLAT_TASK
from .flat_env_cfg import AnymalDFlatEnvCfg

_FLAT = AnymalDFlatEnvCfg()
_FLAT_MJWARP = _FLAT.sim.physics.newton_mjwarp
# A mesh gives more contacts than a plane, up to about 40 constraints per world on the hardest trails. Larger limits
# than these slow the solver down.
_MJWARP = replace(_FLAT_MJWARP, solver_cfg=replace(_FLAT_MJWARP.solver_cfg, nconmax=50, njmax=200))

height_scanner = mdp2.Entity("height_scanner")
_TRAIL = next(iter(TRAIL_TERRAINS_CFG.sub_terrains.values()))
_GOAL_DISTANCE = (
    TRAIL_TERRAINS_CFG.size[0] - 2.0 * _TRAIL.border_width - 1.5 * _TRAIL.platform_length - _TRAIL.spawn_offset + 1.0
)
"""Distance along +x from the spawn to a meter onto the goal platform [m]."""
_EPISODE_LENGTH_S = 45.0


@wp.func
def _passed(
    world: int, root_link_pose_w: wp.array(dtype=wp.transformf), env_origins: wp.array(dtype=wp.vec3f), distance: float
) -> bool:
    return wp.transform_get_translation(root_link_pose_w[world])[0] - env_origins[world][0] > distance


passed = mdp2.Term(
    torch=lambda root_link_pose_w, env_origins, *, distance: root_link_pose_w[:, 0] - env_origins[:, 0] > distance,
    warp=_passed,
)
"""Whether the root is more than ``distance`` along +x from its environment origin."""

TASK = replace(
    FLAT_TASK,
    commands={
        "base_velocity": replace(
            FLAT_TASK.commands["base_velocity"],
            params={
                **FLAT_TASK.commands["base_velocity"].params,
                "lin_vel_x": (0.7, 1.0),
                "lin_vel_y": (0.0, 0.0),
                "heading": (0.0, 0.0),
            },
        ),
    },
    quantities={
        "distance": mdp2.Quantity(
            mdp.distance_from_origin,
            inputs={"root_link_pose_w": robot.root_link_pose_w, "env_origins": scene.env_origins},
            record=True,
        ),
        # Like MDP1's terrain_levels_vel: half the distance that the command asks for over an episode.
        "demote_distance": mdp2.Quantity(
            mdp.commanded_distance,
            inputs={"command": mdp2.commands.base_velocity},
            params={"duration": _EPISODE_LENGTH_S, "fraction": 0.5},
        ),
    },
    observations={
        "policy": {
            **FLAT_TASK.observations["policy"],
            "height_scan": mdp2.Observation(
                mdp.height_scan,
                inputs={"pos_w": height_scanner.pos_w, "ray_hits_w": height_scanner.ray_hits_w},
                params={"offset": 0.5},
                noise=mdp2.UniformNoise(-0.1, 0.1),
                clip=(-1.0, 1.0),
            ),
        }
    },
    rewards={
        **FLAT_TASK.rewards,
        "dof_torques_l2": replace(FLAT_TASK.rewards["dof_torques_l2"], weight=-1.0e-5),
        "feet_air_time": replace(FLAT_TASK.rewards["feet_air_time"], weight=0.125),
        "flat_orientation_l2": None,
    },
    # Long enough to reach the goal platform at the slowest command; reaching it ends the episode as a success.
    terminations={
        **FLAT_TASK.terminations,
        "time_out": mdp2.TimeLimit(episode_length_s=_EPISODE_LENGTH_S),
        "goal_reached": mdp2.Termination(
            passed,
            inputs={"root_link_pose_w": robot.root_link_pose_w, "env_origins": scene.env_origins},
            params={"distance": _GOAL_DISTANCE},
            time_out=True,
        ),
    },
    events={
        # Promote worlds whose robot reached the goal and demote those that fell well short, before the reset.
        "terrain_levels": mdp2.Event(
            mdp.terrain_levels,
            inputs={
                "distance": mdp2.quantities.distance,
                "level_origins": scene.level_origins,
                "demote_distance": mdp2.quantities.demote_distance,
            },
            outputs={"env_origins": scene.env_origins},
            params={"promote_distance": _GOAL_DISTANCE},
        ),
        **FLAT_TASK.events,
        "reset_base": replace(
            FLAT_TASK.events["reset_base"],
            params={
                **FLAT_TASK.events["reset_base"].params,
                # Commanded straight along +x, robots spawn on the trail's center line.
                "pose_range": ((-0.5, 0.5), (0.0, 0.0), (0.0, 0.0), (0.0, 0.0), (0.0, 0.0), (-0.5, 0.5)),
            },
        ),
    },
)
"""The flat task with the rough-terrain reward weights, commanded along +x, from the start platform towards the goal.

The commands are fast enough to reach the goal within an episode, so that every episode can ride the whole trail."""


@configclass
class TrailPhysicsCfg(PresetCfg):
    """Newton only: the height scan's ray caster needs a Newton model."""

    newton_mjwarp: NewtonCfg = _MJWARP
    default: NewtonCfg = _MJWARP


@configclass
class TrailSceneCfg(FlatVelocitySceneCfg):
    terrain = replace(
        _FLAT.scene.terrain,
        terrain_type="generator",
        terrain_generator=TRAIL_TERRAINS_CFG,
        visual_material=TrailMaterialCfg(),
        max_init_terrain_level=1,
    )
    height_scanner = NewtonRaycastSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/base",
        offset=NewtonRaycastSensorCfg.OffsetCfg(pos=(0.0, 0.0, 20.0)),
        ray_alignment="yaw",
        pattern_cfg=patterns.GridPatternCfg(resolution=0.1, size=[1.6, 1.0]),
        global_world_only=True,
    )


@configclass
class AnymalDTrailEnvCfg(AnymalDFlatEnvCfg):
    """Velocity tracking with ANYmal D along trails.

    The policy sees a height scan from a Newton ray caster. Worlds spawn on the start platforms of the easiest trails,
    are commanded along +x, the direction of the goal, and move to harder trails as their robots reach the goal.
    """

    sim: SimulationCfg = replace(_FLAT.sim, physics=TrailPhysicsCfg())
    scene: TrailSceneCfg = TrailSceneCfg(num_envs=4096, env_spacing=2.5, robot=_FLAT.scene.robot)
    task: mdp2.TaskCfg = TASK
