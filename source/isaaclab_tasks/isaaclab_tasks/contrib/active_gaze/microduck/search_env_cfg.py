# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Household search: find one kind of household object among fifteen others scattered over a kitchen floor, and
walk to it without touching the others.

Sixteen objects stand still, anywhere on the kitchen's open floor, some of them behind the robot, and the way to the
target passes other objects. Episodes start from a bank of reset states, from the target on the fovea half a metre
away to the target behind the robot across the room.

Every simulated robot stands in the same kitchen: the environments share one place, where each sees the kitchen and
its own objects and none of the others' robots or objects.
"""

from isaaclab.assets import AssetBaseCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass

from . import active_vision_env_cfg as base
from . import mdp

(_X0, _X1), (_Y0, _Y1) = mdp.KITCHEN_FREE_FLOOR

FLOOR = ((-(_X1 - _X0) / 2.0, (_X1 - _X0) / 2.0), (-(_Y1 - _Y0) / 2.0, (_Y1 - _Y0) / 2.0))
"""The x and y ranges of the kitchen's open floor in the world [m]: 4.6 m by 4.35 m about the origin."""

KITCHEN_POSITION = (-(_X0 + _X1) / 2.0, -(_Y0 + _Y1) / 2.0, 0.002 - mdp.KITCHEN_FLOOR_HEIGHT)
"""Where the kitchen stands in the world [m]: its open floor about the origin, 2 mm over the ground plane."""

MIN_SEPARATION = 0.65
"""Least distance between two objects [m]: the robot can walk between any two without touching either."""

START_CLEARANCE = 0.5
"""Least distance between the robot's start and an object the start is not set about [m]."""

ECCENTRICITY_EDGES_DEG = (0.0, 2.0, 8.0, 16.0, 26.0, 90.0, 180.0)
"""Edges of the six ranges of eccentricity a reset state puts its object at [deg]: on the fovea, three rings of the
field of view, whose radius is 26 deg, and outside the field to the side and behind."""

WALL_MARGIN = 0.15
"""How near the edge of the open floor the robot's root may come [m]: about half the robot's width."""


@configclass
class SearchSceneCfg(base.ActiveVisionSceneCfg):
    """The shared scene in a kitchen."""

    # Outside the environments' namespace: one kitchen, which every environment's camera sees.
    kitchen = AssetBaseCfg(
        prim_path="/World/Kitchen",
        spawn=mdp.KitchenCfg(),
        init_state=AssetBaseCfg.InitialStateCfg(pos=KITCHEN_POSITION),
    )

    def __post_init__(self):
        # The kitchen has no ceiling, and its walls shade much of the floor from the sun: more of the light comes
        # from the sky than over open ground.
        self.sky_light.spawn.intensity = 0.6
        self.sun.spawn.intensity = 0.6


@configclass
class RewardsCfg(base.RewardsCfg):
    """The shared rewards, the robot's speed towards the target, and a cost for walking off the open floor."""

    approach = RewTerm(func=mdp.approach_target_speed, weight=base.APPROACH_WEIGHT)
    left_floor = RewTerm(func=mdp.ended_by, weight=-5.0, params={"term_name": "left_floor"})


@configclass
class TerminationsCfg(base.TerminationsCfg):
    """The shared ends, and walking off the open floor: the kitchen is scenery with nothing to walk into."""

    left_floor = DoneTerm(func=mdp.left_floor, params={"floor": FLOOR, "margin": WALL_MARGIN})


@configclass
class EventsCfg(base.EventsCfg):
    """The objects scattered over the kitchen's open floor, around a robot that starts anywhere on it.

    An episode's target kind and reset state are drawn by how well the policy does from each: 16 kinds, by whether
    the start is set about the target or another object, by 5 distances, by 6 eccentricities.
    """

    objects = EventTerm(
        func=mdp.ScatterObjects,
        mode="reset",
        params={
            # Starts drawn ahead of time for each range of distance and eccentricity.
            "rows": 1024,
            "distance_edges": base.DISTANCE_EDGES,
            "eccentricity_edges_deg": ECCENTRICITY_EDGES_DEG,
            "min_separation": MIN_SEPARATION,
            "start_clearance": START_CLEARANCE,
            "floor": FLOOR,
            # The robot starts clear of the edge that ends its episode, and an object may stand nearer the edge
            # than the room the robot needs to reach it.
            "robot_margin": 0.4,
            "object_margin": 0.3,
            "bank_seed": 0,
            **base.START_SAMPLING,
        },
    )


@configclass
class MicroDuckHouseholdSearchEnvCfg(base.MicroDuckActiveVisionEnvCfg):
    """Household search with a foveated retina read by a frozen DINOv3, and hybrid gaze."""

    scene: SearchSceneCfg = SearchSceneCfg(num_envs=4096, env_spacing=0.0)
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventsCfg = EventsCfg()
