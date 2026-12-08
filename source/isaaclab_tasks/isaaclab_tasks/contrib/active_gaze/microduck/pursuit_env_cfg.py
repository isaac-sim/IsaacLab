# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Household pursuit: find one kind of household object in a row of them, each moving along its own lane, and walk
to it without touching the others.

The row's objects start side by side, a metre apart, in the middle of lanes ten metres long, and each moves up and
down its lane at a speed of its own. The episode ends when the robot and any object touch, whichever of them moved.
Nothing stays where it was seen: the robot has to keep track of a target that moves, and of the other objects that
cross its way. About half the objects are faster than the robot walks: those it cannot catch by walking after them,
only reach where they are going to be.

The floor is open ground. Every simulated robot stands in the same place, where each sees its own objects and none
of the others' robots or objects.
"""

from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.utils import configclass

from . import active_vision_env_cfg as base
from . import mdp

LANE_SPACING = 1.0
"""Distance between two lanes, and between two neighbours of the row as an episode starts [m]."""

LANE_LENGTH = 10.0
"""Length of a lane [m]: an object turns back 5 m from the middle, where it started."""

MAX_SPEED = 0.6
"""Greatest speed of an object along its lane [m/s]. The robot walks at up to 0.35 m/s."""

SPEED_RANGES = 4
"""Ranges of the target's speed a reset state may set: equal parts of the range every object's speed is drawn
from."""

OBJECT_COUNTS = (2, 4, 8, 16)
"""Numbers of objects a reset state puts in the row."""

IN_VIEW_DEG = 18.0
"""Greatest angle between the robot's heading and the target in a start with the target in view [deg]: inside the
retina's field, whose radius is 26 deg."""

OUT_OF_VIEW_DEG = 40.0
"""Least angle between the robot's heading and the target in a start with the target out of view [deg]."""

START_HALF_WIDTH = 1.0
"""How far from the row, along the lanes, the robot may start [m]."""

START_CLEARANCE = 0.4
"""Least distance between the robot's start and an object that is not the target [m]."""

LANE_CLEARANCE = 0.25
"""Least distance between the robot's start and the lane of an object that is not the target [m]: no episode starts
with the robot in the way of an object that is about to move."""


@configclass
class PrivilegedCfg(base.PrivilegedCfg):
    """For the critic: the shared view, how the row's objects move, and how near the robot has come to the target."""

    objects = ObsTerm(func=mdp.objects_in_trunk_frame, params={"with_motion": True})
    nearest = ObsTerm(func=mdp.nearest_so_far)


@configclass
class ObservationsCfg(base.ObservationsCfg):
    """The shared observations, with a critic that sees how the objects move."""

    critic: PrivilegedCfg = PrivilegedCfg()


@configclass
class RewardsCfg(base.RewardsCfg):
    """The shared rewards, and coming nearer to the target than ever before in the episode; with a weight of zero
    for that term the reward is sparse."""

    approach = RewTerm(func=mdp.NearerThanBefore, weight=5.0)


@configclass
class EventsCfg(base.EventsCfg):
    """The row of objects and the robot beside it.

    An episode's target kind and reset state are drawn by how well the policy does from each: 16 kinds, by the
    target in or out of view, by 5 distances, by 4 numbers of objects, by 4 speeds of the target.
    """

    objects = EventTerm(
        func=mdp.SlideObjects,
        mode="reset",
        params={
            "spacing": LANE_SPACING,
            "lane_length": LANE_LENGTH,
            "max_speed": MAX_SPEED,
            "speed_ranges": SPEED_RANGES,
            "counts": OBJECT_COUNTS,
            "distance_edges": base.DISTANCE_EDGES,
            "in_view_deg": IN_VIEW_DEG,
            "out_of_view_deg": OUT_OF_VIEW_DEG,
            "start_half_width": START_HALF_WIDTH,
            "start_clearance": START_CLEARANCE,
            "lane_clearance": LANE_CLEARANCE,
            **base.START_SAMPLING,
        },
    )


@configclass
class MicroDuckHouseholdPursuitEnvCfg(base.MicroDuckActiveVisionEnvCfg):
    """Household pursuit with a foveated retina read by a frozen DINOv3, and hybrid gaze."""

    observations: ObservationsCfg = ObservationsCfg()
    rewards: RewardsCfg = RewardsCfg()
    events: EventsCfg = EventsCfg()
