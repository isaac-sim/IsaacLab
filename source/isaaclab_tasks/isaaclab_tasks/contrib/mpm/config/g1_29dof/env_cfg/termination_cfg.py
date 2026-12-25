# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import math

from isaaclab_newton.envs import mdp as newton_mdp

from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass

from isaaclab_tasks.core.velocity import mdp
from isaaclab_tasks.utils import preset

from ..mdp import terminations as g1_mdp
from .scene_cfg import BED_SIZE

BED_KEEP_OUT = 0.8
"""Distance from the edge of the sand bed at which an episode ends under the ``full`` preset [m].

The bed has no walls, so the sand at its edge slides down to a slope. The episode ends before the feet reach it.
"""


@configclass
class TerminationsCfg:
    """An episode ends when its time is up, the robot has fallen, or the simulation or the policy has gone wrong."""

    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    base_too_low = DoneTerm(
        func=g1_mdp.root_height_above_feet_below_minimum,
        params={"minimum_height": 0.2, "asset_cfg": SceneEntityCfg("robot", body_names=".*_ankle_roll_link")},
    )
    bad_orientation = DoneTerm(func=mdp.bad_orientation, params={"limit_angle": math.pi / 4})
    extreme_action = DoneTerm(
        func=g1_mdp.extreme_joint_position_action,
        params={"action_name": "joint_pos", "torque_fraction": 5.0, "asset_cfg": SceneEntityCfg("robot")},
    )
    solver_diverged = DoneTerm(func=newton_mdp.solver_fault)
    terrain_out_of_bounds = DoneTerm(
        func=mdp.terrain_out_of_bounds, params={"asset_cfg": SceneEntityCfg("robot"), "distance_buffer": 1.0}
    )
    # ends the episode, as a time-out, near the edge of the sand bed; a streaming pool has no edge
    robot_outside_sand = preset(
        default=None,
        full=DoneTerm(
            func=g1_mdp.root_outside_box,
            params={"half_extent": (0.5 * BED_SIZE[0] - BED_KEEP_OUT, 0.5 * BED_SIZE[1] - BED_KEEP_OUT)},
            time_out=True,
        ),
    )
