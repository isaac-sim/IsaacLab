# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass

from isaaclab_tasks.core.velocity import mdp

from ..mdp.terminations import root_outside_box
from .scene_cfg import PATCH_MARGIN, TEST_BED_SIZE

TEST_BED_KEEP_OUT = PATCH_MARGIN + 0.8
"""Distance from the edge of the test bed at which an episode ends [m].

At the edge of its surface the pool cannot follow the robot any further, and the ring of snow that the pool
holds in place stands in the robot's way. The episode ends before the feet reach that ring: the width of the ring
plus the reach of the feet from the middle of the trunk.
"""


@configclass
class TerminationsCfg:
    """An episode ends when its time is up, the robot has fallen over, or it nears the edge of its test bed.

    The fall is read from the tilt of the trunk, because the coupled solver does not support contact sensors.
    """

    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    base_tilt = DoneTerm(func=mdp.bad_orientation, params={"limit_angle": 1.0})
    left_test_bed: DoneTerm | None = None
    """Ends the episode near the edge of the test bed; the flat task sets it under ``presets=testbed``."""


LEFT_TEST_BED = DoneTerm(
    func=root_outside_box,
    params={"half_extent": (0.5 * TEST_BED_SIZE[0] - TEST_BED_KEEP_OUT, 0.5 * TEST_BED_SIZE[1] - TEST_BED_KEEP_OUT)},
    time_out=True,
)
"""Ends the episode, as a time-out, when the trunk comes closer to the edge of the test bed than the keep-out."""
