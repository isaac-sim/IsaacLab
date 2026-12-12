# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass

from isaaclab_tasks.core.velocity import mdp


@configclass
class TerminationsCfg:
    """An episode ends when its time is up or the robot has fallen over.

    The fall is read from the tilt of the trunk, because the coupled solver does not support contact sensors.
    """

    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    base_tilt = DoneTerm(func=mdp.bad_orientation, params={"limit_angle": 1.0})
