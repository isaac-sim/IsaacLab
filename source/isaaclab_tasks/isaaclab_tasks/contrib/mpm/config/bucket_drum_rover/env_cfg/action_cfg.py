# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from isaaclab.envs import mdp
from isaaclab.utils import configclass

from ..util.rover import ARM_JOINTS, DRUM_JOINTS, WHEEL_JOINTS


@configclass
class ActionsCfg:
    """Wheel speeds, arm angles and drum speeds, in that order."""

    wheels = mdp.JointVelocityActionCfg(
        asset_name="robot", joint_names=WHEEL_JOINTS, preserve_order=True, scale=1.0, use_default_offset=False
    )
    """Angular velocity of the four wheels [rad/s]; positive rolls forward."""
    arms = mdp.JointPositionActionCfg(
        asset_name="robot", joint_names=ARM_JOINTS, preserve_order=True, scale=1.0, use_default_offset=False
    )
    """Angle of the front and the rear arm [rad]; positive lowers the drum."""
    drums = mdp.JointVelocityActionCfg(
        asset_name="robot", joint_names=DRUM_JOINTS, preserve_order=True, scale=1.0, use_default_offset=False
    )
    """Angular velocity of the front and the rear drum [rad/s]; positive digs, negative empties the drum."""
