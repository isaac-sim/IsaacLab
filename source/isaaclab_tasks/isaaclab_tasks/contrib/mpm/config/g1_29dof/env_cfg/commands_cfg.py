# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from isaaclab.utils import configclass

from ..mdp.commands import UniformVelocityYawCommandCfg


@configclass
class CommandsCfg:
    """Base velocity command with the heading its yaw rate integrates to."""

    base_velocity = UniformVelocityYawCommandCfg(
        asset_name="robot",
        resampling_time_range=(10.0, 10.0),
        rel_standing_envs=0.0,
        heading_command=False,
        debug_vis=True,
        ranges=UniformVelocityYawCommandCfg.Ranges(lin_vel_x=(1.0, 1.0), lin_vel_y=(-0.5, 0.5), ang_vel_z=(0, 0)),
    )
