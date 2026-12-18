# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import math

from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.utils import configclass

from isaaclab_tasks.core.velocity import mdp

from ..mdp import curriculums as g1_mdp


@configclass
class CurriculumCfg:
    """Wider velocity commands and sharper tracking rewards as training goes on."""

    terrain_levels = CurrTerm(func=mdp.terrain_levels_vel)
    command_vel = CurrTerm(
        func=g1_mdp.commands_vel,
        params={
            "command_name": "base_velocity",
            "velocity_stages": [
                {"step": 0, "lin_vel_x": (-1.0, 1.0), "ang_vel_z": (-0.5, 0.5)},
                {"step": 10000 * 24, "lin_vel_x": (-1.0, 1.7), "ang_vel_z": (-0.7, 0.7)},
                {"step": 15000 * 24, "lin_vel_x": (-1.0, 2.5), "ang_vel_z": (-1.0, 1.0)},
            ],
        },
    )
    track_lin_vel_std = CurrTerm(
        func=mdp.modify_term_cfg,
        params={
            "address": "rewards.track_lin_vel_xy.params.std",
            "modify_fn": g1_mdp.linear_ramp,
            "modify_params": {
                "initial_value": math.sqrt(1.0),
                "final_value": math.sqrt(0.1),
                "start_step": 0,
                "end_step": 15000 * 24,
            },
        },
    )
    track_ang_vel_std = CurrTerm(
        func=mdp.modify_term_cfg,
        params={
            "address": "rewards.track_ang_vel_z.params.std",
            "modify_fn": g1_mdp.linear_ramp,
            "modify_params": {
                "initial_value": math.sqrt(1.0),
                "final_value": math.sqrt(0.1),
                "start_step": 0,
                "end_step": 15000 * 24,
            },
        },
    )
    track_heading_std = CurrTerm(
        func=mdp.modify_term_cfg,
        params={
            "address": "rewards.track_heading.params.std",
            "modify_fn": g1_mdp.linear_ramp,
            "modify_params": {
                "initial_value": math.sqrt(1.0),
                "final_value": math.sqrt(0.1),
                "start_step": 0,
                "end_step": 15000 * 24,
            },
        },
    )
    track_lin_vel_weight = CurrTerm(
        func=mdp.modify_term_cfg,
        params={
            "address": "rewards.track_lin_vel_xy.weight",
            "modify_fn": g1_mdp.linear_ramp,
            "modify_params": {
                "initial_value": 4.0,
                "final_value": 8.0,
                "start_step": 0,
                "end_step": 15000 * 24,
            },
        },
    )
