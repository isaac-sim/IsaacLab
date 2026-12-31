# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Adaptive domain randomization curriculum for the lift environments."""

from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.utils import configclass

from isaaclab_tasks.utils import preset

from . import mdp


def _noise_bound(address: str, value: float) -> CurrTerm:
    """Ramp an observation noise bound from zero during training."""
    term = CurrTerm(
        func=mdp.modify_term_cfg,
        params={
            "address": f"observations.{address}",
            "modify_fn": mdp.initial_final_interpolate_fn,
            "modify_params": {"initial_value": 0.0, "final_value": value, "difficulty_term_str": "adr"},
        },
    )
    return preset(default=term, play=None)


@configclass
class CurriculumCfg:
    """Curriculum terms for the MDP.

    The ``adr`` (adaptive domain randomization) scheduler promotes each environment's difficulty on
    success; the remaining terms interpolate observation noise, termination bounds and gravity between
    their initial and final values as the mean difficulty grows.
    """

    adr = CurrTerm(
        func=mdp.DifficultyScheduler,
        params=preset(
            default={"init_difficulty": 0, "min_difficulty": 0, "max_difficulty": 10},
            play={"init_difficulty": 10, "min_difficulty": 0, "max_difficulty": 10, "promotion_only": True},
        ),
    )

    joint_pos_unoise_min_adr = _noise_bound("proprio.joint_pos.noise.n_min", -0.1)
    joint_pos_unoise_max_adr = _noise_bound("proprio.joint_pos.noise.n_max", 0.1)
    joint_vel_unoise_min_adr = _noise_bound("proprio.joint_vel.noise.n_min", -0.2)
    joint_vel_unoise_max_adr = _noise_bound("proprio.joint_vel.noise.n_max", 0.2)
    hand_tips_pos_unoise_min_adr = _noise_bound("proprio.hand_tips_state_b.noise.n_min", -0.01)
    hand_tips_pos_unoise_max_adr = _noise_bound("proprio.hand_tips_state_b.noise.n_max", 0.01)
    object_quat_unoise_min_adr = _noise_bound("policy.object_quat_b.noise.n_min", -0.03)
    object_quat_unoise_max_adr = _noise_bound("policy.object_quat_b.noise.n_max", 0.03)
    object_obs_unoise_min_adr = _noise_bound("perception.object_point_cloud.noise.n_min", -0.01)
    object_obs_unoise_max_adr = _noise_bound("perception.object_point_cloud.noise.n_max", 0.01)

    oob_adr = CurrTerm(
        func=mdp.modify_term_cfg,
        params={
            "address": "terminations.object_out_of_bound.params.in_bound_range.z",
            "modify_fn": mdp.initial_final_interpolate_fn,
            "modify_params": {"initial_value": (0.3, 2.0), "final_value": (0.0, 2.0), "difficulty_term_str": "adr"},
        },
    )

    gravity_adr = CurrTerm(
        func=mdp.modify_term_cfg,
        params={
            "address": "events.variable_gravity.params.gravity_distribution_params",
            "modify_fn": mdp.initial_final_interpolate_fn,
            "modify_params": {
                "initial_value": ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
                "final_value": ((0.0, 0.0, -9.81), (0.0, 0.0, -9.81)),
                "difficulty_term_str": "adr",
            },
        },
    )
