# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Configuration for the G1 velocity-energy benchmark environment."""

from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass

from isaaclab_tasks.core.velocity.config.g1.flat_env_cfg import G1FlatEnvCfg

from . import mdp


@configclass
class G1EnergyEnvCfg(G1FlatEnvCfg):
    """G1 flat-velocity task extended with battery and token accounting."""

    battery_capacity: float = 1.0
    battery_drain_rate: float = 0.005
    token_earn_rate: float = 0.1
    charge_token_cost: float = 1.0
    charging_station_radius: float = 1.0
    vel_error_scale: float = 0.5

    def __post_init__(self):
        super().__post_init__()

        if self.battery_capacity <= 0.0:
            raise ValueError("battery_capacity must be positive")
        if self.battery_drain_rate < 0.0 or self.token_earn_rate < 0.0:
            raise ValueError("battery_drain_rate and token_earn_rate must be non-negative")
        if self.charge_token_cost <= 0.0 or self.vel_error_scale <= 0.0:
            raise ValueError("charge_token_cost and vel_error_scale must be positive")
        if self.charging_station_radius < 0.0:
            raise ValueError("charging_station_radius must be non-negative")

        self.episode_length_s = 60.0
        self.terminations.battery_empty = DoneTerm(func=mdp.battery_empty, time_out=False)
        self.rewards.battery_penalty = RewTerm(func=mdp.battery_penalty, weight=0.1)
        self.rewards.empty_battery_penalty = RewTerm(func=mdp.empty_battery_penalty, weight=1.0)
        self.observations.policy.battery_level = ObsTerm(func=mdp.battery_level)
        self.observations.policy.token_count = ObsTerm(
            func=mdp.token_count, params={"max_expected_tokens": self.charge_token_cost}
        )
