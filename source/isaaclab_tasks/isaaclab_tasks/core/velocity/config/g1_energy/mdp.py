# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""MDP terms for the G1 velocity-energy benchmark."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.utils.math import quat_apply_inverse

if TYPE_CHECKING:
    from .env import G1EnergyEnv


def battery_level(env: G1EnergyEnv) -> torch.Tensor:
    """Return battery state normalized to capacity, with shape ``(num_envs, 1)``."""
    return (env.battery_buf / env.cfg.battery_capacity).unsqueeze(-1)


def token_count(env: G1EnergyEnv) -> torch.Tensor:
    """Return token balance divided by the current recharge cost, shape ``(num_envs, 1)``."""
    return (env.tokens_buf / env.cfg.charge_token_cost).unsqueeze(-1)


def station_vector(env: G1EnergyEnv) -> torch.Tensor:
    """Return the charging station's 3D position relative to the robot, in its local frame."""
    robot = env.scene["robot"]
    station_position_w = env.scene.env_origins
    station_offset_w = station_position_w - robot.data.root_pos_w
    return quat_apply_inverse(robot.data.root_quat_w, station_offset_w)


def battery_penalty(env: G1EnergyEnv) -> torch.Tensor:
    """Penalize low battery linearly, from 0 when full to -1 when empty."""
    return -(1.0 - env.battery_buf / env.cfg.battery_capacity)


def empty_battery_penalty(env: G1EnergyEnv) -> torch.Tensor:
    """Apply a larger penalty when battery charge is at or below 1% of capacity."""
    nearly_empty = env.battery_buf <= 0.01 * env.cfg.battery_capacity
    return nearly_empty.to(env.battery_buf.dtype) * -10.0


def battery_empty(env: G1EnergyEnv) -> torch.Tensor:
    """Terminate when a battery has been fully depleted."""
    return env.battery_buf <= 0.0


__all__ = [
    "battery_empty",
    "battery_level",
    "battery_penalty",
    "empty_battery_penalty",
    "station_vector",
    "token_count",
]
