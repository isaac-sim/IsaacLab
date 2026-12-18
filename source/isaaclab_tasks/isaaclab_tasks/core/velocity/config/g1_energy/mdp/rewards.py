# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Reward terms for the G1 velocity-energy benchmark."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from isaaclab.envs.manager_based_rl_env import ManagerBasedRLEnv


def battery_penalty(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Penalize low battery linearly, from 0 when full to -1 when empty."""
    return -(1.0 - env.battery_buf / env.max_battery)


def empty_battery_penalty(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Apply a larger penalty when the battery is nearly depleted."""
    return (env.battery_buf <= 0.01).to(env.battery_buf.dtype) * -10.0
