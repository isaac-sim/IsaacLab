# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Termination terms for the G1 velocity-energy benchmark."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from isaaclab.envs.manager_based_rl_env import ManagerBasedRLEnv


def battery_empty(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Terminate when a battery has been fully depleted."""
    return env.battery_buf <= 0.0
