# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Manager-based environment behavior shared by the DR Legs tasks."""

import torch

from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.envs.common import VecEnvStepReturn


def dr_legs_step(env: ManagerBasedRLEnv, action: torch.Tensor) -> VecEnvStepReturn:
    """Step of the DR Legs tasks, declared as their ``step_fn``, which discards invalid solver rewards."""
    observations, reward, terminated, truncated, extras = ManagerBasedRLEnv.step(env, action)
    reward[~torch.isfinite(reward)] = 0.0
    return observations, reward, terminated, truncated, extras
