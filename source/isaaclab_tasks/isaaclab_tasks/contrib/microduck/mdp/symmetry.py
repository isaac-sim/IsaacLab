# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Deprecated MicroDuck symmetry augmentation, compiled from ``MICRODUCK_SYMMETRY_CFG``."""

from __future__ import annotations

import functools
import warnings

import torch
from tensordict import TensorDict

from isaaclab_rl.rsl_rl import compile_symmetry

from ..agents.rsl_rl_ppo_cfg import MICRODUCK_SYMMETRY_CFG

__all__ = ["compute_symmetric_states"]


@functools.cache
def _augmentation(env, device: torch.device):
    return compile_symmetry(MICRODUCK_SYMMETRY_CFG, env, device)


def compute_symmetric_states(env, obs: TensorDict | None = None, actions: torch.Tensor | None = None):
    """Deprecated: set ``MICRODUCK_SYMMETRY_CFG`` as the agent's symmetry configuration instead."""
    warnings.warn(
        "compute_symmetric_states is deprecated. Set MICRODUCK_SYMMETRY_CFG as the agent's symmetry_cfg instead.",
        FutureWarning,
        stacklevel=2,
    )
    device = (actions if obs is None else obs).device
    return _augmentation(env.unwrapped, device)(env, obs, actions)
