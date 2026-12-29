# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Left-right reflection of the G1's observations and actions, which RSL-RL trains on beside the originals."""

from __future__ import annotations

import functools
import re
from typing import TYPE_CHECKING

import torch
from tensordict import TensorDict

from isaaclab_rl.rsl_rl import RslRlSymmetryCfg

if TYPE_CHECKING:
    from rsl_rl.env import VecEnv

POLAR = (1.0, -1.0, 1.0)
AXIAL = (-1.0, 1.0, -1.0)
VECTORS = {
    "base_lin_vel": POLAR,
    "base_ang_vel": AXIAL,
    "projected_gravity": POLAR,
    "velocity_commands": (1.0, -1.0, -1.0),
}
"""Signs of the components of the vectors in the proprioception. Its other terms hold a value per joint."""
OTHER_SIDE = {"left": "right", "right": "left"}


@functools.cache
def reflect_joints(names: tuple[str, ...], device: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the mirror joint and the sign of each joint: those that roll or yaw turn the other way."""
    mirrors = [re.sub("^(left|right)", lambda side: OTHER_SIDE[side[0]], name) for name in names]
    index = torch.tensor([names.index(mirror) for mirror in mirrors], device=device)
    signs = torch.tensor([-1.0 if re.search("_(roll|yaw)_", name) else 1.0 for name in names], device=device)
    return index, signs


def reflect_proprio(values: torch.Tensor, group: object, index: torch.Tensor, signs: torch.Tensor) -> torch.Tensor:
    """Reflect the proprioception of an observation ``group``, whose terms each hold their history in turn."""
    parts, start = [], 0
    for name, term in vars(group).items():
        if term is None:
            continue
        width = len(VECTORS[name]) if name in VECTORS else len(index)
        steps = max(term.history_length, 1)
        part = values[:, start : start + steps * width].unflatten(1, (steps, width))
        part = part * part.new_tensor(VECTORS[name]) if name in VECTORS else part[..., index] * signs
        parts.append(part.flatten(1))
        start += steps * width
    return torch.cat(parts, dim=1)


@torch.no_grad()
def augment(
    env: VecEnv, obs: TensorDict | None = None, actions: torch.Tensor | None = None
) -> tuple[TensorDict | None, torch.Tensor | None]:
    """Return the observations and actions followed by their reflections across the sagittal plane.

    Args:
        env: Wrapped G1 velocity environment.
        obs: Observation groups of a batch, or None.
        actions: Actions of a batch, or None.
    """
    env = env.unwrapped
    index, signs = reflect_joints(tuple(env.scene["robot"].joint_names), str(env.device))
    if obs is not None:
        mirrored = {}
        for name, values in obs.items():
            if name == "height_scan":
                pattern = env.cfg.scene.height_scanner.pattern_cfg
                columns = round(pattern.size[0] / pattern.resolution) + 1
                mirrored[name] = values.unflatten(1, (-1, columns)).flip(1).flatten(1)
            elif name in ("depth", "depth_mirror"):
                mirrored[name] = obs["depth_mirror" if name == "depth" else "depth"].flip(-1)
            else:
                mirrored[name] = reflect_proprio(values, getattr(env.cfg.task.observations, name), index, signs)
        obs = torch.cat([obs, TensorDict(mirrored, batch_size=obs.batch_size)])
    if actions is not None:
        actions = torch.cat([actions, actions[:, index] * signs])
    return obs, actions


G1_SYMMETRY_CFG = RslRlSymmetryCfg(use_data_augmentation=True, data_augmentation_func=augment)
