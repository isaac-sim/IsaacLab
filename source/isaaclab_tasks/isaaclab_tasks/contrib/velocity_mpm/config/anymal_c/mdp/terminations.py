# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.managers import SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def root_outside_box(
    env: ManagerBasedRLEnv, half_extent: tuple[float, float], asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """Terminate when the asset's root leaves a box around the origin of its environment.

    Args:
        env: The environment.
        half_extent: Half the size of the box along X and Y [m].
        asset_cfg: The asset whose root is checked.

    Returns:
        Which environments have their asset's root outside the box, shape ``(num_envs,)``.
    """
    asset = env.scene[asset_cfg.name]
    offset = asset.data.root_pos_w.torch[:, :2] - env.scene.env_origins[:, :2]
    return (offset.abs() > torch.tensor(half_extent, device=env.device)).any(dim=1)
