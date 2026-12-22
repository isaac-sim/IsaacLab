# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""RSL-RL actor for the forward-only warehouse base."""

import torch
from rsl_rl.models import MLPModel
from torch import nn

from ..mdp import MAX_SPEED


class BoundedSpeedActor(MLPModel):
    """Bound the speed mean before Gaussian sampling, leaving the yaw rate in rad/s."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        # RSL-RL copies the MLP into its export wrappers. Keep the mapping in that shared path.
        self.mlp = nn.Sequential(self.mlp, _DriveMean())


class _DriveMean(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.max_speed = MAX_SPEED

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        speed = self.max_speed * torch.sigmoid(logits[..., :1])
        return torch.cat((speed, logits[..., 1:]), dim=-1)
