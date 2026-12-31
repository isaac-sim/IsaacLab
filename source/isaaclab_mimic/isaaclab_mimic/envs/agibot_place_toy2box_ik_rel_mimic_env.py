# Copyright (c) 2024-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import torch

from .pick_place_mimic_env import PickPlaceRelMimicEnv


class IKAgibotPlaceToy2BoxMimicEnv(PickPlaceRelMimicEnv):
    """Keep the carried truck clear of the box rim during trajectory generation."""

    def _pose_command(
        self, current: torch.Tensor, target: torch.Tensor, noise: float | torch.Tensor | None, env_id: int
    ) -> torch.Tensor:
        """Raise the wrist by up to 5 cm during transfer and taper the lift near release."""
        delta = super()._pose_command(current, target, noise, env_id)
        height = target[2, 3] - self.obs_buf["policy"]["box_positions"][env_id, 2]
        clearance = (0.5 * (height + 0.05)).clamp(0.0, 0.05)
        delta[2] += clearance * ((0.22 - height) / 0.06).clamp(0.0, 1.0)
        return delta
