# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

from dataclasses import dataclass, field

import torch


@dataclass
class SpatialRTCameraData:
    """Data container for :class:`SpatialRTCamera` matching Isaac Lab camera output conventions."""

    pos_w: torch.Tensor | None = None
    """Camera positions in world frame with shape ``(num_envs, 3)``."""

    quat_w_world: torch.Tensor | None = None
    """Camera orientations ``(w, x, y, z)`` in world frame with shape ``(num_envs, 4)``."""

    output: dict[str, torch.Tensor] = field(default_factory=dict)
    """Rendered buffers keyed by ``"rgb"`` ``(N, H, W, 3)`` and ``"distance_to_image_plane"`` ``(N, H, W, 1)``."""
