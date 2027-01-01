# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

from dataclasses import dataclass, field

import torch


@dataclass
class SpatialRTCameraData:
    """Data container for :class:`SpatialRTCamera`."""

    pos_w: torch.Tensor | None = None
    """Mounted camera positions in the world frame [m] with shape ``(N, 3)``."""

    quat_w_world: torch.Tensor | None = None
    """Mounted camera quaternion orientations ``(x, y, z, w)`` in the world frame with shape ``(N, 4)``."""

    output: dict[str, torch.Tensor] = field(default_factory=dict)
    """Rendered modality buffers keyed by ``"rgb"`` ``(N, H, W, 3)`` and ``"distance_to_image_plane"`` [m]
    ``(N, H, W, 1)``.
    """
