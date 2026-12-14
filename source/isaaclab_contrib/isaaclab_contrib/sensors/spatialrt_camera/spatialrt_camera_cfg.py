# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

from dataclasses import dataclass

try:
    from isaaclab.utils import configclass
except ImportError:  # Allows standalone unit testing without Kit runtime
    configclass = dataclass


@configclass
class SpatialRTCameraCfg:
    """Configuration for the pure-CUDA / Metal SpatialRT RGB-D camera sensor.

    Synthesizes batched photorealistic RGB and metric depth directly in GPU memory
    via the external ``spatialrt`` operator without Vulkan, OpenGL, Hydra-RTX, or
    hardware RT cores (supporting non-RTX ``A100`` / ``A800`` / ``H100`` GPUs).
    """

    capsule_path: str = ""
    """Path to a pre-baked SpatialRT ``.npz`` Scene Capsule. Empty auto-bakes a demo capsule."""

    height: int = 128
    """Image height in pixels."""

    width: int = 128
    """Image width in pixels."""

    data_types: tuple[str, ...] = ("rgb", "distance_to_image_plane")
    """Modalities populated in :attr:`SpatialRTCameraData.output`."""

    offset_pos: tuple[float, float, float] = (0.0, 0.0, 0.0)
    """Local mount translation ``(x, y, z)`` in meters relative to parent body."""

    offset_rot_wxyz: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)
    """Local mount quaternion ``(w, x, y, z)`` relative to parent body."""

    face_res: int = 160
    """Cubemap face resolution used when auto-baking a default arena capsule."""
