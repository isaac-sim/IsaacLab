# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Renderer→consumer output contract types.

Leaf module shared by :class:`~isaaclab.renderers.BaseRenderer` and
:class:`~isaaclab.sensors.camera.CameraData` to avoid a direct dependency
between them.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

import warp as wp


class RenderBufferKind(StrEnum):
    """Canonical names for the per-pixel render buffer kinds a renderer can publish.

    String values match the vocabulary used by
    :attr:`isaaclab.sensors.camera.CameraCfg.data_types`.
    """

    RGB = "rgb"
    RGBA = "rgba"
    RGB_HDR = "rgb_hdr"
    ALBEDO = "albedo"
    DEPTH = "depth"
    DISTANCE_TO_IMAGE_PLANE = "distance_to_image_plane"
    DISTANCE_TO_CAMERA = "distance_to_camera"
    NORMALS = "normals"
    MOTION_VECTORS = "motion_vectors"
    SEMANTIC_SEGMENTATION = "semantic_segmentation"
    INSTANCE_SEGMENTATION = "instance_segmentation"
    INSTANCE_ID_SEGMENTATION_FAST = "instance_id_segmentation_fast"
    SIMPLE_SHADING_CONSTANT_DIFFUSE = "simple_shading_constant_diffuse"
    SIMPLE_SHADING_DIFFUSE_MDL = "simple_shading_diffuse_mdl"
    SIMPLE_SHADING_FULL_MDL = "simple_shading_full_mdl"


@dataclass(frozen=True)
class RenderBufferSpec:
    """Per-pixel layout (channels + dtype) for one render buffer kind."""

    channels: int
    """Number of per-pixel channels (last dimension of the allocated warp array)."""

    dtype: type
    """Warp scalar dtype for the buffer (e.g. ``wp.float32``, ``wp.uint8``)."""


BUFFER_LAYOUTS = {
    RenderBufferKind.SEMANTIC_SEGMENTATION: RenderBufferSpec(1, wp.int32),
    RenderBufferKind.INSTANCE_SEGMENTATION: RenderBufferSpec(1, wp.int32),
    RenderBufferKind.RGBA: RenderBufferSpec(4, wp.uint8),
    RenderBufferKind.RGB: RenderBufferSpec(3, wp.uint8),
    RenderBufferKind.RGB_HDR: RenderBufferSpec(3, wp.float32),
    RenderBufferKind.ALBEDO: RenderBufferSpec(4, wp.uint8),
    RenderBufferKind.DEPTH: RenderBufferSpec(1, wp.float32),
    RenderBufferKind.DISTANCE_TO_CAMERA: RenderBufferSpec(1, wp.float32),
    RenderBufferKind.DISTANCE_TO_IMAGE_PLANE: RenderBufferSpec(1, wp.float32),
    RenderBufferKind.NORMALS: RenderBufferSpec(3, wp.float32),
    RenderBufferKind.SIMPLE_SHADING_CONSTANT_DIFFUSE: RenderBufferSpec(3, wp.uint8),
    RenderBufferKind.SIMPLE_SHADING_DIFFUSE_MDL: RenderBufferSpec(3, wp.uint8),
    RenderBufferKind.SIMPLE_SHADING_FULL_MDL: RenderBufferSpec(3, wp.uint8),
    RenderBufferKind.MOTION_VECTORS: RenderBufferSpec(2, wp.float32),
}
"""Default layouts shared by all renderers. Colorized segmentation uses RGBA."""
