# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

from typing import TYPE_CHECKING

from isaaclab.sensors import SensorBaseCfg
from isaaclab.utils import configclass

if TYPE_CHECKING:
    from .spatialrt_camera import SpatialRTCamera


@configclass
class SpatialRTCameraCfg(SensorBaseCfg):
    """Configuration for :class:`SpatialRTCamera`.

    Configures scene-capsule resolution, image dimensions, enabled output modalities, and mount
    offset relative to the parent frame matched by :attr:`prim_path`. When :attr:`capsule_path`
    is empty, initialization bakes a temporary arena capsule at :attr:`face_res` cubemap
    resolution and removes it when :meth:`SpatialRTCamera.close` runs.
    """

    class_type: type[SpatialRTCamera] | str = "{DIR}.spatialrt_camera:SpatialRTCamera"

    @configclass
    class OffsetCfg:
        """Offset pose of the camera frame relative to its parent frame."""

        pos: tuple[float, float, float] = (0.0, 0.0, 0.0)
        """Translation relative to the parent frame [m]. Defaults to (0.0, 0.0, 0.0)."""

        rot: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0)
        """Quaternion orientation ``(x, y, z, w)`` relative to the parent frame. Defaults to (0.0, 0.0, 0.0, 1.0)."""

    offset: OffsetCfg = OffsetCfg()
    """Offset pose of the camera frame relative to its parent frame. Defaults to identity."""

    capsule_path: str = ""
    """Path to a pre-baked SpatialRT ``.npz`` scene capsule. Empty bakes a temporary arena capsule."""

    height: int = 128
    """Image height in pixels. Must be positive. Defaults to 128."""

    width: int = 128
    """Image width in pixels. Must be positive. Defaults to 128."""

    data_types: list[str] = ["rgb", "distance_to_image_plane"]
    """Modalities populated in :attr:`SpatialRTCameraData.output`.

    Supported modalities are ``"rgb"`` and ``"distance_to_image_plane"``. Defaults to both.
    """

    face_res: int = 160
    """Cubemap face resolution in pixels used when baking a temporary capsule. Must be positive. Defaults to 160."""
