# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Immutable description of a tiled camera passed to render backends."""

from __future__ import annotations

from dataclasses import dataclass
from weakref import WeakMethod

from ..sensors.camera.camera_cfg import CameraCfg


@dataclass(frozen=True)
class CameraRenderSpec:
    """Stable inputs for :meth:`~isaaclab.renderers.base_renderer.BaseRenderer.create_render_data`.

    Backends use this instead of holding a reference to the :class:`~isaaclab.sensors.camera.Camera`
    sensor instance, avoiding circular dependencies between sensors and render data.

    Args:
        cfg: Camera configuration (data types, resolution, filters, etc.).
        device: Torch device string (e.g. ``"cuda:0"``) used by GPU annotators and Warp.
        num_instances: Number of tiled camera instances (environments).
        camera_prim_paths: Absolute paths of the authored camera prims. When the renderer
            clones environments internally, this may contain only the source camera path;
            the renderer resolves its logical per-environment paths during registration.
        view_count: Number of logical camera instances in the sensor view.
        pose: Weak callback returning capture positions, world orientations, and an invalidation version.
            Passing False requests only the version, without sampling poses.
            None when the camera writes its poses only through
            :meth:`~isaaclab.renderers.base_renderer.BaseRenderer.update_camera`.
    """

    cfg: CameraCfg
    device: str
    num_instances: int
    camera_prim_paths: tuple[str, ...]
    view_count: int
    pose: WeakMethod | None = None
