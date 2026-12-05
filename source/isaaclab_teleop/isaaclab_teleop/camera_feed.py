# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Lifecycle management for camera image panels in XR."""

from __future__ import annotations

import logging
import math
from collections.abc import Sequence
from copy import deepcopy
from typing import TYPE_CHECKING, Any

from .isaac_teleop_cfg import XrCameraFeedCfg, XrCameraFeedLayoutCfg

if TYPE_CHECKING:
    from isaaclab.sensors import CameraCfg

    from .ovxr_cfg import OvLibrariesXrCameraFeedCfg
    from .ovxr_renderer import OvxrRendererCfg

logger = logging.getLogger(__name__)

_DLSS_EXEC_MODES = frozenset({"performance", "balanced", "quality", "auto", "rtxaa", "manual"})


def select_ovxr_camera_feeds(
    env_cfg: Any, names: Sequence[str], renderer_cfg: OvxrRendererCfg
) -> list[tuple[str, CameraCfg, XrCameraFeedCfg]]:
    """Validate selected camera feeds and assign their shared renderer before launch.

    Selection order is retained. Each name must identify a scene camera and exactly
    one enabled feed. Validation completes before any camera configuration changes.

    Args:
        env_cfg: Environment configuration containing ``scene`` cameras and ``isaac_teleop`` feeds.
        names: Up to three distinct scene camera names, in panel order.
        renderer_cfg: Shared renderer configuration assigned to the selected cameras in place.

    Returns:
        Camera names and the original camera/feed configuration objects, in selection order.
        These are references to ``env_cfg``, not copies.

    Raises:
        ValueError: If names repeat, exceed the panel limit, or do not resolve to one camera
            and exactly one enabled feed each.
    """
    from isaaclab.sensors import CameraCfg

    if len(names) > 3 or len(names) != len(set(names)):
        raise ValueError("Select up to three unique OVXR camera feeds")
    selected = []
    for name in names:
        camera = getattr(env_cfg.scene, name, None)
        if not isinstance(camera, CameraCfg):
            raise ValueError(f"OVXR camera feed {name!r} is not a configured CameraCfg")
        feeds = [feed for feed in env_cfg.isaac_teleop.xr_camera_feeds if feed.enabled and feed.camera_name == name]
        if len(feeds) != 1:
            raise ValueError(f"OVXR camera feed {name!r} must have exactly one enabled XrCameraFeedCfg")
        selected.append((name, camera, feeds[0]))
    for _name, camera, _feed in selected:
        camera.renderer_cfg = renderer_cfg
    return selected


def resolve_ovxr_camera_configs(
    selected: Sequence[tuple[str, CameraCfg, XrCameraFeedCfg]],
    layout: XrCameraFeedLayoutCfg,
    *,
    max_fps: float,
) -> tuple[OvLibrariesXrCameraFeedCfg, ...]:
    """Resolve selected feeds into OVXR panels without creating native resources.

    A feed's positive update cap limits the caller's rate; zero leaves that rate
    unchanged.

    Args:
        selected: Camera/feed references returned by :func:`select_ovxr_camera_feeds`.
        layout: Head-locked panel layout, including spacing and panel dimensions in metres.
        max_fps: Maximum panel update rate in frames per second; must be finite and positive.

    Returns:
        Panel configurations in selection order. Layout and feed configuration are not mutated.
        Each panel contains a copied camera configuration. Equivalent renderer configurations
        still select the same shared renderer; session preparation takes a further snapshot.

    Raises:
        ValueError: If the layout, feed or rate is invalid or unsupported.
    """
    from .ovxr_cfg import OvLibrariesXrCameraFeedCfg

    _validate_layout_cfg(layout)
    if selected and layout.placement != "head_locked":
        raise ValueError("Kitless XR camera quads require head_locked placement")
    for _name, _camera, feed in selected:
        _validate_feed_cfg(feed, layout.placement)
    feeds = _layout_feed_cfgs(
        [feed for _name, _camera, feed in selected],
        [(camera.width, camera.height) for _name, camera, _feed in selected],
        layout,
    )
    cameras = []
    for (name, camera, _feed), feed in zip(selected, feeds, strict=True):
        cameras.append(
            OvLibrariesXrCameraFeedCfg(
                name=name,
                camera_cfg=camera,
                max_fps=min(max_fps, feed.max_update_hz) if feed.max_update_hz > 0.0 else max_fps,
                panel_width_m=feed.panel_width_m,
                position=(float(feed.offset_m[0]), float(feed.offset_m[1]), -float(feed.distance_m)),
            )
        )
    return tuple(cameras)


def _panel_size_m(cfg: XrCameraFeedCfg, image_size: tuple[int, int]) -> tuple[float, float]:
    width, height = image_size
    if width <= 0 or height <= 0:
        raise ValueError(f"XR camera feed image dimensions must be positive, got {image_size}.")
    return cfg.panel_width_m, cfg.panel_width_m * height / width + (0.04 if cfg.label else 0.0)


def _centered_positions(sizes: list[float], gap: float) -> list[float]:
    cursor = -0.5 * (sum(sizes) + gap * max(0, len(sizes) - 1))
    positions = []
    for size in sizes:
        positions.append(cursor + 0.5 * size)
        cursor += size + gap
    return positions


def _validate_layout_cfg(layout_cfg: XrCameraFeedLayoutCfg) -> None:
    if type(layout_cfg.use_scene_partition) is not bool:
        raise TypeError("XR camera feed layout use_scene_partition must be a bool.")
    if layout_cfg.mode not in {"manual", "horizontal", "vertical", "grid"}:
        raise ValueError(f"Unknown XR camera feed layout mode {layout_cfg.mode!r}.")
    if layout_cfg.placement not in {"viewer_start", "head_locked", "world"}:
        raise ValueError(f"Unknown XR camera feed placement {layout_cfg.placement!r}.")
    if layout_cfg.placement != "world" and (not math.isfinite(layout_cfg.distance_m) or layout_cfg.distance_m <= 0.0):
        raise ValueError("XR camera feed layout distance_m must be finite and positive.")
    if not math.isfinite(layout_cfg.panel_gap_m) or layout_cfg.panel_gap_m < 0.0:
        raise ValueError("XR camera feed layout panel_gap_m must be finite and non-negative.")
    if len(layout_cfg.center_offset_m) != 2 or not all(math.isfinite(value) for value in layout_cfg.center_offset_m):
        raise ValueError("XR camera feed layout center_offset_m must contain two finite values.")
    if type(layout_cfg.max_columns) is not int or layout_cfg.max_columns <= 0:
        raise ValueError("XR camera feed layout max_columns must be positive.")
    if layout_cfg.placement == "world":
        position = layout_cfg.world_position_m
        if position is None or len(position) != 3 or not all(math.isfinite(value) for value in position):
            raise ValueError("XR camera feed layout world_position_m must contain three finite values.")
        orientation = layout_cfg.world_orientation_xyzw
        if len(orientation) != 4 or not all(math.isfinite(value) for value in orientation):
            raise ValueError("XR camera feed layout world_orientation_xyzw must contain four finite values.")
        if math.sqrt(sum(value * value for value in orientation)) <= 1.0e-8:
            raise ValueError("XR camera feed layout world_orientation_xyzw must be non-zero.")


def _layout_feed_cfgs(
    cfgs: list[XrCameraFeedCfg],
    image_sizes: list[tuple[int, int]],
    layout_cfg: XrCameraFeedLayoutCfg,
) -> list[XrCameraFeedCfg]:
    if len(cfgs) != len(image_sizes):
        raise ValueError("XR camera feed configs and image sizes must have the same length.")
    _validate_layout_cfg(layout_cfg)
    resolved = deepcopy(cfgs)
    if layout_cfg.mode == "manual" or not resolved:
        return resolved

    panel_sizes = [_panel_size_m(cfg, size) for cfg, size in zip(resolved, image_sizes, strict=True)]
    center_x, center_y = layout_cfg.center_offset_m
    if layout_cfg.mode == "horizontal":
        xs = _centered_positions([width for width, _ in panel_sizes], layout_cfg.panel_gap_m)
        offsets = [(center_x + x, center_y) for x in xs]
    elif layout_cfg.mode == "vertical":
        ys = _centered_positions([height for _, height in panel_sizes], layout_cfg.panel_gap_m)
        offsets = [(center_x, center_y - y) for y in ys]
    else:
        columns = min(layout_cfg.max_columns, len(resolved))
        rows = [list(range(start, min(start + columns, len(resolved)))) for start in range(0, len(resolved), columns)]
        row_heights = [max(panel_sizes[index][1] for index in row) for row in rows]
        row_ys = _centered_positions(row_heights, layout_cfg.panel_gap_m)
        offsets = [(0.0, 0.0)] * len(resolved)
        for row, row_y in zip(rows, row_ys, strict=True):
            row_xs = _centered_positions([panel_sizes[index][0] for index in row], layout_cfg.panel_gap_m)
            for index, row_x in zip(row, row_xs, strict=True):
                offsets[index] = (center_x + row_x, center_y - row_y)

    for cfg, offset in zip(resolved, offsets, strict=True):
        cfg.offset_m = offset
        cfg.distance_m = layout_cfg.distance_m
    return resolved


def _validate_feed_cfg(cfg: XrCameraFeedCfg, placement: str) -> None:
    if not math.isfinite(cfg.panel_width_m) or cfg.panel_width_m <= 0.0:
        raise ValueError(f"panel_width_m for XR camera feed {cfg.camera_name!r} must be positive.")
    if len(cfg.offset_m) != 2 or not all(math.isfinite(value) for value in cfg.offset_m):
        raise ValueError(f"offset_m for XR camera feed {cfg.camera_name!r} must contain two finite values.")
    if placement != "world" and (not math.isfinite(cfg.distance_m) or cfg.distance_m <= 0.0):
        raise ValueError(f"distance_m for XR camera feed {cfg.camera_name!r} must be positive.")
    if not math.isfinite(cfg.max_update_hz) or cfg.max_update_hz < 0.0:
        raise ValueError(f"max_update_hz for XR camera feed {cfg.camera_name!r} must be finite and non-negative.")
