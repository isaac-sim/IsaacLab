# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Renderer-related utility helpers."""

import warnings
from collections.abc import Mapping
from typing import TypeVar

ISAAC_RTX_SHOW_ALL_PARTITIONS_BY_DEFAULT_SETTING = "/rtx/scenePartitioning/showAllPartitionsByDefault"
"""RTX setting that exposes partitioned content to cameras without a partition token."""

_CaptureData = TypeVar("_CaptureData")


def find_camera_capture_path(captures: Mapping[str, object], handle: object) -> str | None:
    """Find a registered path in a backend's capture mapping, accepting legacy handles during migration."""
    if isinstance(handle, str):
        return handle if handle in captures else None
    if handle is None:
        warnings.warn(
            "cleanup(None) is deprecated. Call cleanup only for a registered capture.", FutureWarning, stacklevel=3
        )
        return None
    warnings.warn(
        "Passing a render-data object is deprecated. Pass the path returned by create_render_data().",
        FutureWarning,
        stacklevel=3,
    )
    return next((path for path, data in captures.items() if data is handle), None)


def get_camera_capture_data(captures: Mapping[str, _CaptureData], handle: object) -> _CaptureData:
    """Look up the data for a live capture in a backend's mapping."""
    if isinstance(handle, str):
        return captures[handle]
    path = find_camera_capture_path(captures, handle)
    if path is None:
        raise KeyError(handle)
    return captures[path]
