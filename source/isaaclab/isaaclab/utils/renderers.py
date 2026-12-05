# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Renderer-related utility helpers."""

from __future__ import annotations

import os
import warnings
from collections.abc import Mapping
from typing import TYPE_CHECKING, TypeVar

if TYPE_CHECKING:
    import warp as wp

    from ..renderers import Update
    from .warp import ProxyArray

ISAAC_RTX_SHOW_ALL_PARTITIONS_BY_DEFAULT_SETTING = "/rtx/scenePartitioning/showAllPartitionsByDefault"
"""RTX setting that exposes partitioned content to cameras without a partition token."""

_SCENE_PARTITION_ENV_VAR = "ISAAC_LAB_ENABLE_ISAAC_RTX_PER_ENV_SCENE_PARTITION"


def isaac_rtx_per_env_scene_partition_enabled() -> bool:
    """Return the legacy environment-derived default for Isaac RTX scene partitioning.

    :class:`~isaaclab_isaacsim.renderers.IsaacRtxRendererCfg` uses this helper as
    the construction default for ``enable_scene_partitioning``. Partitioning
    is enabled when the environment variable is absent. Set
    ``ISAAC_LAB_ENABLE_ISAAC_RTX_PER_ENV_SCENE_PARTITION=0`` to disable authoring of
    ``primvars:omni:scenePartition`` and ``omni:scenePartition`` on the USD stage.
    This setting does not affect OVRTX scene partitioning.

    Raises:
        ValueError: If the environment variable is set to a value other than ``"0"`` or ``"1"``.
    """
    value = os.environ.get(_SCENE_PARTITION_ENV_VAR)
    if value is None:
        return True
    if value not in {"0", "1"}:
        raise ValueError(f"Invalid value for {_SCENE_PARTITION_ENV_VAR}: {value!r}. Expected '0' or '1'.")
    return value == "1"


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


def camera_update_columns(update: Update, view_count: int, device: str | wp.Device) -> dict[str, ProxyArray]:
    """Unpack one pose sample or runtime calibration in sensor view order.

    Pose columns contain world positions and xyzw world orientations, with optional intrinsic
    matrices for initial calibration. Runtime calibration pairs intrinsic matrices with a
    projection parameter array. Its five rows are focal length, horizontal and vertical aperture,
    and horizontal and vertical aperture offsets, all in the scene's camera length units.

    The sensor reuses the calibration buffers after the write. Backends must consume them before
    returning or order their reads on the producing Warp stream.
    """
    import warp as wp

    from ..renderers import WriteMode
    from .warp import ProxyArray

    if update.write_mode is not WriteMode.UPSERT:
        raise NotImplementedError("Camera writes only update existing render products.")
    dtypes = {
        "camera:position": wp.vec3f,
        "camera:orientation": wp.quatf,
        "camera:intrinsics": wp.mat33f,
        "camera:projectionParameters": wp.float32,
    }
    columns: dict[str, ProxyArray] = {}
    for name, value in zip(update.attributes, update.columns, strict=True):
        if name not in dtypes or name in columns:
            raise ValueError(f"Unexpected or repeated camera attribute {name!r}.")
        shape = (5, view_count) if name == "camera:projectionParameters" else (view_count,)
        if (
            not isinstance(value, (ProxyArray, wp.array))
            or value.dtype != dtypes[name]
            or value.shape != shape
            or value.device != device
        ):
            raise ValueError(f"{name} requires shape {shape} and dtype {dtypes[name].__name__} on {device}.")
        columns[name] = value if isinstance(value, ProxyArray) else ProxyArray(value)
    if "camera:projectionParameters" in columns:
        if columns.keys() != {"camera:intrinsics", "camera:projectionParameters"}:
            raise ValueError("Runtime calibration requires camera:intrinsics and camera:projectionParameters together.")
    elif "camera:position" not in columns or "camera:orientation" not in columns:
        raise ValueError("Expected camera:position and camera:orientation, with optional camera:intrinsics.")
    return columns
