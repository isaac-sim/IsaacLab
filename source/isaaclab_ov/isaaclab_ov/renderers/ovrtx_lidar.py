# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Utilities for OVRTX LiDAR."""

from __future__ import annotations

import contextlib
import logging
from typing import TYPE_CHECKING, Literal

import numpy as np
import torch
import warp as wp

from isaaclab_ov.renderers.ovrtx_compat import uses_ovrtx_08
from isaaclab_ov.renderers.ovrtx_renderer_kernels import copy_dense_lidar_points_kernel

if TYPE_CHECKING:
    from pxr import Usd

logger = logging.getLogger(__name__)

# Bit 6 of the PointCloud Flags channel. See omni::sensors::ElementFlags::VALID.
_VALID_FLAG = 0x40
# rtx::rtxsensor::SensorFrameData::CompactionType::eCompacted
_COMPACTED = 2
# PointCloud coordsType. Spherical Coordinates contain azimuth [deg], elevation [deg], and range [m].
_SPHERICAL = 1


def get_return_processing_mode(prim: Usd.Prim) -> str:
    """Return the return processing mode authored on a lidar prim.

    OVRTX 0.8 reads ``omni:sensor:lidar:generic:wpm:returnProcessingMode``. Earlier versions read
    ``omni:sensor:LidarWpm:returnProcessingMode``. A missing attribute is ``waveform``.

    Args:
        prim: Lidar prim to read.

    Returns:
        ``waveform``, ``directDetector``, or ``directMaterial``.
    """
    prefix = "omni:sensor:lidar:generic:wpm" if uses_ovrtx_08() else "omni:sensor:LidarWpm"
    attr_value = prim.GetAttribute(f"{prefix}:returnProcessingMode").Get()
    return str(attr_value) if attr_value else "waveform"


def resolve_lidar_tile_budget(
    prim_path: str,
    num_envs: int,
    max_envs_per_render_product: int | Literal["auto", "all"],
    num_rays: int,
) -> int:
    """Resolve how many lidar tiles one render product should carry.

    ``num_rays`` is the published point count of one lidar after ``tiled_subsampling``. The result is that
    tile count. It does not reserve a slot for the source lidar.

    - ``auto``: How many lidars fit in 4 GiB at 2048 bytes per published point, capped at ``num_envs``.
      No published points return ``num_envs``. A lidar larger than 4 GiB returns 0.
    - ``all``: ``num_envs``.
    - An integer: That tile count, capped at ``num_envs``. The 4 GiB budget is not applied.

    Args:
        prim_path: Lidar prim path included in the auto-split warning.
        num_envs: Number of environments in the sensor.
        max_envs_per_render_product: ``auto``, ``all``, or the requested maximum lidar tiles in one product.
        num_rays: Published points of one lidar.

    Returns:
        Lidar-tile count of one render product. ``num_envs`` covers every environment.
    """
    if max_envs_per_render_product == "auto":
        # Automatic calculation of the budget based on the lidar config. If no rays are emitted by the lidar,
        # the number of lidars per product won't be limited by ovrtx.
        point_cloud_budget = 4 * 1024 * 1024 * 1024  # 4 GiB
        bytes_per_ray = 2048
        max_lidar_count = num_envs if num_rays < 1 else point_cloud_budget // (num_rays * bytes_per_ray)
        if max_lidar_count < num_envs:
            logger.warning(
                "Lidar %s emits %d rays per env, so at most %d lidars can be rendered per product.",
                prim_path,
                num_rays,
                max_lidar_count,
            )
        return min(num_envs, max_lidar_count)

    # All lidars will be in one product.
    if max_envs_per_render_product == "all":
        return num_envs

    # Honor the env variable value if it is an integer.
    return min(num_envs, int(max_envs_per_render_product))


def _as_torch(value, *, clone: bool = True) -> torch.Tensor:
    """Return a Torch view of a DLPack tensor.

    A cloned tensor outlives the mapped render variable. A CUDA view is only valid until the caller
    releases the map on the stream that consumed it.
    """
    try:
        tensor = torch.from_dlpack(value)
    except (TypeError, BufferError, RuntimeError):
        tensor = torch.as_tensor(np.from_dlpack(value))
    if clone:
        return tensor.detach().clone()
    return tensor


def _scalar(mapped, name: str) -> int | None:
    """Read one integer point-cloud parameter. Parameters are always on the CPU."""
    params = mapped.params
    if name not in params:
        return None
    values = np.from_dlpack(params[name]).reshape(-1)
    if values.size == 0:
        return None
    return int(values[0])


def _consuming_torch_stream(device: str):
    """Run Torch ops on the Warp stream that will consume the mapped views.

    A CUDA stream handle of 0 is the legacy default stream and must be preserved. ``None`` means
    Warp has no CUDA stream on this device.
    """
    cuda_stream = wp.get_stream(device).cuda_stream
    if cuda_stream is None:
        return contextlib.nullcontext()
    return torch.cuda.stream(torch.cuda.ExternalStream(cuda_stream, device=device))


def _channel(mapped, name: str, *, clone: bool = True) -> torch.Tensor | None:
    """Return one channel tensor, or None when the point cloud did not publish it."""
    if name not in mapped:
        return None
    return _as_torch(mapped[name], clone=clone)


def copy_tiled_point_cloud(
    mapped,
    points: torch.Tensor,
    intensity: torch.Tensor,
    valid: torch.Tensor,
    *,
    env_mask: wp.array,
    skip_leading_tile: bool = False,
) -> None:
    """Copy one mapped point cloud into per-environment buffers.

    ``points`` has shape ``(num_envs, num_rays, 3)``. When ``skip_leading_tile`` is set, the first tile is the
    prepended source lidar and is dropped. Tile ``i`` after that is environment ``i``, which is the
    render-product relationship order. Misses stay non-finite. A dense cloud must contain one slot per
    authored ray. A compacted cloud is rejected because it does not identify the authored ray.

    Args:
        mapped: Mapped PointCloud render variable. CUDA clouds must stay mapped until the
            consuming stream completes.
        points: Destination positions.
        intensity: Destination intensity, shape ``(num_envs, num_rays)``.
        valid: Destination hit mask, shape ``(num_envs, num_rays)``.
        env_mask: Environments to write, shape ``(num_envs,)``. Other environments keep their returns.
        skip_leading_tile: Drop the source lidar prepended at the start of a later render product.

    Raises:
        RuntimeError: If the tile count, layout, or ray count does not match the destination.
    """
    num_envs, num_rays, _ = points.shape
    tile_count = _scalar(mapped, "tileCount")
    expected_tiles = num_envs + int(skip_leading_tile)
    if tile_count is None:
        tile_count = expected_tiles
    if tile_count != expected_tiles:
        expected = f"{num_envs} environments"
        if skip_leading_tile:
            expected += " and the leading tile"
        raise RuntimeError(f"OVRTX lidar returned {tile_count} tiles for {expected}.")

    coordinates = _channel(mapped, "Coordinates", clone=False)
    flags = _channel(mapped, "Flags", clone=False)
    signal = _channel(mapped, "Intensity", clone=False)

    on_device = (
        coordinates is not None and flags is not None and signal is not None and coordinates.device.type == "cuda"
    )
    if not on_device:
        coordinates = None if coordinates is None else coordinates.detach().clone()
        flags = None if flags is None else flags.detach().clone()
        signal = None if signal is None else signal.detach().clone()

    if coordinates is None or flags is None or signal is None:
        available = list(mapped.keys())
        raise RuntimeError(
            f"OVRTX lidar point cloud is missing Coordinates, Intensity, or Flags. Available: {available}."
        )

    # CUDA layout fixes and the copy kernel must share Warp's stream so unmap(stream=) can
    # wait for every read of the mapped views.
    stream_ctx = _consuming_torch_stream(str(points.device)) if on_device else contextlib.nullcontext()
    with stream_ctx:
        if uses_ovrtx_08() and coordinates.ndim == 3 and coordinates.shape[:2] == (tile_count, 3):
            # OVRTX 0.8 publishes per-tile [tile, xyz, point] component planes.
            coordinates = coordinates.movedim(1, -1).contiguous()
        elif coordinates.shape[-1] != 3:
            if coordinates.shape[0] == 3:
                coordinates = coordinates.transpose(0, 1).contiguous()
            else:
                raise RuntimeError(f"OVRTX lidar Coordinates have shape {tuple(coordinates.shape)}, expected (*, 3).")
        coordinates = coordinates.reshape(-1, 3)
        flags = flags.reshape(-1)
        signal = signal.reshape(-1)
        if coordinates.shape[0] != flags.shape[0] or coordinates.shape[0] != signal.shape[0]:
            raise RuntimeError(
                "OVRTX lidar point-cloud channels disagree:"
                f" Coordinates {coordinates.shape[0]}, Flags {flags.shape[0]}, Intensity {signal.shape[0]}."
            )

        device = points.device
        stride = _scalar(mapped, "tileStridePoints") or 0

        if _scalar(mapped, "compactionType") == _COMPACTED:
            raise RuntimeError(
                "OVRTX returned a compacted lidar cloud. Missed rays must keep their authored slots"
                " until each return can be placed by ray id."
            )

        if stride != num_rays:
            raise RuntimeError(
                f"OVRTX lidar tile has {stride} point slots, but the sensor authored {num_rays}. "
                "include_invalid_points keeps one slot per ray."
            )

        if coordinates.shape[0] != tile_count * stride:
            raise RuntimeError(
                f"OVRTX lidar returned {coordinates.shape[0]} points for {tile_count} tiles of {stride} rays."
            )

        if skip_leading_tile:
            coordinates = coordinates[stride:]
            flags = flags[stride:]
            signal = signal[stride:]
            tile_count -= 1
        if tile_count != num_envs:
            raise RuntimeError(f"OVRTX lidar returned {tile_count} tiles for {num_envs} environments.")

        coords_type = _scalar(mapped, "coordsType")
        if coords_type not in (0, _SPHERICAL):
            raise RuntimeError(f"Unsupported OvRTX lidar coordsType: {coords_type!r}.")
        spherical = coords_type == _SPHERICAL
        if on_device:
            _copy_dense_on_device(
                coordinates, signal, flags, points, intensity, valid, tile_count, stride, spherical, env_mask=env_mask
            )
        else:
            coordinates = coordinates.to(device=device, dtype=points.dtype)
            if spherical:
                azimuth, elevation = torch.deg2rad(coordinates[:, :2]).unbind(dim=1)
                distance = coordinates[:, 2]
                horizontal = distance * elevation.cos()
                coordinates = torch.stack(
                    (horizontal * azimuth.cos(), horizontal * azimuth.sin(), distance * elevation.sin()), dim=1
                )
            signal = signal.to(device=device, dtype=intensity.dtype)
            hit_source = (flags.to(device=device, dtype=torch.int64) & _VALID_FLAG) != 0

            _copy_dense(
                coordinates, signal, hit_source, points, intensity, valid, tile_count, stride, env_mask=env_mask
            )


def _copy_dense(
    coordinates, signal, hits, points, intensity, valid, tile_count: int, stride: int, *, env_mask: wp.array
) -> None:
    """Copy a dense ``(tile, ray)`` cloud. ``hits`` selects the finite returns, ``env_mask`` the written tiles."""
    coordinates = coordinates.reshape(tile_count, stride, 3)
    signal = signal.reshape(tile_count, stride)
    hits = hits.reshape(tile_count, stride)
    filled = torch.where(hits.unsqueeze(-1), coordinates, torch.full_like(coordinates, float("inf")))
    signal = torch.where(hits, signal, torch.zeros_like(signal))
    due = wp.to_torch(env_mask).unsqueeze(-1)
    points.copy_(torch.where(due.unsqueeze(-1), filled, points))
    intensity.copy_(torch.where(due, signal, intensity))
    valid.copy_(torch.where(due, hits, valid))


def _copy_dense_on_device(
    coordinates,
    signal,
    flags,
    points,
    intensity,
    valid,
    tile_count: int,
    stride: int,
    spherical: bool,
    *,
    env_mask: wp.array,
) -> None:
    """Copy a dense CUDA ``(tile, ray)`` cloud into the destination buffers.

    Torch prep and the Warp launch share Warp's current stream. The caller releases the map on that
    stream; this does not wait for the launch.
    """
    count = tile_count * stride
    launch_device = str(points.device)
    with _consuming_torch_stream(launch_device):
        coordinates = coordinates.reshape(count, 3).contiguous()
        signal = signal.reshape(count).contiguous().to(dtype=torch.float32)
        flags = flags.reshape(count).contiguous().to(dtype=torch.int32)
        # Warp resolves string device names. A torch.device object is not one of those names.
        wp.launch(
            copy_dense_lidar_points_kernel,
            dim=count,
            inputs=[
                wp.from_torch(coordinates, dtype=wp.float32),
                wp.from_torch(signal, dtype=wp.float32),
                wp.from_torch(flags, dtype=wp.int32),
                wp.from_torch(points.reshape(count, 3), dtype=wp.vec3f),
                wp.from_torch(intensity.reshape(count), dtype=wp.float32),
                wp.from_torch(valid.reshape(count), dtype=wp.bool),
                spherical,
                env_mask,
                stride,
            ],
            device=launch_device,
        )
