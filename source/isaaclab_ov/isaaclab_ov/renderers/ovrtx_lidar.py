# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Utilities for OVRTX LiDAR."""

from __future__ import annotations

import contextlib
import logging
import math
from typing import TYPE_CHECKING, Literal

import numpy as np
import torch
import warp as wp

from isaaclab.utils.warp import ProxyArray

from isaaclab_ov.renderers.ovrtx_compat import uses_ovrtx_08
from isaaclab_ov.renderers.ovrtx_renderer_kernels import copy_dense_lidar_points_kernel

if TYPE_CHECKING:
    from ovrtx import RenderVarParam

    from pxr import Usd

    from isaaclab.sensors import LidarData

logger = logging.getLogger(__name__)

# Bit 6 of the PointCloud Flags channel. See omni::sensors::ElementFlags::VALID.
_VALID_FLAG = 0x40
# rtx::rtxsensor::SensorFrameData::CompactionType::eCompacted
_COMPACTED = 2
# PointCloud coordsType. Spherical Coordinates contain azimuth [deg], elevation [deg], and range [m].
_SPHERICAL = 1


def _lidar_model_prefix() -> str:
    """Return the LidarWpm attribute prefix for the installed OVRTX version."""
    return "omni:sensor:lidar:generic:wpm" if uses_ovrtx_08() else "omni:sensor:LidarWpm"


def _tiled_subsampling_name() -> str:
    """Return the tiled-subsampling attribute name for the installed OVRTX version."""
    return "tiledSubsampling" if uses_ovrtx_08() else "tiledSubSampling"


def _prim_attr(prim: Usd.Prim, name: str, default):
    """Return one authored lidar attribute, or ``default`` when it is absent."""
    value = prim.GetAttribute(name).Get()
    return value if value is not None else default


def _get_receivers_per_tile(prim: Usd.Prim) -> int:
    """Return ``receiversPerTile`` for one lidar prim.

    ``receiversPerTile`` is the number of emitter rows one sensor keeps after subsampling.
    It is the same for every tile.

    The schedule builds one transmitter/receiver pair per emitter row, then keeps:
    - a solid-state scan: floor(rows in that pattern / factor) for each firing pattern, summed
    - a rotary scan: floor(rows in the whole sweep / factor)

    factor is max(tiledSubSampling, 1), so 0 and 1 keep every row.

    Args:
        prim: Lidar prim to read.

    Returns:
        Compact receiver count for one tile. Each selected firing-pattern row is one receiver.
    """
    prefix = _lidar_model_prefix()

    # Only single firing pattern is supported for now.
    num_rows = len(_prim_attr(prim, f"{prefix}:firingPattern:p001:azimuthDeg", []))

    ticks = 1

    if str(_prim_attr(prim, f"{prefix}:scanType", "rotary")) == "rotary":
        start_azimuth_deg = float(_prim_attr(prim, f"{prefix}:validStartAzimuthDeg", 0.0))
        end_azimuth_deg = float(_prim_attr(prim, f"{prefix}:validEndAzimuthDeg", 360.0))
        firing_res_deg = float(_prim_attr(prim, f"{prefix}:rotPatternFiringResDeg", 0.1))

        span = end_azimuth_deg - start_azimuth_deg
        if span <= 0.0:
            span += 360.0

        ticks = math.ceil(span / firing_res_deg)

    receivers_per_tile = ticks * num_rows

    subsampling = int(_prim_attr(prim, f"{prefix}:{_tiled_subsampling_name()}", 0))
    if subsampling > 1:
        receivers_per_tile //= subsampling

    return receivers_per_tile


def _get_max_returns(prim: Usd.Prim) -> int:
    """Return ``maxReturns`` authored on one lidar prim.

    Args:
        prim: Lidar prim to read.

    Returns:
        Number of echoes stored for each receiver.
    """
    prefix = _lidar_model_prefix()
    return max(int(_prim_attr(prim, f"{prefix}:maxReturns", 2)), 0)


def _get_return_processing_mode(prim: Usd.Prim) -> str:
    """Return the return processing mode authored on a lidar prim.

    Args:
        prim: Lidar prim to read.

    Returns:
        ``waveform``, ``directDetector``, or ``directMaterial``.

    Raises:
        RuntimeError: If ``prim`` is invalid.
    """
    prefix = _lidar_model_prefix()
    attr_value = prim.GetAttribute(f"{prefix}:returnProcessingMode").Get()
    return str(attr_value) if attr_value else "waveform"


def resolve_lidar_tile_budget(
    prim: Usd.Prim,
    num_envs: int,
    max_lidars_per_render_product: int | Literal["auto", "all"],
) -> int:
    """Resolve how many lidar tiles one render product should carry.

    The result is the tile count. It does not reserve a slot for the source lidar.

    - ``auto``: How many lidars fit in a uint32 byte buffer, capped at ``num_envs``.
    - ``all``: ``num_envs``. The byte budget is not applied.
    - An integer: That tile count, capped at ``num_envs``. The byte budget is not applied.

    Args:
        prim: Source lidar prim. The budget reads its scan and return mode.
        num_envs: Number of environments in the sensor.
        max_lidars_per_render_product: ``auto``, ``all``, or the requested maximum lidar tiles in one product.

    Returns:
        Lidar-tile count of one render product. ``num_envs`` covers every environment.
    """
    if max_lidars_per_render_product == "auto":
        receivers_per_tile = _get_receivers_per_tile(prim)
        max_returns = _get_max_returns(prim)
        return_processing_mode = _get_return_processing_mode(prim)

        # Peak records are 80 bytes per echo. A waveform histogram is 16 sparse range bins of 128 bytes,
        # and the larger of the two buffers limits the tile.
        peak_bytes_per_tile = receivers_per_tile * max_returns * 80
        if return_processing_mode == "waveform":
            peak_bytes_per_tile = max(receivers_per_tile * 128 * 16, peak_bytes_per_tile)

        # Vulkan storage buffers hold at most this many bytes. No receivers means the buffer does not grow
        # with the tile count.
        storage_buffer_bytes = 2**32 - 1
        num_tiles = num_envs if peak_bytes_per_tile < 1 else storage_buffer_bytes // peak_bytes_per_tile
        if num_tiles < num_envs:
            logger.warning(
                "Lidar %s uses %d bytes, so at most %d lidars can be rendered per product.",
                prim.GetPath(),
                peak_bytes_per_tile,
                num_tiles,
            )
        return min(num_envs, num_tiles)

    # All lidars will be in one product.
    if max_lidars_per_render_product == "all":
        return num_envs

    # Honor the env variable value if it is an integer.
    return min(num_envs, int(max_lidars_per_render_product))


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


def _scalar(param: RenderVarParam) -> int:
    """Read an integer parameter without converting nanoseconds through floating point."""
    values = np.from_dlpack(param)
    if values.size != 1:
        raise RuntimeError(f"OVRTX lidar {param.name} has shape {values.shape}, expected one value.")
    value = int(values.item())
    if not 0 <= value <= 2**63 - 1:
        raise RuntimeError(f"OVRTX lidar {param.name} is outside the nonnegative int64 range: {value}.")
    return value


def is_lidar_timestamp(key: str) -> bool:
    """Recognize both ``timestampNs`` and the ``TimeStampNs`` suffix used by OvRTX."""
    return key.lower().endswith("timestampns")


def _prepare_scan_info(
    params: dict[str, RenderVarParam], lidar_data: LidarData, tile_count: int, skip_leading_tile: bool
) -> dict[str, tuple[ProxyArray, np.ndarray]]:
    """Validate borrowed parameter views before publishing any part of this product's scan."""
    prepared = {}
    for key, param in params.items():
        values = np.from_dlpack(param)
        # A product-wide vector or matrix can have as many rows as there are tiles.
        if key.startswith("tileFrame"):
            if values.ndim == 1 and values.size > tile_count and values.size % tile_count == 0:
                values = values.reshape(tile_count, -1)
            if values.shape[:1] != (tile_count,):
                raise RuntimeError(f"OVRTX lidar {key} has shape {values.shape}, expected {tile_count} tiles.")
            shape = values.shape[1:]
            if (key.endswith("PosM") and shape != (3,)) or (key.endswith("Orientation") and shape != (4,)):
                raise RuntimeError(f"OVRTX lidar {key} has invalid pose shape {values.shape}.")
            values = values[int(skip_leading_tile) :]
        else:
            shape = () if values.shape == (1,) else values.shape

        # Reserve -1 for missing scans without rounding native uint64 nanoseconds through float.
        timestamp = is_lidar_timestamp(key)
        if timestamp and (values.dtype.kind not in "iu" or values.min() < 0 or values.max() > 2**63 - 1):
            raise RuntimeError(f"OVRTX lidar {key} must contain nonnegative int64 timestamps.")
        dtype = wp.int64 if timestamp else wp.dtype_from_numpy(values.dtype)

        buffer = lidar_data.info.get(key)
        if buffer is None:
            default = -1 if timestamp else 0
            buffer = ProxyArray(wp.full((lidar_data.points.shape[0], *shape), default, dtype=dtype, device="cpu"))
        elif buffer.dtype != dtype or buffer.shape[1:] != shape:
            raise RuntimeError(f"OVRTX lidar {key} changed dtype or shape between scans.")
        prepared[key] = (buffer, values)
    return prepared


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
    lidar_data: LidarData,
    *,
    env_mask: wp.array,
    env_mask_cpu: np.ndarray,
    rows: slice,
) -> None:
    """Copy one mapped point cloud and its metadata into the same environment rows.

    On later products the first tile is the prepended source lidar and is dropped.
    Tile ``i`` after that is environment ``i`` within the slice, which is the
    render-product relationship order. Misses stay non-finite. A dense cloud must contain one slot per
    authored ray. A compacted cloud is rejected because it does not identify the authored ray.

    Args:
        mapped: Mapped PointCloud render variable. CUDA clouds must stay mapped until the
            consuming stream completes.
        lidar_data: Destination returns and scan metadata for the sensor.
        env_mask: Sensor-wide mask of environments to write on the simulation device.
        env_mask_cpu: The same mask on the CPU for the mapped parameters.
        rows: Contiguous range of sensor rows belonging to this product.

    Raises:
        KeyError: If a required point-cloud parameter is missing.
        RuntimeError: If the parameters or point layout do not match the destination.
    """
    points = lidar_data.points.torch[rows]
    intensity = lidar_data.intensity.torch[rows]
    valid = lidar_data.valid.torch[rows]
    env_mask = env_mask[rows]
    due = env_mask_cpu[rows]
    num_envs, num_rays, _ = points.shape
    skip_leading_tile = bool(rows.start)
    expected_tiles = num_envs + int(skip_leading_tile)
    params = mapped.params
    tile_count = _scalar(params["tileCount"]) if "tileCount" in params else expected_tiles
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
        stride = _scalar(params["tileStridePoints"])

        if "compactionType" in params and _scalar(params["compactionType"]) == _COMPACTED:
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

        coords_type = _scalar(params["coordsType"])
        if coords_type not in (0, _SPHERICAL):
            raise RuntimeError(f"Unsupported OvRTX lidar coordsType: {coords_type!r}.")
        prepared = _prepare_scan_info(params, lidar_data, tile_count, skip_leading_tile)

        if skip_leading_tile:
            coordinates = coordinates[stride:]
            flags = flags[stride:]
            signal = signal[stride:]
            tile_count -= 1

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

    # Copy before unmapping. A parameter omitted from this scan must not retain an older scan's value.
    for key in lidar_data.info.keys() - params.keys():
        lidar_data.info[key].warp.numpy()[rows][due] = -1 if is_lidar_timestamp(key) else 0
    for key, (buffer, values) in prepared.items():
        target = buffer.warp.numpy()[rows]
        np.copyto(target, values, where=due.reshape((-1,) + (1,) * (target.ndim - 1)))
        lidar_data.info[key] = buffer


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
