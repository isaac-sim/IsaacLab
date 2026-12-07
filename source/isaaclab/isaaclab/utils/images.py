# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Camera-image processing shared by observations, visualizers, and recording.

Shared camera-image operations:

- per-modality normalizers :func:`normalize_rgb`, :func:`normalize_depth`, :func:`normalize_normals`
  and :func:`normalize_segmentation`, which share the ``(images, channel_dim, output_channel_dim)``
  layout arguments;
- :func:`normalize_camera_image`, which picks the normalizer from a camera data-type string;
- :class:`CameraFrameStack`, which turns raw camera frames into policy observations with optional
  channel-first layout and frame stacking;
- the fused Warp kernels behind the uint8 fast path of :func:`normalize_rgb`;
- device image composition and display helpers used by visualizers and frame-capture tooling.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from math import isfinite
from typing import Any

import torch
import warp as wp

from .buffers import CameraCircularBufferWarp
from .warp.graph_cache import WarpGraphCache

_RGB_LIKE_PREFIXES: tuple[str, ...] = ("rgb", "albedo", "simple_shading")
_DEPTH_LIKE_PATTERNS: tuple[str, ...] = ("depth", "distance_to")
_NORMALS_PREFIXES: tuple[str, ...] = ("normals",)


"""
Data-type predicates.
"""


def is_rgb_like(data_type: str) -> bool:
    """Whether ``data_type`` is one of the RGB-like camera outputs (rgb, albedo, simple_shading_*).

    Args:
        data_type: The camera data-type string from ``sensor.data.output`` / ``CameraCfg``.

    Returns:
        True if the data type is normalized by :func:`normalize_rgb`.
    """
    return data_type.startswith(_RGB_LIKE_PREFIXES)


def is_depth_like(data_type: str) -> bool:
    """Whether ``data_type`` is one of the depth-like camera outputs (depth, distance_to_*)."""
    return any(p in data_type for p in _DEPTH_LIKE_PATTERNS)


def is_normals_like(data_type: str) -> bool:
    """Whether ``data_type`` is one of the surface-normals camera outputs."""
    return data_type.startswith(_NORMALS_PREFIXES)


"""
Pre-processing.
"""


def resize_images(
    image: torch.Tensor,
    height: int | None = None,
    width: int | None = None,
) -> torch.Tensor:
    """Bilinearly resize a BHWC image batch on its existing device.

    Args:
        image: Four-dimensional ``(B, H, W, C)`` uint8 or floating-point images.
        height: Output height, or None to retain the input height.
        width: Output width, or None to retain the input width.

    Returns:
        Images with shape ``(B, height, width, C)``, preserving dtype and device.
        Matching dimensions return the original tensor; resizing allocates new storage.
        Integer pixels are rounded to nearest before conversion back to uint8.
        Callers that mutate borrowed output must clone it first.
    """
    size = (image.shape[1] if height is None else height, image.shape[2] if width is None else width)
    if image.shape[1:3] == size:
        return image
    resized = torch.nn.functional.interpolate(
        image.permute(0, 3, 1, 2).float(), size=size, mode="bilinear", align_corners=False, antialias=True
    ).permute(0, 2, 3, 1)
    if image.dtype == torch.uint8:
        resized = resized.round().clamp(0, 255)
    return resized.to(image.dtype)


"""
Normalizers.
"""


def normalize_rgb(
    images: torch.Tensor,
    channel_dim: int = -1,
    output_channel_dim: int | None = None,
    mean: float | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Scale a color image to ``[0, 1]`` and subtract a mean.

    Computes ``images / 255 - mean``. 4D ``uint8`` input, including strided views such as the RGB
    channels of an RGBA buffer, runs through a fused Warp kernel that can also convert the layout.
    Other input runs through PyTorch with the same math.

    Args:
        images: Color image. Shape is ``(B, H, W, C)`` or ``(B, C, H, W)``.
        channel_dim: Position of the channel axis in ``images``. Defaults to ``-1``.
        output_channel_dim: Position of the channel axis in the result. Defaults to None,
            which keeps the input layout.
        mean: Constant subtracted after scaling. Defaults to None, which subtracts the per-image,
            per-channel mean over the spatial axes.
        out: Optional contiguous float32 destination with the result's shape and device. Defaults to None,
            which allocates a new image.

            .. warning::

                Reusing ``out`` across an environment step aliases consecutive observations: the
                trainer still holds the previous result when the next call overwrites it. Use
                two alternating buffers, or omit ``out``, when results cross ``env.step()``.

    Returns:
        The normalized float32 image, ``out`` when given.

    Raises:
        ValueError: On the uint8 fast path, if a channel axis does not resolve to 1 or 3, or
            ``out`` does not match the result's shape, dtype or device.
    """
    if images.dtype == torch.uint8 and images.ndim == 4:
        return _normalize_uint8(images, channel_dim, output_channel_dim, mean, out)
    resolved_channel_dim = channel_dim % images.ndim
    spatial_dims = tuple(d for d in range(1, images.ndim) if d != resolved_channel_dim)
    images = images.float() / 255.0
    images -= torch.mean(images, dim=spatial_dims, keepdim=True) if mean is None else mean
    return _move_channels(images, channel_dim, output_channel_dim, out)


def normalize_depth(
    images: torch.Tensor,
    channel_dim: int = -1,
    output_channel_dim: int | None = None,
    invalid_value: float = 0.0,
    max_depth: float | None = None,
    tanh_scale: float | None = None,
    *,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Replace invalid depth values and optionally rescale depth.

    NaN and infinite values, which renderers emit for pixels without a hit, are replaced with
    ``invalid_value``. Depth is then kept metric, or rescaled with one of:

    - ``max_depth``: clip to ``max_depth`` and divide by it, giving ``[0, 1]`` for non-negative depth.
    - ``tanh_scale``: ``tanh(depth / tanh_scale) - 0.5``, giving ``[-0.5, 0.5)`` for non-negative
      depth without a hard range limit.

    Args:
        images: Depth image [m]. Shape is ``(B, H, W, C)`` or ``(B, C, H, W)``.
        channel_dim: Position of the channel axis in ``images``. Defaults to ``-1``.
        output_channel_dim: Position of the channel axis in the result. Defaults to None,
            which keeps the input layout.
        invalid_value: Value for NaN and infinite pixels [m]. Defaults to 0.
        max_depth: Clipping range for linear rescaling [m]. Defaults to None.
        tanh_scale: Depth scale of the ``tanh`` rescaling [m]. Defaults to None.
        out: Optional float destination with the result's shape and device. Defaults to None, which allocates
            a new image.

    Returns:
        The float image, ``out`` when given; metric [m] unless a rescaling is selected.

    Raises:
        ValueError: If both rescalings are set, or the selected scale is not positive and finite.
    """
    if max_depth is not None and tanh_scale is not None:
        raise ValueError("Set at most one of max_depth and tanh_scale.")
    for name, scale in (("max_depth", max_depth), ("tanh_scale", tanh_scale)):
        if scale is not None and not (scale > 0.0 and isfinite(scale)):
            raise ValueError(f"{name} must be positive and finite, received {scale}.")
    # ``out`` in the input layout, so that the result lands in the output layout
    target = None
    if out is not None:
        target = out if output_channel_dim is None else out.movedim(output_channel_dim, channel_dim)
    images = torch.nan_to_num(images, nan=invalid_value, posinf=invalid_value, neginf=invalid_value, out=target)
    if max_depth is not None:
        images.clamp_(max=max_depth).div_(max_depth)
    elif tanh_scale is not None:
        images.div_(tanh_scale).tanh_().sub_(0.5)
    return _move_channels(images, channel_dim, output_channel_dim) if out is None else out


def normalize_normals(
    images: torch.Tensor,
    channel_dim: int = -1,
    output_channel_dim: int | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Map unit surface normals from ``[-1, 1]`` to ``[0, 1]``.

    Args:
        images: Surface normals. Shape is ``(B, H, W, C)`` or ``(B, C, H, W)``.
        channel_dim: Position of the channel axis in ``images``. Defaults to ``-1``.
        output_channel_dim: Position of the channel axis in the result. Defaults to None,
            which keeps the input layout.
        out: Optional float destination with the result's shape and device. Defaults to None,
            which allocates a new image.

    Returns:
        The float image in ``[0, 1]``, ``out`` when given.
    """
    return _move_channels((images + 1.0) * 0.5, channel_dim, output_channel_dim, out)


def normalize_segmentation(
    images: torch.Tensor,
    channel_dim: int = -1,
    output_channel_dim: int | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Convert a segmentation image to a float observation.

    Colorized (``uint8`` RGBA) segmentation is normalized like color with :func:`normalize_rgb`.
    Label-id segmentation (``int32``) is cast to float32 without rescaling, since ids carry no scale.

    Args:
        images: Segmentation image. Shape is ``(B, H, W, C)`` or ``(B, C, H, W)``.
        channel_dim: Position of the channel axis in ``images``. Defaults to ``-1``.
        output_channel_dim: Position of the channel axis in the result. Defaults to None,
            which keeps the input layout.
        out: Optional float32 destination with the result's shape and device. Defaults to None,
            which allocates a new image.

    Returns:
        The float32 image, ``out`` when given.
    """
    if images.dtype == torch.uint8:
        return normalize_rgb(images, channel_dim, output_channel_dim, out=out)
    if out is not None:
        return _move_channels(images, channel_dim, output_channel_dim, out)
    return _move_channels(images.to(torch.float32, copy=True), channel_dim, output_channel_dim)


def normalize_camera_image(
    images: torch.Tensor,
    data_type: str,
    out: torch.Tensor | None = None,
    channel_dim: int = -1,
    output_channel_dim: int | None = None,
) -> torch.Tensor:
    """Normalize a camera image with the default normalizer for its ``data_type``.

    - :func:`is_rgb_like`: :func:`normalize_rgb` with the per-image mean.
    - ``"semantic_segmentation"``: :func:`normalize_segmentation`.
    - :func:`is_depth_like`: :func:`normalize_depth`, replacing invalid values with zero.
    - :func:`is_normals_like`: :func:`normalize_normals`.
    - Otherwise: ``images`` is returned unchanged, apart from the layout.

    Args:
        images: Camera image. Shape and dtype depend on ``data_type``.
        data_type: The camera data-type string.
        out: Optional destination with the result's shape, dtype and device. Defaults to None,
            which returns a new image, or ``images`` itself for an unchanged layout.
        channel_dim: Position of the channel axis in ``images``. Defaults to ``-1``.
        output_channel_dim: Position of the channel axis in the result. Defaults to None,
            which keeps the input layout.

    Returns:
        The normalized image, ``out`` when given.
    """
    if is_rgb_like(data_type) or (data_type == "semantic_segmentation" and images.dtype == torch.uint8):
        return normalize_rgb(images, channel_dim, output_channel_dim, out=out)
    if data_type == "semantic_segmentation":
        return normalize_segmentation(images, channel_dim, output_channel_dim, out=out)
    if is_depth_like(data_type):
        return normalize_depth(images, channel_dim, output_channel_dim, out=out)
    if is_normals_like(data_type):
        return normalize_normals(images, channel_dim, output_channel_dim, out=out)
    return _move_channels(images, channel_dim, output_channel_dim, out)


def _move_channels(
    images: torch.Tensor, channel_dim: int, output_channel_dim: int | None, out: torch.Tensor | None = None
) -> torch.Tensor:
    """Move the channel axis to ``output_channel_dim`` as a contiguous tensor, or copy into ``out`` when given."""
    if out is not None:
        (out if output_channel_dim is None else out.movedim(output_channel_dim, channel_dim)).copy_(images)
        return out
    if output_channel_dim is None:
        return images
    return images.movedim(channel_dim, output_channel_dim).contiguous()


"""
Frame stacking.
"""


class CameraFrameStack:
    """Turn raw camera frames into policy observations, optionally stacking recent frames.

    Each call normalizes one ``(B, H, W, C)`` camera frame, lays it out channel-last or channel-first,
    and, when ``frame_stack > 1``, concatenates the last ``frame_stack`` frames oldest-to-newest along
    the channel axis. After construction or a reset, the history is filled with the current frame.

    ``uint8`` frames are buffered raw and normalized after stacking. This keeps the ring buffer four
    times smaller than float32 and is exact because each frame occupies its own channel slice; it
    requires the normalizer to treat channels independently, as :func:`normalize_rgb` does.

    The frames are kept in a :class:`~isaaclab.utils.buffers.CameraCircularBufferWarp`, which appends a camera's RGB
    view of its RGBA buffer laid out channels first as it is. Each call appends the frame and reads the stack into a
    tensor that the frame stack owns, as one stage of a :class:`~isaaclab.utils.warp.WarpGraphCache`, which replays it
    as a CUDA graph over arrays that stay in place: a normalized frame is written into a tensor that the frame stack
    owns, and a raw frame is appended as it is while it stays at the address of the first one. A raw frame that is not
    contiguous, as that view laid out channels last, or that moves, as a new tensor does, is from then on copied into
    the frame stack's tensor. The returned tensor never aliases the camera or the frame stack's tensors, so it outlives
    the next step.
    """

    def __init__(self, num_envs: int, device: str, frame_stack: int = 1, channel_first: bool = False):
        """Initialize the frame stack.

        Args:
            num_envs: Number of environments.
            device: Device of the ring buffer.
            frame_stack: Number of frames to stack along the channel axis. Defaults to 1.
            channel_first: Whether to return ``(B, C, H, W)`` instead of ``(B, H, W, C)``.
                Defaults to False.

        Raises:
            ValueError: If ``frame_stack`` is less than 1.
        """
        if frame_stack < 1:
            raise ValueError(f"frame_stack must be >= 1, got {frame_stack}.")
        self._channel_dim = 1 if channel_first else -1
        self._buffer: CameraCircularBufferWarp | None = None
        if frame_stack > 1:
            self._buffer = CameraCircularBufferWarp(frame_stack, num_envs, device, stack_dim=self._channel_dim)
        # the latest frame, normalized into or copied into a tensor that the frame stack owns, with its Warp array; and
        # the address of a raw frame appended as it is
        self._frame: tuple[torch.Tensor, wp.array] | None = None
        self._frame_ptr: int | None = None
        # the stacked frames, in a tensor that the frame stack owns, with its Warp array
        self._stacked: tuple[torch.Tensor, wp.array] | None = None
        # appends and reads as one CUDA graph while the frame and the stack stay in place
        self._graphs = WarpGraphCache()

    def reset(self, env_ids: Sequence[int] | torch.Tensor | None = None):
        """Clear the frame history of the given environments.

        Args:
            env_ids: Environments to reset. Defaults to None, which resets all environments.
        """
        if self._buffer is not None:
            self._buffer.reset(batch_ids=env_ids)

    def __call__(
        self,
        images: torch.Tensor,
        normalize: Callable[..., torch.Tensor] | None = None,
        *,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Process the latest camera frame.

        Args:
            images: Raw camera frame. Shape is ``(B, H, W, C)``; may be a view of the camera buffer.
            normalize: Normalizer called as ``normalize(images, channel_dim=..., output_channel_dim=..., out=...)``
                that fills and returns ``out`` when it is a tensor and returns a new float32 tensor otherwise, e.g.
                :func:`normalize_rgb` or a :func:`functools.partial` of it. Defaults to None, which keeps the raw
                values.
            out: Optional destination of the observation, with its shape, dtype and device. Defaults to None, which
                returns a new tensor.

        Returns:
            The observation, ``out`` when given. Shape is ``(B, H, W, K * C)`` or ``(B, K * C, H, W)`` for ``K``
            stacked frames.
        """
        if self._buffer is None:
            if normalize is None:
                frame = images.movedim(-1, self._channel_dim)
                return frame.clone(memory_format=torch.contiguous_format) if out is None else out.copy_(frame)
            return normalize(images, channel_dim=-1, output_channel_dim=self._channel_dim, out=out)

        frame = images.movedim(-1, self._channel_dim)
        if normalize is not None and images.dtype != torch.uint8:
            if self._frame is None:
                self._frame = self._owned(frame.shape, torch.float32)
            frame = normalize(images, channel_dim=-1, output_channel_dim=self._channel_dim, out=self._frame[0])
        stacked = self._stack(frame)
        if normalize is None or images.dtype != torch.uint8:
            return stacked.clone() if out is None else out.copy_(stacked)
        return normalize(stacked, channel_dim=self._channel_dim, output_channel_dim=None, out=out)

    def _raw(self, frame: torch.Tensor) -> wp.array:
        """The raw frame as it is while the buffer takes it and it stays at the first frame's address, else copied into
        the frame stack's own tensor from then on."""
        latest = wp.from_torch(frame)
        if self._frame is None and self._buffer.accepts(latest) and self._frame_ptr in (None, latest.ptr):
            self._frame_ptr = latest.ptr
            return latest
        if self._frame is None:
            self._frame = self._owned(frame.shape, frame.dtype)
            # the graph replays the first frame's address
            self._graphs.invalidate("stack")
        self._frame[0].copy_(frame)
        return self._frame[1]

    def _stack(self, frame: torch.Tensor) -> torch.Tensor:
        """Append a frame and read the kept frames merged along the channel axis, oldest first.

        The LEAPP exporter replaces this method with a Torch circular buffer, so it takes the Torch frame.

        Args:
            frame: The frame, channel axis in place: a raw frame, which may be strided, or the normalized frame in
                the frame stack's tensor. Shape is ``(B, H, W, C)`` or ``(B, C, H, W)``.

        Returns:
            The stacked frames, in the tensor that the frame stack owns. Shape is the frame's with ``K * C`` channels.
        """
        latest = self._frame[1] if self._frame is not None and frame is self._frame[0] else self._raw(frame)
        if self._stacked is None:
            self._stacked = self._owned(self._stacked_shape(frame.shape), frame.dtype)
        self._graphs.capture_or_replay("stack", self._append_and_read, args=(latest, self._stacked[1]))
        return self._stacked[0]

    def _append_and_read(self, latest: wp.array, stacked: wp.array):
        """Append ``latest`` and read the kept frames into ``stacked``."""
        self._buffer.append(latest)
        self._buffer.read_stacked(stacked)

    def _stacked_shape(self, frame_shape: Sequence[int]) -> list[int]:
        """Shape of the stacked frames of frames of ``frame_shape``."""
        shape = list(frame_shape)
        shape[self._channel_dim] *= self._buffer.max_length
        return shape

    def _owned(self, shape: Sequence[int], dtype: torch.dtype) -> tuple[torch.Tensor, wp.array]:
        """A tensor that the frame stack owns, with its Warp array."""
        array = wp.empty(tuple(shape), dtype=wp.dtype_from_torch(dtype), device=self._buffer.device)
        return wp.to_torch(array), array


"""
Fused uint8 normalization.
"""

# Rows reduced per thread in :func:`_uint8_spatial_mean`. Tuned on L40; robust across
# Ampere/Ada/Hopper at R256.
_UINT8_SUM_TILE_HW: int = 32

# int32 partial-sum scratch keyed by (src.shape, device, channel_dim); typically one entry per run.
_uint8_sum_partials_cache: dict[tuple[tuple[int, ...], str, int], torch.Tensor] = {}


@wp.kernel(enable_backward=False)
def _normalize_uint8_kernel(
    src: wp.array4d(dtype=wp.uint8),
    mean: wp.array2d(dtype=wp.float32),
    out: wp.array4d(dtype=wp.float32),
    src_channel_dim: wp.int32,
    out_channel_dim: wp.int32,
):
    """Compute ``out = src / 255 - mean[b, c]``; launch with ``dim=out.shape`` for coalesced writes.

    Args:
        src: Input image. Shape is ``(B, H, W, C)`` or ``(B, C, H, W)``; may be strided.
        mean: Value subtracted per (batch, channel). Shape is ``(B, C)``.
        out: Output image with the channel axis at ``out_channel_dim``.
        src_channel_dim: Channel axis of ``src``, ``1`` or ``3``.
        out_channel_dim: Channel axis of ``out``, ``1`` or ``3``.
    """
    b, d1, d2, d3 = wp.tid()
    if out_channel_dim == 1:
        c = d1
        h = d2
        w = d3
    else:
        c = d3
        h = d1
        w = d2
    if src_channel_dim == 1:
        value = wp.float32(src[b, c, h, w]) / 255.0
    else:
        value = wp.float32(src[b, h, w, c]) / 255.0
    out[b, d1, d2, d3] = value - mean[b, c]


@wp.kernel(enable_backward=False)
def _spatial_sum_uint8_kernel(
    src: wp.array4d(dtype=wp.uint8),
    partials: wp.array3d(dtype=wp.int32),
    tile_size: wp.int32,
    channel_dim: wp.int32,
):
    """Tiled int32 partial sums over the spatial axes; launch with ``dim=(B, ceil(H / tile_size), C)``.

    Args:
        src: Input image. Shape is ``(B, H, W, C)`` or ``(B, C, H, W)``.
        partials: Output partial sums. Shape is ``(B, NUM_TILES, C)``.
        tile_size: Number of H rows reduced per thread.
        channel_dim: Channel axis of ``src``, ``1`` or ``3``.
    """
    b, tile, c = wp.tid()
    h_start = tile * tile_size
    s = wp.int32(0)
    if channel_dim == 1:
        h_end = wp.min(h_start + tile_size, src.shape[2])
        for i in range(h_start, h_end):
            for j in range(src.shape[3]):
                s += wp.int32(src[b, c, i, j])
    else:
        h_end = wp.min(h_start + tile_size, src.shape[1])
        for i in range(h_start, h_end):
            for j in range(src.shape[2]):
                s += wp.int32(src[b, i, j, c])
    partials[b, tile, c] = s


def _normalize_uint8(
    src: torch.Tensor,
    channel_dim: int,
    output_channel_dim: int | None,
    mean: float | None,
    out: torch.Tensor | None,
) -> torch.Tensor:
    """Fused-kernel implementation of :func:`normalize_rgb` for 4D uint8 input."""
    resolved_channel_dim, resolved_output_channel_dim = _resolve_image_channel_dims(channel_dim, output_channel_dim)
    out = _image_output(src, resolved_channel_dim, resolved_output_channel_dim, out)

    if mean is None:
        spatial_dims = tuple(d for d in (1, 2, 3) if d != resolved_channel_dim)
        spatial_size = src.shape[spatial_dims[0]] * src.shape[spatial_dims[1]]
        mean_bc = _uint8_spatial_mean(src, spatial_size * 255.0, resolved_channel_dim)
    else:
        mean_bc = torch.full((src.shape[0], src.shape[resolved_channel_dim]), mean, device=src.device)

    wp.launch(
        kernel=_normalize_uint8_kernel,
        dim=out.shape,
        inputs=[
            wp.from_torch(src, dtype=wp.uint8),
            wp.from_torch(mean_bc, dtype=wp.float32),
            wp.from_torch(out, dtype=wp.float32),
            resolved_channel_dim,
            resolved_output_channel_dim,
        ],
        device=str(src.device),
    )
    return out


def _uint8_spatial_mean(src: torch.Tensor, scale: float, channel_dim: int) -> torch.Tensor:
    """Per-(batch, channel) spatial sum of a uint8 image divided by ``scale``. Shape is ``(B, C)``.

    Per-tile sums stay int32 (overflow-safe up to ~16M values per tile); the final sum is int64.
    """
    if channel_dim == 1:
        b, c, h, _ = src.shape
    else:
        b, h, _, c = src.shape
    device_str = str(src.device)
    cache_key = (src.shape, device_str, channel_dim)
    partials = _uint8_sum_partials_cache.get(cache_key)
    if partials is None:
        num_tiles = (h + _UINT8_SUM_TILE_HW - 1) // _UINT8_SUM_TILE_HW
        # C innermost: adjacent threads read stride-1 along src's trailing dim for BHWC input
        partials = torch.empty((b, num_tiles, c), dtype=torch.int32, device=src.device)
        _uint8_sum_partials_cache[cache_key] = partials

    wp.launch(
        kernel=_spatial_sum_uint8_kernel,
        dim=partials.shape,
        inputs=[
            wp.from_torch(src, dtype=wp.uint8),
            wp.from_torch(partials, dtype=wp.int32),
            _UINT8_SUM_TILE_HW,
            channel_dim,
        ],
        device=device_str,
    )
    return partials.sum(dim=1, dtype=torch.int64).float() / scale


def _resolve_image_channel_dims(channel_dim: int, output_channel_dim: int | None) -> tuple[int, int]:
    """Resolve the input and output channel axes of a 4D image to ``1`` (BCHW) or ``3`` (BHWC)."""
    if output_channel_dim is None:
        output_channel_dim = channel_dim
    resolved_channel_dim = channel_dim + 4 if channel_dim < 0 else channel_dim
    resolved_output_channel_dim = output_channel_dim + 4 if output_channel_dim < 0 else output_channel_dim
    if resolved_channel_dim not in (1, 3) or resolved_output_channel_dim not in (1, 3):
        raise ValueError(
            f"channel_dim and output_channel_dim must resolve to 1 (BCHW) or 3 (BHWC) for 4D input;"
            f" got channel_dim={channel_dim} -> {resolved_channel_dim},"
            f" output_channel_dim={output_channel_dim} -> {resolved_output_channel_dim}"
        )
    return resolved_channel_dim, resolved_output_channel_dim


def _image_output(
    src: torch.Tensor, channel_dim: int, output_channel_dim: int, out: torch.Tensor | None
) -> torch.Tensor:
    """Allocate, or validate, the contiguous float32 output of an image kernel."""
    output_shape = src.movedim(channel_dim, output_channel_dim).shape
    if out is None:
        return torch.empty(output_shape, dtype=torch.float32, device=src.device)
    if out.shape != output_shape or out.dtype != torch.float32 or out.device != src.device:
        raise ValueError(
            f"out shape/dtype/device mismatch: expected {tuple(output_shape)}/float32/{src.device},"
            f" got {tuple(out.shape)}/{out.dtype}/{out.device}"
        )
    if not out.is_contiguous():
        raise ValueError("out must be contiguous")
    return out


"""
Display helpers.
"""


def normalize_camera_output_for_display(
    tensor: torch.Tensor, data_type: str, *, value_range: tuple[float, float] | None = None
) -> torch.Tensor:
    """Convert camera channels for display and optionally apply reference normalization bounds.

    Args:
        tensor: Camera output tensor.
        data_type: Camera output type, such as ``rgb``, ``depth`` or ``normals``.
        value_range: Bounds applied after channel conversion. Defaults to None, which scales
            depth by its maximum and divides HDR by 255. Valid explicit bounds retain HDR
            values before scaling. Nonfinite, reversed, or equal bounds use the default
            display behavior. Callers providing explicit bounds must supply finite pixels;
            default depth display replaces nonfinite pixels with zero.

    Returns:
        The converted float32 tensor. Values outside explicit bounds are not clamped.
    """
    if value_range is not None:
        range_min, range_max = value_range
        if not (isfinite(range_min) and isfinite(range_max) and range_min < range_max):
            value_range = None
    normalized = tensor.float()
    depth_output = data_type in ("depth", "distance_to_camera", "distance_to_image_plane")

    if depth_output or (value_range is not None and (is_depth_like(data_type) or data_type == "rgb_hdr")):
        if value_range is None:
            normalized = torch.nan_to_num(normalized, nan=0.0, posinf=0.0, neginf=0.0)
    elif data_type == "albedo":
        normalized = normalized[..., :3] / 255.0
    elif data_type == "normals":
        normalized = (normalized + 1.0) * 0.5
    elif data_type == "motion_vectors":
        # Motion vectors are per-pixel (u, v) offsets that can be positive or negative. Clamp to [-1, 1],
        # remap to [0, 1], and pack the two channels into an RGB image (u -> R, v -> G, unused B -> 0)
        # so the result can be composed into a grid and saved as an image.
        uv = normalized[..., :2].clamp(-1.0, 1.0)
        uv = (uv + 1.0) * 0.5
        normalized = torch.cat([uv, torch.zeros_like(uv[..., :1])], dim=-1)
    else:
        normalized = normalized / 255.0

    if value_range is not None:
        if value_range != (0.0, 1.0):
            range_min, range_max = value_range
            normalized = (normalized - range_min) / (range_max - range_min)
    elif depth_output:
        max_val = normalized.max()
        if max_val > 0:
            normalized = normalized / max_val
    return normalized


def make_camera_output_grid(images: torch.Tensor) -> torch.Tensor:
    """Make a grid of images from a tensor of shape (B, H, W, C)."""
    from torchvision.utils import make_grid

    return make_grid(torch.swapaxes(images.unsqueeze(1), 1, -1).squeeze(-1), nrow=round(images.shape[0] ** 0.5))


_CAMERA_CHANNEL_KEYS = {
    "rgb": (
        "rgb",
        "rgba",
        "simple_shading_full_mdl",
        "albedo",
        "simple_shading_diffuse_mdl",
        "simple_shading_constant_diffuse",
    ),
    "depth": ("depth", "distance_to_image_plane"),
    "segmentation": ("semantic_segmentation", "instance_segmentation"),
    "normals": ("normals",),
}


def sensor_key_for_gt_type(
    gt_type: str, available_keys: frozenset[str] | None = None, *, required: bool = True
) -> str | None:
    """Bind a display channel to its available sensor output.

    Args:
        gt_type: Display channel: rgb, depth, normals, or segmentation.
        available_keys: Sensor output names. None returns the primary output name.
        required: Whether a missing output raises; False skips incompatible automatic sources.

    Returns:
        The matching sensor key, or None when absent and not required.

    Raises:
        ValueError: If the display channel is unknown.
        KeyError: If no matching output is available and required is True.
    """
    if gt_type not in _CAMERA_CHANNEL_KEYS:
        raise ValueError(f"GT type {gt_type!r} is not supported. Valid types: {sorted(_CAMERA_CHANNEL_KEYS)}")
    keys = _CAMERA_CHANNEL_KEYS[gt_type]
    if available_keys is None:
        return keys[0]
    for key in keys:
        if key in available_keys:
            return key
    if not required:
        return None
    raise KeyError(f"No sensor output found for GT type {gt_type!r}. Tried {keys}; available: {sorted(available_keys)}")


DISPLAY_CHANNELS = ("rgb", "depth", "normals", "segmentation")
"""Display channels in the order a viewer lists them; each has a colorizing kernel in :func:`compose_image`."""


def display_channels(available_keys) -> tuple[str, ...]:
    """Return the display channels a sensor can show, in :data:`DISPLAY_CHANNELS` order.

    Args:
        available_keys: Output names of the sensor, such as its ``data_types``.

    Returns:
        The channels among rgb, depth, normals, and segmentation that the sensor provides.
    """
    keys = frozenset(available_keys)
    return tuple(c for c in DISPLAY_CHANNELS if sensor_key_for_gt_type(c, keys, required=False) is not None)


def resolve_display_channels(requested, available_keys) -> tuple[str, ...]:
    """Choose the channels to show for a sensor: the requested ones it provides, else its first channel.

    Args:
        requested: Channels asked for, in display order.
        available_keys: Output names of the sensor, such as its ``data_types``.

    Returns:
        The channels to show, or an empty tuple when the sensor provides nothing a viewer can display.
    """
    provided = display_channels(available_keys)
    return tuple(c for c in requested if c in provided) or provided[:1]


def compose_image(
    output: wp.array,
    sources: tuple[wp.array, ...],
    env_ids: wp.array,
    gt_types: tuple[str, ...],
    depth_colors: wp.array,
    *,
    depth_min: float = 0.1,
    depth_max: float = 10.0,
) -> None:
    """Write selected, colorized tiles into caller-owned RGBA storage on the source device.

    This operation allocates no pixel buffers, reads no pixels on the host, and never accesses a camera
    or renderer. The caller validates array layouts, owns stream ordering, and keeps source and output
    storage alive until the queued kernels complete.

    Args:
        output: Contiguous uint8 RGBA array sized for complete environment/channel tiles, shape [H, W, 4].
        sources: Published channel arrays with matching [N, H, W] dimensions, all on the output device.
        env_ids: Selected source rows, as an int32 array on the output device.
        gt_types: Display channels corresponding to sources: rgb, depth, normals, or segmentation.
        depth_colors: Uint8 color table on the output device, shape [256, 3] for depth or [0, 3] otherwise.
        depth_min: Near end of the depth color scale [m].
        depth_max: Far end of the depth color scale [m].
    """
    height, width = sources[0].shape[1:3]
    columns = output.shape[1] // (width * len(sources))
    tile_count = output.shape[0] // height * columns
    depth_span = max(depth_max - depth_min, 1e-6)
    for channel, (source, gt) in enumerate(zip(sources, gt_types, strict=True)):
        wp.launch(
            _IMAGE_COMPOSITION_KERNELS[gt],
            dim=(tile_count, height, width),
            inputs=[source, env_ids, depth_colors, channel, len(sources), columns, depth_min, depth_span, output],
            device=output.device,
        )


def _make_image_composition_kernel(gt_type: str):
    """Specialize channel colorization at compilation; share only the tiling implementation."""

    @wp.kernel(enable_backward=False)
    def compose(
        source: wp.array(dtype=Any, ndim=4),
        env_ids: wp.array(dtype=wp.int32),
        colors: wp.array(dtype=wp.uint8, ndim=2),
        channel: int,
        num_channels: int,
        columns: int,
        depth_min: float,
        depth_span: float,
        output: wp.array(dtype=wp.uint8, ndim=3),
    ):
        tile, y, x = wp.tid()
        dst_y = tile // columns * source.shape[1] + y
        dst_x = (tile % columns * num_channels + channel) * source.shape[2] + x
        rgb = wp.vec3(0.0)
        if tile < env_ids.shape[0]:
            env = env_ids[tile]
            if wp.static(gt_type == "rgb"):
                rgb = wp.vec3(float(source[env, y, x, 0]), float(source[env, y, x, 1]), float(source[env, y, x, 2]))
            elif wp.static(gt_type == "depth"):
                value = float(source[env, y, x, 0])
                if not wp.isnan(value):
                    normalized = wp.clamp((value - depth_min) / depth_span, 0.0, 1.0)
                    index = wp.min(int(normalized * 256.0), 255)
                    rgb = wp.vec3(float(colors[index, 0]), float(colors[index, 1]), float(colors[index, 2]))
            elif wp.static(gt_type == "normals"):
                for c in range(3):
                    value = float(source[env, y, x, c])
                    if not wp.isnan(value):
                        rgb[c] = wp.clamp((value + 1.0) * 127.5, 0.0, 255.0)
            else:
                identifier = wp.int32(source[env, y, x, 0])
                if source.shape[3] >= 3:
                    identifier += wp.int32(source[env, y, x, 1]) * 256
                    identifier += wp.int32(source[env, y, x, 2]) * 65536
                rgb = wp.vec3(40.0)
                if identifier != 0:
                    # Match the established ID palette without enumerating IDs on the host.
                    hue = wp.float64(identifier) * wp.float64(0.6180339887)
                    h6 = (hue - wp.floor(hue)) * wp.float64(6.0)
                    sector = int(h6) % 6
                    fraction = h6 - wp.floor(h6)
                    v = wp.float64(0.90)
                    p = v * wp.float64(0.25)
                    q = v * (wp.float64(1.0) - wp.float64(0.75) * fraction)
                    t = v * (wp.float64(1.0) - wp.float64(0.75) * (wp.float64(1.0) - fraction))
                    hsv = wp.vec3d(v, t, p)
                    if sector == 1:
                        hsv = wp.vec3d(q, v, p)
                    elif sector == 2:
                        hsv = wp.vec3d(p, v, t)
                    elif sector == 3:
                        hsv = wp.vec3d(p, q, v)
                    elif sector == 4:
                        hsv = wp.vec3d(t, p, v)
                    elif sector == 5:
                        hsv = wp.vec3d(v, p, q)
                    for c in range(3):
                        rgb[c] = float(int(hsv[c] * wp.float64(255.0)))
        for c in range(3):
            output[dst_y, dst_x, c] = wp.uint8(rgb[c])
        output[dst_y, dst_x, 3] = wp.uint8(255)

    return compose


_IMAGE_COMPOSITION_KERNELS = {
    gt: _make_image_composition_kernel(gt) for gt in ("rgb", "depth", "normals", "segmentation")
}
