# Copyright (c) 2022-2027, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Helper functions to project between pointcloud and depth images."""

# needed to import for allowing type-hinting: torch.device | str | None
from __future__ import annotations

from collections.abc import Sequence
from numbers import Integral

import numpy as np
import torch
import warp as wp

from ...utils import math as math_utils
from ...utils.array import TensorData, convert_to_torch

"""
Depth <-> Pointcloud conversions.
"""


def transform_points(
    points: TensorData,
    position: Sequence[float] | None = None,
    orientation: Sequence[float] | None = None,
    device: torch.device | str | None = None,
) -> np.ndarray | torch.Tensor:
    r"""Transform input points in a given frame to a target frame.

    This function transforms points from a source frame to a target frame. The transformation is defined by the
    position ``t`` and orientation ``R`` of the source frame expressed in the target frame.

    .. math::
        p_{target} = R \times p_{source} + t

    If either the inputs `position` and `orientation` are None, the corresponding transformation is not applied.

    Args:
        points: An array or tensor of shape (P, 3) or (N, P, 3) containing 3D points in the source frame.
        position: The position of source frame in target frame. Defaults to None.
        orientation: The orientation (x, y, z, w) of source frame in target frame.
            Defaults to None.
        device: The device for torch where the computation
            should be executed. Defaults to None, i.e. takes the device that matches the depth image.

    Returns:
        Transformed points in the target frame, with shape (P, 3) or (N, P, 3).
        If the input is a numpy array, the output is a numpy array. Otherwise, it is a torch tensor.
    """
    # check if numpy
    is_numpy = isinstance(points, np.ndarray)
    # decide device
    if device is None and is_numpy:
        device = torch.device("cpu")
    # convert to torch
    points = convert_to_torch(points, dtype=torch.float32, device=device)
    # update the device with the device of the depth image
    # note: this is needed since warp does not provide the device directly
    device = points.device
    # apply rotation
    if orientation is not None:
        orientation = convert_to_torch(orientation, dtype=torch.float32, device=device)
    # apply translation
    if position is not None:
        position = convert_to_torch(position, dtype=torch.float32, device=device)
    # apply transformation
    points = math_utils.transform_points(points, position, orientation)

    # return everything according to input type
    if is_numpy:
        return points.detach().cpu().numpy()
    else:
        return points


def create_pointcloud_from_depth(
    intrinsic_matrix: TensorData,
    depth: TensorData,
    keep_invalid: bool = False,
    position: Sequence[float] | None = None,
    orientation: Sequence[float] | None = None,
    device: torch.device | str | None = None,
) -> np.ndarray | torch.Tensor:
    r"""Creates pointcloud from input depth image and camera intrinsic matrix.

    This function creates a pointcloud from a depth image and camera intrinsic matrix. The pointcloud is
    computed using the following equation:

    .. math::
        p_{camera} = K^{-1} \times [u, v, 1]^T \times d

    where :math:`K` is the camera intrinsic matrix, :math:`u` and :math:`v` are the pixel coordinates and
    :math:`d` is the depth value at the pixel.

    Additionally, the pointcloud can be transformed from the camera frame to a target frame by providing
    the position ``t`` and orientation ``R`` of the camera in the target frame:

    .. math::
        p_{target} = R_{target} \times p_{camera} + t_{target}

    Args:
        intrinsic_matrix: A (3, 3) array providing camera's calibration matrix.
        depth: An array of shape (H, W) with values encoding the depth measurement.
        keep_invalid: Whether to keep invalid points in the cloud or not. Invalid points
            correspond to pixels with depth values 0.0, NaN or infinity. Defaults to False.
        position: The position of the camera in a target frame. Defaults to None.
        orientation: The orientation (x, y, z, w) of the camera in a target frame. Defaults to None.
        device: The device for torch where the computation should be executed.
            Defaults to None, i.e. takes the device that matches the depth image.

    Returns:
        An array/tensor of shape (N, 3) comprising of 3D coordinates of points.
        The returned datatype is torch if input depth is of type torch.tensor or wp.array. Otherwise, a np.ndarray
        is returned.
    """
    points, _ = _unproject_pixels(intrinsic_matrix, depth, position, orientation, device, keep_invalid=keep_invalid)
    return points.detach().cpu().numpy() if isinstance(depth, np.ndarray) else points


def create_pointcloud_from_rgbd(
    intrinsic_matrix: TensorData,
    depth: TensorData,
    rgb: TensorData | tuple[float, float, float] | list[float] | None = None,
    normalize_rgb: bool = False,
    position: Sequence[float] | None = None,
    orientation: Sequence[float] | None = None,
    device: torch.device | str | None = None,
    num_channels: int = 3,
) -> tuple[torch.Tensor, torch.Tensor] | tuple[np.ndarray, np.ndarray]:
    """Creates pointcloud from input depth image and camera transformation matrix.

    This function provides the same functionality as :meth:`create_pointcloud_from_depth` but also allows
    to provide the RGB values for each point. Invalid points, i.e. pixels with depth values 0.0, NaN or
    infinity, are removed together with their colors.

    A tuple or list supplies one color for every point. Use three integers in [0, 255] for ``uint8``
    output. Colors with a floating-point component, RGB images and normalized colors use ``float32``.
    Missing colors default to black. When ``num_channels == 4``, opaque alpha is ``255`` for ``uint8``
    outputs, ``255.0`` for unnormalized integer RGB/RGBA images, and ``1.0`` for floating-point, boolean,
    or normalized colors.

    Args:
        intrinsic_matrix: A (3, 3) array/tensor providing camera's calibration matrix.
        depth: An array/tensor of shape (H, W) with values encoding the depth measurement.
        rgb: Color for generated point cloud. Defaults to None.
        normalize_rgb: Divide RGB values by 255. Leave disabled for colors already in [0, 1].
        position: The position of the camera in a target frame. Defaults to None.
        orientation: The orientation `(x, y, z, w)` of the camera in a target frame. Defaults to None.
        device: The device for torch where the computation should be executed. Defaults to None, in which case
            it takes the device that matches the depth image.
        num_channels: Number of color channels in the point cloud, either 3 (RGB) or 4 (RGBA). Defaults to 3.

    Returns:
        A tuple of arrays or tensors containing point coordinates of shape (N, 3) and colors of shape
        (N, num_channels), respectively.
        The returned datatype is torch if input depth is of type torch.tensor or wp.array. Otherwise, a np.ndarray
        is returned.

    Raises:
        ValueError: If an integer color is outside [0, 255], a constant color has the wrong number of components,
            or an RGB or RGBA image does not match the depth image dimensions.
    """
    if num_channels not in (3, 4):
        raise ValueError(f"Invalid number of channels: {num_channels} != 3 or 4.")

    points, pixels = _unproject_pixels(intrinsic_matrix, depth, position, orientation, device)
    is_integer_rgb_image = False
    if rgb is None:
        colors = torch.zeros_like(points, dtype=torch.uint8)
    elif isinstance(rgb, (tuple, list)):
        if len(rgb) != 3:
            raise ValueError(f"Input rgb color must contain exactly three components. Received {len(rgb)}.")
        dtype = torch.uint8 if all(isinstance(channel, Integral) for channel in rgb) else torch.float32
        if dtype == torch.uint8 and not all(0 <= channel <= 255 for channel in rgb):
            raise ValueError(f"Integer RGB components must be in [0, 255]. Received {rgb}.")
        colors = convert_to_torch(rgb, device=points.device, dtype=dtype)
    else:
        if len(rgb.shape) != 3 or rgb.shape[:2] != depth.shape[:2] or rgb.shape[2] not in (3, 4):
            raise ValueError(f"Expected an RGB or RGBA image matching depth shape {depth.shape}, got {rgb.shape}.")
        is_integer_rgb_image = num_channels == 4 and not normalize_rgb and _is_integer_array(rgb)
        image = convert_to_torch(rgb, device=points.device, dtype=torch.float32)
        colors = image[..., :3][pixels]

    if normalize_rgb:
        colors = colors.float() / 255
    if num_channels == 4:
        alpha = 255 if colors.dtype == torch.uint8 else (255.0 if is_integer_rgb_image else 1.0)
        colors = torch.nn.functional.pad(colors, (0, 1), value=alpha)
    if colors.ndim == 1:
        colors = colors.repeat(len(points), 1)

    if isinstance(depth, np.ndarray):
        return points.cpu().numpy(), colors.cpu().numpy()
    return points, colors


def save_images_to_file(images: torch.Tensor, file_path: str):
    """Save images to file.

    Args:
        images: A tensor of shape (N, H, W, C) containing the images.
        file_path: The path to save the images to.
    """
    from torchvision.utils import make_grid, save_image

    save_image(
        make_grid(torch.swapaxes(images.unsqueeze(1), 1, -1).squeeze(-1), nrow=round(images.shape[0] ** 0.5)), file_path
    )


def _is_integer_array(array: TensorData) -> bool:
    """Return whether an array/tensor has an integer dtype without synchronizing device memory."""
    if isinstance(array, torch.Tensor):
        return not array.is_floating_point() and not array.is_complex() and array.dtype != torch.bool
    if isinstance(array, np.ndarray):
        return np.issubdtype(array.dtype, np.integer)
    if isinstance(array, wp.array):
        return array.dtype not in (wp.float16, wp.float32, wp.float64, wp.bool)
    return False


def _unproject_pixels(
    intrinsic_matrix: TensorData,
    depth: TensorData,
    position: Sequence[float] | None,
    orientation: Sequence[float] | None,
    device: torch.device | str | None,
    *,
    keep_invalid: bool = False,
) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
    """Return the points and their source image indices, skipping selection when all pixels are kept."""
    depth = convert_to_torch(depth, dtype=torch.float32, device=device)
    intrinsic_matrix = convert_to_torch(intrinsic_matrix, dtype=torch.float32, device=depth.device)
    points = math_utils.unproject_depth(depth, intrinsic_matrix)
    if position is not None or orientation is not None:
        points = transform_points(points, position, orientation)
    if keep_invalid:
        return points, None

    # unproject_depth visits (u, v) in order. Images are indexed by (v, u).
    depth = depth.flatten(1).T
    points = points.view(*depth.shape, 3)
    u, v = torch.where((depth != 0) & points.isfinite().all(dim=-1))
    return points[u, v], (v, u)
