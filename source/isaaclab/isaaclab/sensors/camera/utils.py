# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Helper functions to project between pointcloud and depth images."""

# needed to import for allowing type-hinting: torch.device | str | None
from __future__ import annotations

from collections.abc import Sequence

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
    intrinsic_matrix: np.ndarray | torch.Tensor | wp.array,
    depth: np.ndarray | torch.Tensor | wp.array,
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
    # We use PyTorch here for matrix multiplication since it is compiled with Intel MKL while numpy
    # by default uses OpenBLAS. With PyTorch (CPU), we could process a depth image of size (480, 640)
    # in 0.0051 secs, while with numpy it took 0.0292 secs.

    # convert to numpy matrix
    is_numpy = isinstance(depth, np.ndarray)
    # decide device
    if device is None and is_numpy:
        device = torch.device("cpu")
    # convert depth to torch tensor
    depth = convert_to_torch(depth, dtype=torch.float32, device=device)
    # update the device with the device of the depth image
    # note: this is needed since warp does not provide the device directly
    device = depth.device
    # convert inputs to torch tensors
    intrinsic_matrix = convert_to_torch(intrinsic_matrix, dtype=torch.float32, device=device)
    if position is not None:
        position = convert_to_torch(position, dtype=torch.float32, device=device)
    if orientation is not None:
        orientation = convert_to_torch(orientation, dtype=torch.float32, device=device)
    # compute pointcloud
    depth_cloud = math_utils.unproject_depth(depth, intrinsic_matrix)
    # convert 3D points to world frame
    depth_cloud = math_utils.transform_points(depth_cloud, position, orientation)

    # keep only valid entries if flag is set
    if not keep_invalid:
        depth_cloud = depth_cloud[_valid_points_mask(depth_cloud, depth), ...]

    # return everything according to input type
    if is_numpy:
        return depth_cloud.detach().cpu().numpy()
    else:
        return depth_cloud


def create_pointcloud_from_rgbd(
    intrinsic_matrix: torch.Tensor | np.ndarray | wp.array,
    depth: torch.Tensor | np.ndarray | wp.array,
    rgb: torch.Tensor | wp.array | np.ndarray | tuple[float, float, float] | list[float] | None = None,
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

    A tuple or list supplies one color for every point. Constant colors that fit exactly in ``uint8``
    keep that dtype. Other colors and RGB images use ``float32``. Missing colors default to black.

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
        ValueError: When a constant RGB color does not contain exactly three components, or an RGB image is not
            of shape (H, W, 3) or (H, W, 4).
    """
    if num_channels not in (3, 4):
        raise ValueError(f"Invalid number of channels: {num_channels} != 3 or 4.")

    is_numpy = isinstance(depth, np.ndarray)
    depth = convert_to_torch(depth, dtype=torch.float32, device=device)
    points_xyz = create_pointcloud_from_depth(intrinsic_matrix, depth, True, position, orientation, device=device)
    keep = _valid_points_mask(points_xyz, depth).nonzero().flatten()
    points_xyz = points_xyz[keep]

    if rgb is None:
        points_rgb = torch.zeros_like(points_xyz, dtype=torch.uint8)
    elif isinstance(rgb, (tuple, list)):
        if len(rgb) != 3:
            raise ValueError(f"Input rgb color must contain exactly three components. Received {len(rgb)}.")
        byte_color = all(0 <= value <= 255 and float(value).is_integer() for value in rgb)
        color = convert_to_torch(rgb, device=points_xyz.device, dtype=torch.uint8 if byte_color else torch.float32)
        points_rgb = color.repeat(len(points_xyz), 1)
    else:
        if len(rgb.shape) != 3 or rgb.shape[:2] != depth.shape[:2] or rgb.shape[2] not in (3, 4):
            raise ValueError(f"Expected an RGB or RGBA image matching depth shape {depth.shape}, got {rgb.shape}.")
        rgb = convert_to_torch(rgb, device=points_xyz.device, dtype=torch.float32)
        # Match the (u, v) pixel order of unproject_depth.
        points_rgb = rgb[..., :3].transpose(0, 1).reshape(-1, 3)[keep]

    if normalize_rgb:
        points_rgb = points_rgb.float() / 255

    if num_channels == 4:
        points_rgb = torch.nn.functional.pad(points_rgb, (0, 1), value=1.0)

    if is_numpy:
        return points_xyz.cpu().numpy(), points_rgb.cpu().numpy()
    return points_xyz, points_rgb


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


def _valid_points_mask(points: torch.Tensor, depth: torch.Tensor) -> torch.Tensor:
    """Returns a mask of the points unprojected from valid depth measurements.

    A point is invalid if its pixel has a depth value of 0.0, which marks a missing measurement, or if any of
    its coordinates is not finite, which happens for NaN or infinite depth values. The zero check uses the input
    depth instead of the point coordinates because a zero-depth pixel maps to the camera position, which is a
    finite point in the target frame.

    Args:
        points: The points unprojected from the depth image by :func:`~isaaclab.utils.math.unproject_depth`,
            optionally transformed to a target frame. Shape is (H x W, 3).
        depth: The depth image. Shape is (H, W) or (H, W, 1).

    Returns:
        A boolean mask of the valid points. Shape is (H x W,).
    """
    # flatten(1) handles both depth shapes, and the transpose keeps the (u, v) pixel order used by unproject_depth
    return (depth.flatten(1) != 0).T.flatten() & points.isfinite().all(dim=1)
