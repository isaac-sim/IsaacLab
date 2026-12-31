# Copyright (c) 2024-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0


import enum
import os
import tempfile
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
import PIL.Image
import torch
import warp as wp
import yaml
from PIL import ImageDraw

from pxr import Kind, Sdf, Usd, UsdGeom, UsdShade

from isaaclab.terrains.height_field.utils import to_discrete_units


@dataclass
class Point2d:
    x: float
    y: float


ROS_FREESPACE_THRESH_DEFAULT = 0.196
ROS_OCCUPIED_THRESH_DEFAULT = 0.65

OCCUPANCY_MAP_DEFAULT_Z_MIN = 0.1
OCCUPANCY_MAP_DEFAULT_Z_MAX = 0.62
OCCUPANCY_MAP_DEFAULT_CELL_SIZE = 0.05


class OccupancyMapDataValue(enum.IntEnum):
    UNKNOWN = 0
    FREESPACE = 1
    OCCUPIED = 2

    def ros_image_value(self, negate: bool = False) -> int:
        values = [0, 127, 255]

        if negate:
            values = values[::-1]

        if self == OccupancyMapDataValue.OCCUPIED:
            return values[0]
        elif self == OccupancyMapDataValue.UNKNOWN:
            return values[1]
        else:
            return values[2]


class OccupancyMapMergeMethod(enum.IntEnum):
    UNION = 0
    INTERSECTION = 1


_GRID_ROUND_OFF = wp.constant(8 * float(np.finfo(float).eps))


@wp.kernel
def _occupancy_area_kernel(
    source: wp.array2d(dtype=Any), matrix: wp.mat33d, round_off: wp.vec2d, output: wp.array2d(dtype=wp.bool)
):
    row, col = wp.tid()
    x, y = wp.float64(col) + wp.float64(0.5), wp.float64(row) + wp.float64(0.5)
    center_x = matrix[0, 0] * x + matrix[0, 1] * y + matrix[0, 2]
    center_y = matrix[1, 0] * x + matrix[1, 1] * y + matrix[1, 2]
    half_x = (wp.abs(matrix[0, 0]) + wp.abs(matrix[0, 1])) * wp.float64(0.5)
    half_y = (wp.abs(matrix[1, 0]) + wp.abs(matrix[1, 1])) * wp.float64(0.5)
    error_x = round_off[0] + wp.float64(_GRID_ROUND_OFF) * (
        wp.abs(matrix[0, 0] * x) + wp.abs(matrix[0, 1] * y) + wp.abs(matrix[0, 2]) + half_x
    )
    error_y = round_off[1] + wp.float64(_GRID_ROUND_OFF) * (
        wp.abs(matrix[1, 0] * x) + wp.abs(matrix[1, 1] * y) + wp.abs(matrix[1, 2]) + half_y
    )
    x0 = wp.clamp(int(wp.floor(center_x - half_x + error_x)), 0, source.shape[1])
    x1 = wp.clamp(int(wp.ceil(center_x + half_x - error_x)), 0, source.shape[1])
    y0 = wp.clamp(int(wp.floor(center_y - half_y + error_y)), 0, source.shape[0])
    y1 = wp.clamp(int(wp.ceil(center_y + half_y - error_y)), 0, source.shape[0])
    output[row, col] = False
    for source_y in range(y0, y1):
        for source_x in range(x0, x1):
            if source[source_y, source_x] != wp.static(OccupancyMapDataValue.FREESPACE.value):
                output[row, col] = True
                return


class OccupancyMap:
    ROS_IMAGE_FILENAME = "map.png"
    ROS_YAML_FILENAME = "map.yaml"
    ROS_YAML_TEMPLATE = """
image: {image_filename}
resolution: {resolution}
origin: {origin}
negate: {negate}
occupied_thresh: {occupied_thresh}
free_thresh: {free_thresh}
"""

    def __init__(self, data: np.ndarray, resolution: int, origin: tuple[int, int, int]) -> None:
        self.data = data
        self.resolution = resolution  # meters per pixel
        self.origin = origin  # x, y, yaw.  where (x, y) is the bottom-left of image
        self._width_pixels = data.shape[1]
        self._height_pixels = data.shape[0]

    def freespace_mask(self) -> np.ndarray:
        """Get a binary mask representing the freespace of the occupancy map.

        Returns:
            np.ndarray: The binary mask representing freespace of the occupancy map.
        """
        return self.data == OccupancyMapDataValue.FREESPACE

    def unknown_mask(self) -> np.ndarray:
        """Get a binary mask representing the unknown area of the occupancy map.

        Returns:
            np.ndarray: The binary mask representing unknown area of the occupancy map.
        """
        return self.data == OccupancyMapDataValue.UNKNOWN

    def occupied_mask(self) -> np.ndarray:
        """Get a binary mask representing the occupied area of the occupancy map.

        Returns:
            np.ndarray: The binary mask representing occupied area of the occupancy map.
        """
        return self.data == OccupancyMapDataValue.OCCUPIED

    def ros_image(self, negate: bool = False) -> PIL.Image.Image:
        """Get the ROS image for the occupancy map.

        Args:
            negate (bool, optional): See "negate" in ROS occupancy map documentation. Defaults to False.

        Returns:
            PIL.Image.Image: The ROS image for the occupancy map as a PIL image.
        """
        occupied_mask = self.occupied_mask()
        ros_image = np.zeros(self.occupied_mask().shape, dtype=np.uint8)
        ros_image[occupied_mask] = OccupancyMapDataValue.OCCUPIED.ros_image_value(negate)
        ros_image[self.unknown_mask()] = OccupancyMapDataValue.UNKNOWN.ros_image_value(negate)
        ros_image[self.freespace_mask()] = OccupancyMapDataValue.FREESPACE.ros_image_value(negate)
        ros_image = PIL.Image.fromarray(ros_image)
        return ros_image

    def ros_yaml(self, negate: bool = False) -> str:
        """Get the ROS occupancy map YAML file content.

        Args:
            negate (bool, optional): See "negate" in ROS occupancy map documentation. Defaults to False.

        Returns:
            str: The ROS occupancy map YAML file contents.
        """
        return self.ROS_YAML_TEMPLATE.format(
            image_filename=self.ROS_IMAGE_FILENAME,
            resolution=self.resolution,
            origin=list(self.origin),
            negate=1 if negate else 0,
            occupied_thresh=ROS_OCCUPIED_THRESH_DEFAULT,
            free_thresh=ROS_FREESPACE_THRESH_DEFAULT,
        )

    def save_ros(self, path: str):
        """Save the occupancy map to a folder in ROS format.

        This method saves both the ROS formatted PNG image, as well
        as the corresponding YAML file.

        Args:
            path (str): The output path to save the occupancy map.
        """
        if not os.path.exists(path):
            os.makedirs(path)
        assert os.path.isdir(path)  # safety check
        self.ros_image().save(os.path.join(path, self.ROS_IMAGE_FILENAME))
        with open(os.path.join(path, self.ROS_YAML_FILENAME), "w", encoding="utf-8") as f:
            f.write(self.ros_yaml())

    @staticmethod
    def from_ros_yaml(ros_yaml_path: str) -> "OccupancyMap":
        """Load an occupancy map from a ROS YAML file.

        This method loads an occupancy map from a ROS yaml file.
        This method looks up the occupancy map image from the
        value specified in the YAML file, and requires that
        the image exists at the specified path.

        Args:
            ros_yaml_path (str): The path to the ROS yaml file.

        Returns:
            _type_: OccupancyMap
        """
        with open(ros_yaml_path, encoding="utf-8") as f:
            yaml_data = yaml.safe_load(f)
        yaml_dir = os.path.dirname(ros_yaml_path)
        image_path = os.path.join(yaml_dir, yaml_data["image"])
        image = PIL.Image.open(image_path).convert("L")
        occupancy_map = OccupancyMap.from_ros_image(
            ros_image=image,
            resolution=yaml_data["resolution"],
            origin=yaml_data["origin"],
            negate=yaml_data["negate"],
            occupied_thresh=yaml_data["occupied_thresh"],
            free_thresh=yaml_data["free_thresh"],
        )
        return occupancy_map

    @staticmethod
    def from_ros_image(
        ros_image: PIL.Image.Image,
        resolution: float,
        origin: tuple[float, float, float],
        negate: bool = False,
        occupied_thresh: float = ROS_OCCUPIED_THRESH_DEFAULT,
        free_thresh: float = ROS_FREESPACE_THRESH_DEFAULT,
    ) -> "OccupancyMap":
        """Create an occupancy map from a ROS formatted image, and other data.

        This method is intended to be used as a utility by other methods,
        but not necessarily useful for end use cases.

        Args:
            ros_image (PIL.Image.Image): The ROS formatted PIL image.
            resolution (float): The resolution (meter/px) of the occupancy map.
            origin (tp.Tuple[float, float, float]): The origin of the occupancy map in world coordinates.
            negate (bool, optional): See "negate" in ROS occupancy map documentation. Defaults to False.
            occupied_thresh (float, optional): Unused; every pixel that is not free (including unknown)
                is treated as occupied. Defaults to ROS_OCCUPIED_THRESH_DEFAULT.
            free_thresh (float, optional): The threshold to consider a value free. Defaults to
                ROS_FREESPACE_THRESH_DEFAULT.

        Returns:
            OccupancyMap: The occupancy map.
        """
        ros_image = ros_image.convert("L")

        free_thresh = free_thresh * 255
        occupied_thresh = occupied_thresh * 255

        data = np.asarray(ros_image)

        if not negate:
            data = 255 - data

        freespace_mask = data < free_thresh

        # To handle unknown areas as occupied
        occupied_mask = ~freespace_mask

        return OccupancyMap.from_masks(
            freespace_mask=freespace_mask, occupied_mask=occupied_mask, resolution=resolution, origin=origin
        )

    @staticmethod
    def from_masks(
        freespace_mask: np.ndarray, occupied_mask: np.ndarray, resolution: float, origin: tuple[float, float, float]
    ) -> "OccupancyMap":
        """Creates an occupancy map from binary masks and other data

        This method is intended as a utility by other methods, but not necessarily
        useful for end use cases.

        Args:
            freespace_mask (np.ndarray): Binary mask for the freespace region.
            occupied_mask (np.ndarray): Binary mask for the occupied region.
            resolution (float): The resolution of the map (meters/px).
            origin (tp.Tuple[float, float, float]): The origin of the map in world coordinates.

        Returns:
            OccupancyMap: The occupancy map.
        """

        data = np.zeros(freespace_mask.shape, dtype=np.uint8)
        data[...] = OccupancyMapDataValue.UNKNOWN
        data[freespace_mask] = OccupancyMapDataValue.FREESPACE
        data[occupied_mask] = OccupancyMapDataValue.OCCUPIED

        occupancy_map = OccupancyMap(data=data, resolution=resolution, origin=origin)

        return occupancy_map

    @staticmethod
    def from_occupancy_boundary(boundary: np.ndarray, resolution: float) -> "OccupancyMap":
        omap = OccupancyMap.make_empty(boundary.min(axis=0), boundary.max(axis=0), resolution)
        image = PIL.Image.fromarray(np.zeros_like(omap.data))
        ImageDraw.Draw(image).polygon(omap.world_to_pixel_numpy(boundary).flatten().tolist(), fill=255)
        omap.data[np.asarray(image) > 0] = OccupancyMapDataValue.OCCUPIED
        return omap

    @staticmethod
    def make_empty(
        start: tuple[float, float] | np.ndarray, end: tuple[float, float] | np.ndarray, resolution: float
    ) -> "OccupancyMap":
        """Create a free grid covering the world bounds at the given resolution."""
        # Cover the bounds in whole cells, absorbing only arithmetic round-off at cell boundaries.
        cells = (np.asarray(end, dtype=float) - start) / resolution
        round_off = _GRID_ROUND_OFF * (np.abs(start) + np.abs(end)) / resolution
        width, height = np.ceil(cells - round_off).astype(int)
        data = np.full((height, width), OccupancyMapDataValue.FREESPACE, dtype=np.uint8)
        return OccupancyMap(data, resolution, (float(start[0]), float(start[1]), 0.0))

    def width_pixels(self) -> int:
        """Get the width of the occupancy map in pixels.

        Returns:
            int: The width in pixels.
        """
        return self._width_pixels

    def height_pixels(self) -> int:
        """Get the height of the occupancy map in pixels.

        Returns:
            int: The height in pixels.
        """
        return self._height_pixels

    def width_meters(self) -> float:
        """Get the width of the occupancy map in meters.

        Returns:
            float: The width in meters.
        """
        return self.resolution * self.width_pixels()

    def height_meters(self) -> float:
        """Get the height of the occupancy map in meters.

        Returns:
            float: The height in meters.
        """
        return self.resolution * self.height_pixels()

    def bottom_left_pixel_world_coords(self) -> tuple[float, float]:
        """Get the world coordinates of the bottom left pixel.

        Returns:
            tp.Tuple[float, float]: The (x, y) world coordinates of the
                bottom left pixel in the occupancy map.
        """
        return (self.origin[0], self.origin[1])

    def top_left_pixel_world_coords(self) -> tuple[float, float]:
        """Get the world coordinates of the top left pixel.

        Returns:
            tp.Tuple[float, float]: The (x, y) world coordinates of the
                top left pixel in the occupancy map.
        """
        return (self.origin[0], self.origin[1] + self.height_meters())

    def bottom_right_pixel_world_coords(self) -> tuple[float, float]:
        """Get the world coordinates of the bottom right pixel.

        Returns:
            tp.Tuple[float, float]: The (x, y) world coordinates of the
                bottom right pixel in the occupancy map.
        """
        return (self.origin[0] + self.width_meters(), self.origin[1])

    def top_right_pixel_world_coords(self) -> tuple[float, float]:
        """Get the world coordinates of the top right pixel.

        Returns:
            tp.Tuple[float, float]: The (x, y) world coordinates of the
                top right pixel in the occupancy map.
        """
        return (self.origin[0] + self.width_meters(), self.origin[1] + self.height_meters())

    def buffered(self, buffer_distance_pixels: int) -> "OccupancyMap":
        """Get a buffered occupancy map by dilating the occupied regions.

        This method buffers (aka: pads / dilates) an occupancy map by dilating
        the occupied regions using a circular mask with the a radius
        specified by "buffer_distance_pixels".

        This is useful for modifying an occupancy map for path planning,
        collision checking, or robot spawning with the simple assumption
        that the robot has a circular collision profile.

        Args:
            buffer_distance_pixels (int): The buffer radius / distance in pixels.

        Returns:
            OccupancyMap: The buffered (aka: dilated / padded) occupancy map.
        """

        radius = int(buffer_distance_pixels)
        # Use an odd kernel size so the disk is centered on the kernel anchor and grows every side equally.
        # A radius of zero gives a 1x1 kernel (no growth) rather than an empty kernel, which cv2 replaces with 3x3.
        diameter = 2 * radius + 1
        kernel = np.zeros((diameter, diameter), np.uint8)
        cv2.circle(kernel, (radius, radius), radius, 255, -1)
        occupied = self.occupied_mask().astype(np.uint8) * 255
        occupied_dilated = cv2.dilate(occupied, kernel, iterations=1)
        occupied_mask = occupied_dilated == 255
        free_mask = self.freespace_mask() & ~occupied_mask

        return OccupancyMap.from_masks(
            freespace_mask=free_mask, occupied_mask=occupied_mask, resolution=self.resolution, origin=self.origin
        )

    def buffered_meters(self, buffer_distance_meters: float) -> "OccupancyMap":
        """Get a buffered occupancy map by dilating the occupied regions.

        See :meth:`buffered` for more details.

        Args:
            buffer_distance_meters (float): Buffer radius [m], converted to an integer pixel radius
                using the map resolution.

        Returns:
            OccupancyMap: The buffered (aka: dilated / padded) occupancy map.
        """
        return self.buffered(to_discrete_units(buffer_distance_meters, self.resolution))

    def pixel_to_world(self, point: Point2d) -> Point2d:
        """Convert a pixel coordinate to world coordinates.

        Args:
            point (Point2d): The pixel coordinate.

        Returns:
            Point2d: The world coordinate.
        """
        return Point2d(
            x=self.origin[0] + point.x * self.resolution,
            y=self.origin[1] + (self.height_pixels() - point.y) * self.resolution,
        )

    def pixel_to_world_numpy(self, points: np.ndarray) -> np.ndarray:
        """Convert an array of pixel coordinates to world coordinates.

        Args:
            points (np.ndarray): The Nx2 numpy array of pixel coordinates.

        Returns:
            np.ndarray: The Nx2 numpy array of world coordinates.
        """
        return points * (self.resolution, -self.resolution) + self.top_left_pixel_world_coords()

    def world_to_pixel_numpy(self, points: np.ndarray) -> np.ndarray:
        """Convert world coordinates to continuous pixel-edge coordinates.

        Integer coordinates denote cell edges; cell centers are offset by 0.5.

        Args:
            points (np.ndarray): The Nx2 numpy array of world coordinates.

        Returns:
            np.ndarray: The Nx2 numpy array of pixel coordinates.
        """
        return (points - self.top_left_pixel_world_coords()) / (self.resolution, -self.resolution)

    def world_to_pixel_indices(self, points: np.ndarray) -> np.ndarray:
        """Return integer (x, y) cells for Nx2 world points, flooring toward the containing cell.

        Indices are not clipped: points outside the map remain outside its bounds.
        """
        return np.floor(self.world_to_pixel_numpy(points)).astype(np.intp)

    def check_world_point_in_bounds(self, point: Point2d) -> bool:
        """Check if a world coordinate is inside the bounds of the occupancy map.

        Args:
            point (Point2d): The world coordinate.

        Returns:
            bool: True if the coordinate is inside the bounds of
                the occupancy map.  False otherwise.
        """

        return self.check_pixel_in_bounds(*self.world_to_pixel_indices(np.array([[point.x, point.y]]))[0])

    def check_world_point_in_freespace(self, point: Point2d) -> bool:
        """Check if a world coordinate is inside the freespace region of the occupancy map

        Args:
            point (Point2d): The world coordinate.

        Returns:
            bool: True if the world coordinate is inside the freespace region of the occupancy map.
                False otherwise.
        """
        x_px, y_px = self.world_to_pixel_indices(np.array([[point.x, point.y]]))[0]
        if not self.check_pixel_in_bounds(x_px, y_px):
            return False
        return bool(self.data[y_px, x_px] == OccupancyMapDataValue.FREESPACE)

    def check_pixel_in_bounds(self, x_px: int, y_px: int) -> bool:
        """Check if a pixel coordinate is inside the bounds of the occupancy map.

        Args:
            x_px (int): The x coordinate.
            y_px (int): The y coordinate.

        Returns:
            bool: True if the coordinate is inside the bounds of the occupancy map.
        """
        if (x_px < 0) or (x_px >= self.width_pixels()) or (y_px < 0) or (y_px >= self.height_pixels()):
            return False

        return True

    def transformed(self, transform: np.ndarray) -> "OccupancyMap":
        return transform_occupancy_map(self, transform)

    def merged(self, other: "OccupancyMap") -> "OccupancyMap":
        return merge_occupancy_maps([self, other])


def _occupied_cell_areas(src: OccupancyMap, dst: OccupancyMap, transform: np.ndarray) -> np.ndarray:
    """Query source occupancy over inverse-transformed destination cell bounds on the CPU."""
    inverse = np.linalg.inv(transform)
    source_origin = transform_points(np.array([dst.top_left_pixel_world_coords()]), inverse)
    inverse[:2, :2] *= dst.resolution / src.resolution * np.array([[1, -1], [-1, 1]])
    inverse[:2, 2] = src.world_to_pixel_numpy(source_origin)[0]
    world_scale = np.abs(src.top_left_pixel_world_coords()) + np.abs(source_origin[0])
    round_off = _GRID_ROUND_OFF * world_scale / src.resolution
    occupied = np.empty_like(dst.data, dtype=bool)
    wp.launch(
        _occupancy_area_kernel,
        dim=occupied.shape,
        inputs=[wp.array(src.data, device="cpu", copy=False), wp.mat33d(inverse), wp.vec2d(round_off)],
        outputs=[wp.array(occupied, dtype=wp.bool, device="cpu", copy=False)],
        device="cpu",
    )
    return occupied


def merge_occupancy_maps(
    src_omaps: list[OccupancyMap], method: OccupancyMapMergeMethod = OccupancyMapMergeMethod.UNION
) -> OccupancyMap:
    """Combine blocked cell areas on a world-aligned grid at the finest input resolution.

    Every destination cell overlapping a non-free source cell is blocked. Intersection combines
    these conservative masks on their shared bounds (empty when disjoint); it can overestimate
    overlap within a cell. At a fixed resolution, the world-aligned grid keeps repeated unions
    from moving or enlarging existing obstacles.
    """
    if method == OccupancyMapMergeMethod.UNION:
        lower_bound, upper_bound, combine = np.min, np.max, np.logical_or
    elif method == OccupancyMapMergeMethod.INTERSECTION:
        lower_bound, upper_bound, combine = np.max, np.min, np.logical_and
    else:
        raise ValueError(f"Unsupported merge method: {method}")
    lower = lower_bound([o.bottom_left_pixel_world_coords() for o in src_omaps], axis=0)
    upper = upper_bound([o.top_right_pixel_world_coords() for o in src_omaps], axis=0)
    resolution = min(o.resolution for o in src_omaps)
    if np.any(upper <= lower):
        return OccupancyMap.make_empty(lower, lower, resolution)
    bounds = np.array([lower, upper]) / resolution
    round_off = _GRID_ROUND_OFF * np.maximum(1, np.abs(bounds).max(axis=0))
    lower = np.floor(bounds[0] + round_off) * resolution
    upper = np.ceil(bounds[1] - round_off) * resolution
    dst = OccupancyMap.make_empty(lower, upper, resolution)
    occupied = np.full_like(dst.data, method == OccupancyMapMergeMethod.INTERSECTION, dtype=bool)

    for src in src_omaps:
        combine(occupied, _occupied_cell_areas(src, dst, np.eye(3)), out=occupied)

    dst.data[occupied] = OccupancyMapDataValue.OCCUPIED
    return dst


def intersect_occupancy_maps(src_omaps: list[OccupancyMap]) -> OccupancyMap:
    """Compute a new occupancy map by intersecting the occupied regions of a list of occupancy maps."""
    return merge_occupancy_maps(src_omaps=src_omaps, method=OccupancyMapMergeMethod.INTERSECTION)


def transform_points(points: np.ndarray, transform: np.ndarray) -> np.ndarray:
    """Transform a set of points by a 2D transform."""
    points = np.concatenate([points, np.ones_like(points[:, 0:1])], axis=-1).T
    points = transform @ points
    points = points.T
    points = points[:, :2]
    return points


def make_rotate_transform(angle: float) -> np.ndarray:
    """Create a 2D rotation transform."""
    return np.array([[np.cos(angle), -np.sin(angle), 0.0], [np.sin(angle), np.cos(angle), 0.0], [0.0, 0.0, 1.0]])


def make_translate_transform(dx: float, dy: float) -> np.ndarray:
    """Create a 2D translation transform."""
    return np.array([[1.0, 0.0, dx], [0.0, 1.0, dy], [0.0, 0.0, 1.0]])


def transform_occupancy_map(omap: OccupancyMap, transform: np.ndarray) -> OccupancyMap:
    """Cover non-free cells by querying inverse-transformed destination cell bounds.

    Quarter turns preserve cell geometry exactly. Other angles conservatively query each
    cell's bounding box, so a rotated obstacle cannot disappear between image samples.
    """

    src_box_world_coords = np.array(
        [
            omap.bottom_left_pixel_world_coords(),
            omap.bottom_right_pixel_world_coords(),
            omap.top_right_pixel_world_coords(),
            omap.top_left_pixel_world_coords(),
        ]
    )

    dst_box_world_coords = transform_points(src_box_world_coords, transform)

    dst_min_xy = np.min(dst_box_world_coords, axis=0)
    dst_max_xy = np.max(dst_box_world_coords, axis=0)

    dst = OccupancyMap.make_empty(dst_min_xy, dst_max_xy, omap.resolution)
    dst.data[_occupied_cell_areas(omap, dst, transform)] = OccupancyMapDataValue.OCCUPIED
    return dst


def occupancy_map_add_to_stage(
    occupancy_map: OccupancyMap,
    stage: Usd.Stage,
    path: str,
    z_offset: float = 0.0,
    draw_path: np.ndarray | torch.Tensor | None = None,
    draw_path_line_width_meter: float = 0.25,
) -> Usd.Prim:
    image_path = os.path.join(tempfile.mkdtemp(), "texture.png")
    image = occupancy_map.ros_image()

    if draw_path is not None:
        if isinstance(draw_path, torch.Tensor):
            draw_path = draw_path.detach().cpu().numpy()
        image = image.copy().convert("RGBA")
        draw = ImageDraw.Draw(image)
        line_coordinates = []
        path_pixels = occupancy_map.world_to_pixel_numpy(draw_path)
        width_pixels = draw_path_line_width_meter / occupancy_map.resolution
        circle_radius = int(width_pixels / 2)
        for i in range(len(path_pixels)):
            x, y = int(path_pixels[i, 0]), int(path_pixels[i, 1])
            line_coordinates.append(x)
            line_coordinates.append(y)
            draw.ellipse([x - circle_radius, y - circle_radius, x + circle_radius, y + circle_radius], fill="red")
        draw.line(line_coordinates, fill="green", width=int(width_pixels / 2), joint="curve")

    # need to flip, ros uses inverted coordinates on y axis
    image = image.transpose(PIL.Image.FLIP_TOP_BOTTOM)
    image.save(image_path)

    x0, y0 = occupancy_map.top_left_pixel_world_coords()
    x1, y1 = occupancy_map.bottom_right_pixel_world_coords()

    # Add model
    modelRoot = UsdGeom.Xform.Define(stage, path)
    Usd.ModelAPI(modelRoot).SetKind(Kind.Tokens.component)
    UsdGeom.Imageable(modelRoot).MakeInvisible()

    # Add mesh
    mesh = UsdGeom.Mesh.Define(stage, os.path.join(path, "mesh"))
    mesh.CreatePointsAttr([(x0, y0, z_offset), (x1, y0, z_offset), (x1, y1, z_offset), (x0, y1, z_offset)])
    mesh.CreateFaceVertexCountsAttr([4])
    mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    mesh.CreateExtentAttr([(x0, y0, z_offset), (x1, y1, z_offset)])

    texCoords = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(
        "st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.varying
    )

    texCoords.Set([(0, 0), (1, 0), (1, 1), (0, 1)])

    # Add material
    material_path = os.path.join(path, "material")
    material = UsdShade.Material.Define(stage, material_path)
    pbrShader = UsdShade.Shader.Define(stage, os.path.join(material_path, "shader"))
    pbrShader.CreateIdAttr("UsdPreviewSurface")
    pbrShader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(1.0)
    pbrShader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
    material.CreateSurfaceOutput().ConnectToSource(pbrShader.ConnectableAPI(), "surface")

    # Add texture to material
    stReader = UsdShade.Shader.Define(stage, os.path.join(material_path, "st_reader"))
    stReader.CreateIdAttr("UsdPrimvarReader_float2")
    diffuseTextureSampler = UsdShade.Shader.Define(stage, os.path.join(material_path, "diffuse_texture"))
    diffuseTextureSampler.CreateIdAttr("UsdUVTexture")
    diffuseTextureSampler.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(image_path)
    diffuseTextureSampler.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(
        stReader.ConnectableAPI(), "result"
    )
    diffuseTextureSampler.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
    pbrShader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(
        diffuseTextureSampler.ConnectableAPI(), "rgb"
    )

    stInput = material.CreateInput("frame:stPrimvarName", Sdf.ValueTypeNames.Token)
    stInput.Set("st")
    stReader.CreateInput("varname", Sdf.ValueTypeNames.Token).ConnectToSource(stInput)
    mesh.GetPrim().ApplyAPI(UsdShade.MaterialBindingAPI)
    UsdShade.MaterialBindingAPI(mesh).Bind(material)

    return modelRoot
