# Copyright (c) 2024-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0


import heapq
import logging
import math

import numpy as np
import torch

from .occupancy_map_utils import OccupancyMap
from .scene_utils import HasPose2d

logger = logging.getLogger(__name__)


def nearest_point_on_segment(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Find the nearest point on line segment AB to point C.

    This function computes the closest point on the line segment from A to B
    to a given point C, along with the distance from A to that point along the segment.

    Args:
        a (torch.Tensor): Start points of shape (..., 2).
        b (torch.Tensor): End points of shape (..., 2).
        c (torch.Tensor): Query points broadcastable to the segment endpoints.

    Returns:
        Tuple[torch.Tensor, torch.Tensor]: A tuple containing:
            - The nearest point on the segment AB to point C
            - The distance along the segment from A to the nearest point
    """
    a2b = b - a
    length_squared = a2b.square().sum(dim=-1)
    # A zero-length segment has fraction zero and returns its only point.
    fraction = (((c - a) * a2b).sum(dim=-1) / torch.where(length_squared > 0, length_squared, 1)).clamp(0, 1)
    return a + fraction[..., None] * a2b, fraction * length_squared.sqrt()


class ParameterizedPath:
    """Path parameterized by arc length for distance-based queries and interpolation."""

    def __init__(self, points: torch.Tensor) -> None:
        """Initialize parameterized path with waypoints.

        Args:
            points (torch.Tensor): Sequential waypoints of shape (N, 2).
        """
        self.points = points
        lengths = (points[1:] - points[:-1]).square().sum(dim=-1).sqrt()
        self._point_distances = torch.cat((lengths.new_zeros(1), lengths.cumsum(dim=0)))

    def point_distances(self) -> torch.Tensor:
        """Get arc length parameters for each waypoint.

        Returns:
            torch.Tensor: Arc length parameter values.
        """
        return self._point_distances

    def get_path_length(self) -> float:
        """Calculate total path length.

        Returns:
            float: Total euclidean distance from start to end.
        """
        return self._point_distances[-1]

    def points_x(self) -> torch.Tensor:
        """Get x-coordinates of all path points.

        Returns:
            torch.Tensor: X-coordinates of all points.
        """
        return self.points[:, 0]

    def points_y(self) -> torch.Tensor:
        """Get y-coordinates of all path points.

        Returns:
            torch.Tensor: Y-coordinates of all points.
        """
        return self.points[:, 1]

    def _segment_start(self, distance: float | torch.Tensor) -> torch.Tensor:
        return torch.searchsorted(self._point_distances[1:], distance, right=True).clamp(max=len(self.points) - 2)

    def get_segment_by_distance(self, distance: float) -> tuple[int, int]:
        """Find path segment containing given distance.

        Args:
            distance (float): Distance along path from start.

        Returns:
            Tuple[int, int]: Indices of segment endpoints.
        """
        i = int(self._segment_start(distance))
        return (i, i + 1)

    def get_point_by_distance(self, distance: float | torch.Tensor) -> torch.Tensor:
        """Sample point at specified arc length parameter.

        Args:
            distance: Arc length parameter from start.

        Returns:
            torch.Tensor: Interpolated 2D coordinates.
        """
        start = self._segment_start(distance)
        indices = torch.stack((start, start + 1))
        a, b = self.points.index_select(0, indices)
        a_dist, b_dist = self._point_distances.index_select(0, indices)
        segment_length = b_dist - a_dist
        u = (distance - a_dist) / torch.where(segment_length > 0, segment_length, 1)
        u = torch.clip(u, 0.0, 1.0)
        return a + u * (b - a)

    def _project(self, point: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        nearest, distances = nearest_point_on_segment(self.points[:-1], self.points[1:], point)
        squared_distances = (point - nearest).square().sum(dim=-1)
        i = squared_distances.argmin()
        along = (self._point_distances[:-1] + distances).gather(0, i)
        return nearest, along, i, squared_distances

    def lookahead_point(self, point: torch.Tensor, offset: float) -> torch.Tensor:
        """Sample ahead of the nearest projection without reading a CUDA segment index on the host."""
        _, distance, _, _ = self._project(point)
        return self.get_point_by_distance(distance + offset)

    def find_nearest(self, point: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, tuple[int, int], torch.Tensor]:
        """Find nearest point on path to query point.

        Args:
            point (torch.Tensor): The query point as a 2D tensor.

        Returns:
            Tuple containing:
            - torch.Tensor: The nearest point on the path to the query point
            - torch.Tensor: Distance along the path from the start to the nearest point
            - Tuple[int, int]: Indices of the segment containing the nearest point
            - torch.Tensor: Euclidean distance from the query point to the nearest point on path
        """
        nearest, distance, index, squared_distances = self._project(point)
        i = int(index)
        return nearest[i], distance, (i, i + 1), squared_distances[i].sqrt()


def plan_path(
    start: HasPose2d, end: HasPose2d, occupancy_map: OccupancyMap, *, clearance: float = 0.0
) -> torch.Tensor | None:
    """Plan collision-free path between start and end positions.

    Args:
        start (HasPose2d): Start entity with 2D pose.
        end (HasPose2d): Target entity with 2D pose.
        occupancy_map (OccupancyMap): Occupancy map defining obstacles.
        clearance: Extra obstacle clearance in meters, except at the start and goal.

    Returns:
        torch.Tensor: A tensor of shape (N, 2) representing the planned path as a
                     sequence of 2D waypoints, or None if no free path exists.
    """

    # The NumPy occupancy grid is planned once per episode. Copy both endpoints
    # together and keep the subsequent path-following calculations on the robot device.
    poses = torch.cat((start.get_pose_2d()[:1, :2], end.get_pose_2d()[:1, :2]))
    start_yx_pixels, end_yx_pixels = occupancy_map.world_to_pixel_indices(poses.detach().cpu().numpy())[:, ::-1]

    # Reject invalid endpoints before initializing the planner.
    map_height, map_width = occupancy_map.height_pixels(), occupancy_map.width_pixels()
    start_y, start_x = start_yx_pixels
    end_y, end_x = end_yx_pixels

    if not occupancy_map.check_pixel_in_bounds(start_x, start_y):
        logger.warning(
            f"start_yx_pixels ({start_y}, {start_x}) is outside occupancy map bounds "
            f"(height={map_height}, width={map_width})"
        )
        return None

    if not occupancy_map.check_pixel_in_bounds(end_x, end_y):
        logger.warning(
            f"end_yx_pixels ({end_y}, {end_x}) is outside occupancy map bounds (height={map_height}, width={map_width})"
        )
        return None

    free = occupancy_map.freespace_mask()
    source = (int(start_y), int(start_x))
    goal = (int(end_y), int(end_x))
    if not free[source] or not free[goal] or source == goal:
        return None

    if clearance > 0:
        # Endpoints beside a table may be inside its clearance buffer. Relax only the added
        # buffer around them, preserving the original obstacles and the input map.
        buffered = occupancy_map.buffered_meters(clearance).freespace_mask()
        radius = int(clearance / occupancy_map.resolution)
        for y, x in (source, goal):
            if not buffered[y, x]:
                yy, xx = np.ogrid[:map_height, :map_width]
                near = (xx - x) ** 2 + (yy - y) ** 2 <= radius**2
                buffered[near] = free[near]
        free = buffered

    # A* on the buffered grid. An occupied corner blocks a diagonal step even
    # when the two diagonally adjacent cells are themselves traversable.
    frontier = [(math.dist(source, goal), 0.0, source)]
    costs = {source: 0.0}
    parent = {}
    while frontier:
        _, cost, cell = heapq.heappop(frontier)
        if cell == goal:
            break
        if cost > costs[cell]:
            continue
        y, x = cell
        for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0), (1, 1), (1, -1), (-1, 1), (-1, -1)):
            neighbor = (y + dy, x + dx)
            if not occupancy_map.check_pixel_in_bounds(x + dx, y + dy) or not free[neighbor]:
                continue
            if dy and dx and not (free[y + dy, x] and free[y, x + dx]):
                continue
            candidate = cost + math.hypot(dy, dx)
            if candidate < costs.get(neighbor, math.inf):
                costs[neighbor] = candidate
                parent[neighbor] = cell
                heapq.heappush(frontier, (candidate + math.dist(neighbor, goal), candidate, neighbor))
    else:
        return None

    # Keep only turns and endpoints. Travel through cell centers, away from occupied edges.
    path = [goal]
    while path[-1] != source:
        path.append(parent[path[-1]])
    pixels = np.array(path[::-1])[:, ::-1]
    turns = np.any(np.diff(pixels, n=2, axis=0) != 0, axis=1)
    waypoints = pixels[np.r_[True, turns, True]] + 0.5
    return poses.new_tensor(occupancy_map.pixel_to_world_numpy(waypoints))
