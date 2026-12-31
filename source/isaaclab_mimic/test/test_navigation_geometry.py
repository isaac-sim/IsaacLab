# Copyright (c) 2024-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Cell geometry and distance-consistent navigation paths."""

import numpy as np
import pytest
import torch

from isaaclab_mimic.locomanipulation_sdg.occupancy_map_utils import (
    OccupancyMap,
    OccupancyMapDataValue,
    OccupancyMapMergeMethod,
    Point2d,
    make_rotate_transform,
    make_translate_transform,
    merge_occupancy_maps,
)
from isaaclab_mimic.locomanipulation_sdg.path_utils import ParameterizedPath, plan_path
from isaaclab_mimic.locomanipulation_sdg.scene_utils import HasPose, HasPose2d


def test_navigation_map_geometry():
    occupied = np.zeros((11, 11), dtype=bool)
    occupied[5, 5] = True
    omap = OccupancyMap.from_masks(~occupied, occupied, 0.1, (0.0, 0.0, 0.0))
    for xy in [(-0.05, 0.5), (1.15, 0.5), (0.5, -0.05), (0.5, 1.15)]:
        assert not omap.check_world_point_in_bounds(Point2d(*xy))
        assert not omap.check_world_point_in_freespace(Point2d(*xy))
    assert omap.check_world_point_in_freespace(Point2d(0.05, 0.05))
    assert not omap.check_world_point_in_freespace(Point2d(0.55, 0.55))
    omap.data[0, 0] = OccupancyMapDataValue.UNKNOWN
    assert not omap.check_world_point_in_freespace(Point2d(0.05, 1.05))
    for meters, radius in [(0.02, 0), (0.1, 1), (0.3, 3), (0.31, 3)]:
        buffered = omap.buffered_meters(meters).occupied_mask()
        rows, cols = np.nonzero(buffered)
        assert (rows.min(), rows.max(), cols.min(), cols.max()) == (5 - radius, 5 + radius) * 2
        np.testing.assert_array_equal(buffered, buffered[::-1, :])
        np.testing.assert_array_equal(buffered, buffered[:, ::-1])
    np.testing.assert_array_equal(omap.occupied_mask(), occupied)


def test_occupancy_map_transform_keeps_cells() -> None:
    occupied = np.array([[True, False, False], [False, True, True]])
    omap = OccupancyMap.from_masks(~occupied, occupied, 0.05, (0.2, -0.1, 0.0))
    for quarter_turns in range(4):
        transform = make_translate_transform(0.35, -1.2) @ make_rotate_transform(quarter_turns * np.pi / 2)
        np.testing.assert_array_equal(omap.transformed(transform).occupied_mask(), np.rot90(occupied, quarter_turns))
    # Unknown cells remain blocked, including the thin sliver in the upper-right destination cell.
    omap = OccupancyMap(np.full((1, 1), OccupancyMapDataValue.UNKNOWN), 1.0, (0.0, 0.0, 0.0))
    np.testing.assert_array_equal(omap.transformed(make_rotate_transform(np.pi / 6)).occupied_mask(), np.ones((2, 2)))


def test_occupancy_map_merge_keeps_cells() -> None:
    occupied = np.array([[True, False, False], [False, True, False]])
    first = OccupancyMap.from_masks(~occupied, occupied, 0.1, (-0.2, 0.0, 0.0))
    # This coarser, offset cell covers the left four cells, including areas missed by center sampling.
    second = OccupancyMap(np.full((1, 1), OccupancyMapDataValue.UNKNOWN), 0.12, (-0.14, 0.0, 0.0))
    for method, expected in (
        (OccupancyMapMergeMethod.UNION, [[True, True, False], [True, True, False]]),
        (OccupancyMapMergeMethod.INTERSECTION, [[True, False], [False, True]]),
    ):
        merged = merge_occupancy_maps([first, second], method)
        assert merged.origin == (-0.2, 0.0, 0.0)
        np.testing.assert_array_equal(merged.occupied_mask(), expected)
    # Extending the bounds must not shift existing obstacles when unions are grouped.
    empty = OccupancyMap.make_empty((-0.23, 0.0), (-0.13, 0.1), 0.1)
    for maps in ([first, second, empty], [merge_occupancy_maps([first, second]), empty]):
        merged = merge_occupancy_maps(maps)
        np.testing.assert_allclose(merged.origin, (-0.3, 0.0, 0.0))
        np.testing.assert_array_equal(merged.occupied_mask(), [[False, True, True, False], [False, True, True, False]])
    # Touching and disjoint bounds have no shared area, even within the same grid cell.
    for x in (-0.13, -0.12):
        second.origin = (x, 0.0, 0.0)
        assert merge_occupancy_maps([empty, second], OccupancyMapMergeMethod.INTERSECTION).data.size == 0


def test_map_bounds_cover_fractional_cells() -> None:
    for extent, resolution, size in [(0.3 * 3, 0.1, 9), (2.0 + 1e-15, 1.0, 2), (2.0 + 1e-12, 1.0, 3)]:
        boundary = np.array([[0.0, 0.0], [extent, 0.0], [extent, extent], [0.0, extent]])
        assert OccupancyMap.from_occupancy_boundary(boundary, resolution).data.shape == (size, size)
    # A distant grid edge must not introduce another column through round-off.
    wide = OccupancyMap(np.ones((1, 41), dtype=np.uint8), 0.05, (-2.0, 0.0, 0.0))
    np.testing.assert_array_equal(merge_occupancy_maps([wide]).data, wide.data)


@pytest.mark.parametrize(
    ("length", "query", "expected_point", "expected_distance"),
    [
        (1.0, [1.5, -0.1], [1.0, 0.0], 1.0),
        (1.0, [-0.5, 0.0], [0.0, 0.0], 0.0),
        (1.0, [0.5, 0.2], [0.5, 0.0], 0.5),
        (1e-8, [2e-8, -1e-8], [1e-8, 0.0], 1e-8),
        (1e-8, [5e-9, -1e-9], [5e-9, 0.0], 5e-9),
        (0.0, [1.0, 1.0], [0.0, 0.0], 0.0),
    ],
)
def test_path_distance_matches_point(length, query, expected_point, expected_distance):
    path = ParameterizedPath(torch.tensor([[0.0, 0.0], [length, 0.0], [length, length]]))
    point = path.lookahead_point(torch.tensor(query), 0.0)
    torch.testing.assert_close(point, torch.tensor(expected_point), atol=1e-12, rtol=1e-6)
    torch.testing.assert_close(path.get_point_by_distance(expected_distance), point, atol=1e-12, rtol=1e-6)
    assert float(path.get_path_length()) == pytest.approx(2 * length, abs=1e-12)


@pytest.mark.parametrize("shape", [(7,), (2, 7), (2, 1, 7)])
def test_navigation_heading(shape: tuple[int, ...], monkeypatch: pytest.MonkeyPatch) -> None:
    # Exact quaternion for roll pi/2, pitch 0, yaw -pi/2 (XYZW).
    pose = torch.tensor([0.7, -0.2, 0.9, 0.5, -0.5, -0.5, 0.5]).expand(shape)
    monkeypatch.setattr(HasPose, "get_pose", lambda self: pose)
    entity = HasPose()
    expected = torch.tensor([0.7, -0.2, -torch.pi / 2]).expand(shape[:-1] + (3,))
    torch.testing.assert_close(entity.get_pose_2d(), expected)
    heading = entity.get_transform_2d()[..., :2, 0]
    torch.testing.assert_close(heading, torch.tensor([0.0, -1.0]).expand_as(heading))


class _NavigationPose(HasPose2d):
    def __init__(self, x: float, y: float) -> None:
        self.pose = torch.tensor([[x, y, 0.0]])

    def get_pose_2d(self) -> torch.Tensor:
        return self.pose


def test_path_uses_gap_and_avoids_blocked_corners() -> None:
    """A wall forces a detour, and closing its gap disconnects the endpoints."""
    free = np.ones((4, 7), dtype=bool)
    free[1:, 3] = False
    grid = OccupancyMap.from_masks(free, ~free, resolution=0.5, origin=(-1.0, -1.0, 0))
    start, end = _NavigationPose(-0.75, -0.75), _NavigationPose(2.25, -0.75)
    path = plan_path(start, end, grid)
    torch.testing.assert_close(path[[0, -1]], torch.tensor([[-0.75, -0.75], [2.25, -0.75]]))
    # Crossing at the top requires a horizontal segment across both edges of the gap.
    assert any(a[0] <= 0.25 and b[0] >= 1.25 and a[1] == b[1] == 0.75 for a, b in zip(path, path[1:]))
    assert plan_path(start, end, grid, clearance=0.5) is None
    free[0, 3] = False
    blocked = OccupancyMap.from_masks(free, ~free, resolution=0.5, origin=(-1.0, -1.0, 0))
    assert plan_path(start, end, blocked) is None
    assert plan_path(start, _NavigationPose(0.75, -0.75), blocked) is None


def test_path_leaves_clearance_buffer_around_start() -> None:
    """A route can leave a passage whose walls put the start and the cells ahead inside the clearance buffer."""
    free = np.ones((11, 16), dtype=bool)
    free[[4, 6], :4] = False
    grid = OccupancyMap.from_masks(free, ~free, resolution=0.05, origin=(0.0, 0.0, 0.0))
    start, end = _NavigationPose(0.125, 0.275), _NavigationPose(0.625, 0.275)
    assert plan_path(start, end, grid, clearance=0.15) is not None


def test_straight_route_supports_pure_pursuit() -> None:
    grid = OccupancyMap.make_empty((-1.0, -1.0), (3.0, 1.0), 0.5)
    start, end = _NavigationPose(-0.75, 0.25), _NavigationPose(2.25, 0.25)
    path = ParameterizedPath(plan_path(start, end, grid))
    torch.testing.assert_close(path.lookahead_point(torch.tensor([0.0, 0.5]), 0.6), torch.tensor([0.6, 0.25]))
    assert plan_path(start, start, grid) is None
    assert plan_path(start, _NavigationPose(3.0, 0.25), grid) is None
