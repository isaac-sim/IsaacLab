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
from isaaclab_mimic.locomanipulation_sdg.path_utils import ParameterizedPath

pytestmark = pytest.mark.kitless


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
    for meters, radius in [(0.02, 0), (0.1, 1), (0.31, 3)]:
        buffered = omap.buffered_meters(meters).occupied_mask()
        rows, cols = np.nonzero(buffered)
        assert (rows.min(), rows.max(), cols.min(), cols.max()) == (5 - radius, 5 + radius) * 2
        np.testing.assert_array_equal(buffered, buffered[::-1, :])
        np.testing.assert_array_equal(buffered, buffered[:, ::-1])
    np.testing.assert_array_equal(omap.occupied_mask(), occupied)


def test_occupancy_map_transform_keeps_cells() -> None:
    occupied = np.random.default_rng(0).random((6, 9)) < 0.4
    omap = OccupancyMap.from_masks(~occupied, occupied, 0.05, (0.2, -0.1, 0.0))
    for quarter_turns in range(4):
        transform = make_translate_transform(0.35, -1.2) @ make_rotate_transform(quarter_turns * np.pi / 2)
        np.testing.assert_array_equal(omap.transformed(transform).occupied_mask(), np.rot90(occupied, quarter_turns))
    # A rotated unit square overlaps all four destination cells, including the upper-right sliver.
    for value in (OccupancyMapDataValue.OCCUPIED, OccupancyMapDataValue.UNKNOWN):
        omap = OccupancyMap(np.full((1, 1), value), 1.0, (0.0, 0.0, 0.0))
        rotated = omap.transformed(make_rotate_transform(np.pi / 6))
        np.testing.assert_array_equal(rotated.occupied_mask(), np.ones((2, 2)))


def test_occupancy_map_merge_keeps_cells() -> None:
    occupied = np.random.default_rng(0).random((6, 9)) < 0.4
    first = OccupancyMap.from_masks(~occupied, occupied, 0.05, (0.2, -0.1, 0.0))
    # shifted three cells right and two cells down
    second = OccupancyMap.from_masks(~occupied, occupied, 0.05, (0.35, -0.2, 0.0))
    left, right = np.zeros((2, 8, 12), dtype=bool)
    left[:6, :9] = occupied
    right[2:, 3:] = occupied
    for method, expected in (
        (OccupancyMapMergeMethod.UNION, left | right),
        (OccupancyMapMergeMethod.INTERSECTION, (left & right)[2:6, 3:9]),
    ):
        np.testing.assert_array_equal(merge_occupancy_maps([first, second], method).occupied_mask(), expected)
    # A finer destination repeats coarse occupancy cells without interpolating extra obstacles.
    coarse = OccupancyMap.from_masks(~occupied, occupied, 0.1, first.origin)
    empty = OccupancyMap.make_empty(first.origin[:2], first.top_right_pixel_world_coords(), 0.05)
    expected = occupied.repeat(2, axis=0).repeat(2, axis=1)
    np.testing.assert_array_equal(merge_occupancy_maps([coarse, empty]).occupied_mask(), expected)
    for resolution, origin, expected in (
        (1.0, (1.5, 0.0, 0.0), [[False, True, True]]),
        (1.2, (0.0, 0.0, 0.0), [[True, True], [True, True]]),
    ):
        first = OccupancyMap(np.full((1, 1), OccupancyMapDataValue.FREESPACE), 1.0, (0.0, 0.0, 0.0))
        second = OccupancyMap(np.full((1, 1), OccupancyMapDataValue.OCCUPIED), resolution, origin)
        np.testing.assert_array_equal(merge_occupancy_maps([first, second]).occupied_mask(), expected)
    # A cell crossing the world origin keeps both covered cells, regardless of merge grouping.
    obstacle = OccupancyMap(np.full((1, 1), OccupancyMapDataValue.OCCUPIED), 1.0, (-0.4, 0.0, 0.0))
    first = OccupancyMap.make_empty((-0.9, 0.0), (0.1, 1.0), 1.0)
    second = OccupancyMap.make_empty((-1.0, 0.0), (0.0, 1.0), 1.0)
    for maps in ([obstacle, first, second], [merge_occupancy_maps([obstacle, first]), second]):
        merged = merge_occupancy_maps(maps)
        assert merged.origin == (-1.0, 0.0, 0.0)
        np.testing.assert_array_equal(merged.occupied_mask(), [[True, True]])
    # Reconstructing a distant grid edge must not introduce another column through round-off.
    wide = OccupancyMap(np.ones((1, 41), dtype=np.uint8), 0.05, (-2.0, 0.0, 0.0))
    np.testing.assert_array_equal(merge_occupancy_maps([wide]).data, wide.data)
    # Positive-area overlap must not disappear just because it misses either cell's center.
    obstacle = OccupancyMap(np.full((1, 1), OccupancyMapDataValue.OCCUPIED), 1.0, (0.6, 0.0, 0.0))
    for value in (OccupancyMapDataValue.OCCUPIED, OccupancyMapDataValue.UNKNOWN):
        first = OccupancyMap(np.full((1, 1), value), 1.0, (0.0, 0.0, 0.0))
        merged = merge_occupancy_maps([first, obstacle], OccupancyMapMergeMethod.INTERSECTION)
        np.testing.assert_array_equal(merged.occupied_mask(), [[True]])
    # Touching or disjoint map bounds have no shared area, even inside the same grid cell.
    first.origin = (0.03, 0.0, 0.0)
    for x in (1.03, 1.04):
        obstacle = OccupancyMap(np.full((1, 1), OccupancyMapDataValue.OCCUPIED), 0.1, (x, 0.0, 0.0))
        assert merge_occupancy_maps([first, obstacle], OccupancyMapMergeMethod.INTERSECTION).data.size == 0


@pytest.mark.parametrize(
    ("extent", "resolution", "expected"),
    [(0.3 * 3, 0.1, 9), (2.0 + 1e-15, 1.0, 2), (2.0 + 1e-12, 1.0, 3)],
)
def test_map_bounds_cover_fractional_cells(extent: float, resolution: float, expected: int) -> None:
    start = np.array([-1.2, 3.5])
    end = start + extent
    omap = OccupancyMap.make_empty(start, end, resolution)
    assert omap.data.shape == (expected, expected)
    np.testing.assert_allclose(
        omap.world_to_pixel_numpy(np.array([start, end])),
        [[0.0, expected], [extent / resolution, expected - extent / resolution]],
        atol=1e-14,
    )
    boundary = np.array([start, (end[0], start[1]), end, (start[0], end[1])])
    assert OccupancyMap.from_occupancy_boundary(boundary, resolution).data.shape == omap.data.shape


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
    point, distance, _, _ = path.find_nearest(torch.tensor(query))
    torch.testing.assert_close(point, torch.tensor(expected_point), atol=1e-12, rtol=1e-6)
    assert float(distance) == pytest.approx(expected_distance, abs=1e-12)
    torch.testing.assert_close(path.get_point_by_distance(distance), point, atol=1e-12, rtol=1e-6)
    assert float(path.get_path_length()) == pytest.approx(2 * length, abs=1e-12)
