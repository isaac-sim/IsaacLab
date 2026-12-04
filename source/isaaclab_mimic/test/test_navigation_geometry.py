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
    Point2d,
    _num_cells,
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


@pytest.mark.parametrize("quarter_turns", [0, 1, 2, 3])
def test_occupancy_map_transform_keeps_cells(quarter_turns: int) -> None:
    occupied = np.random.default_rng(0).random((6, 9)) < 0.4
    omap = OccupancyMap.from_masks(~occupied, occupied, 0.05, (0.2, -0.1, 0.0))
    transform = make_translate_transform(0.35, -1.2) @ make_rotate_transform(quarter_turns * np.pi / 2)
    np.testing.assert_array_equal(omap.transformed(transform).occupied_mask(), np.rot90(occupied, quarter_turns))


def test_occupancy_map_merge_keeps_cells() -> None:
    occupied = np.random.default_rng(0).random((6, 9)) < 0.4
    first = OccupancyMap.from_masks(~occupied, occupied, 0.05, (0.2, -0.1, 0.0))
    # shifted three cells right and two cells down
    second = OccupancyMap.from_masks(~occupied, occupied, 0.05, (0.35, -0.2, 0.0))
    expected = np.zeros((8, 12), dtype=bool)
    expected[:6, :9] |= occupied
    expected[2:, 3:] |= occupied
    np.testing.assert_array_equal(merge_occupancy_maps([first, second]).occupied_mask(), expected)


def test_occupancy_map_merge_half_cell_offset() -> None:
    occupied = np.ones((1, 1), dtype=bool)
    first = OccupancyMap.from_masks(~occupied, occupied, 1.0, (0.0, 0.0, 0.0))
    second = OccupancyMap.from_masks(~occupied, occupied, 1.0, (1.5, 0.0, 0.0))
    merged = merge_occupancy_maps([first, second])
    assert merged.width_pixels() == 3
    # each source keeps its single cell; the half-cell offset snaps to the nearest cell
    assert merged.occupied_mask().sum() == 2
    assert merged.occupied_mask()[0, 0]


@pytest.mark.parametrize(
    ("extent", "resolution", "expected"),
    [(0.15, 0.05, 3), (0.3 * 3, 0.1, 9), (2.0 + 1e-12, 1.0, 2), (2.0000005, 1.0, 3), (2.4, 1.0, 3)],
)
def test_num_cells_only_absorbs_round_off(extent: float, resolution: float, expected: int) -> None:
    assert int(_num_cells([extent], resolution)[0]) == expected
