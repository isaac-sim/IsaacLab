# Copyright (c) 2024-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Occupancy-map cell bounds and obstacle clearance."""

import numpy as np
import pytest

from isaaclab_mimic.locomanipulation_sdg.occupancy_map_utils import OccupancyMap, OccupancyMapDataValue, Point2d

pytestmark = pytest.mark.kitless


@pytest.mark.parametrize(("meters", "radius"), [(0.02, 0), (0.05, 1), (0.16, 3)])
def test_buffered_grows_obstacles_by_radius_on_every_side(meters, radius):
    occupied = np.zeros((15, 15), dtype=bool)
    occupied[7, 7] = True
    omap = OccupancyMap.from_masks(~occupied, occupied, 0.05, (0.0, 0.0, 0.0))

    buffered = omap.buffered_meters(meters).occupied_mask()
    rows, cols = np.nonzero(buffered)
    assert (rows.min(), rows.max()) == (7 - radius, 7 + radius)
    assert (cols.min(), cols.max()) == (7 - radius, 7 + radius)
    np.testing.assert_array_equal(buffered, buffered[::-1, :])
    np.testing.assert_array_equal(buffered, buffered[:, ::-1])
    np.testing.assert_array_equal(omap.occupied_mask(), occupied)


@pytest.mark.parametrize(
    ("xy", "in_bounds", "free"),
    [
        ((-0.05, 0.5), False, False),
        ((1.05, 0.5), False, False),
        ((0.5, -0.05), False, False),
        ((0.5, 1.05), False, False),
        ((0.05, 0.05), True, True),
        ((0.05, 0.95), True, True),
        ((0.95, 0.05), True, True),
        ((0.55, 0.45), True, False),
        ((0.65, 0.35), True, False),
    ],
)
def test_world_point_bounds_and_freespace(xy, in_bounds, free):
    occupied = np.zeros((10, 10), dtype=bool)
    occupied[5, 5] = True
    omap = OccupancyMap.from_masks(~occupied, occupied, 0.1, (0.0, 0.0, 0.0))
    omap.data[6, 6] = OccupancyMapDataValue.UNKNOWN

    assert omap.check_world_point_in_bounds(Point2d(*xy)) == in_bounds
    assert omap.check_world_point_in_freespace(Point2d(*xy)) == free
