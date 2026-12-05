# Copyright (c) 2024-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Cell geometry and distance-consistent navigation paths."""

import numpy as np
import pytest
import torch

from isaaclab.utils.math import quat_from_euler_xyz

from isaaclab_mimic.locomanipulation_sdg.occupancy_map_utils import OccupancyMap, OccupancyMapDataValue, Point2d
from isaaclab_mimic.locomanipulation_sdg.path_utils import ParameterizedPath
from isaaclab_mimic.locomanipulation_sdg.scene_utils import HasPose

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


@pytest.mark.parametrize("shape", [(7,), (2, 7), (2, 1, 7)])
def test_navigation_heading(shape: tuple[int, ...], monkeypatch: pytest.MonkeyPatch) -> None:
    angles = torch.tensor([0.8, 0.6, -1.0])
    quat = quat_from_euler_xyz(*angles.unbind())
    pose = torch.cat([torch.tensor([0.7, -0.2, 0.9]), quat]).expand(shape)
    monkeypatch.setattr(HasPose, "get_pose", lambda self: pose)
    entity = HasPose()
    expected = torch.tensor([0.7, -0.2, -1.0]).expand(shape[:-1] + (3,))
    torch.testing.assert_close(entity.get_pose_2d(), expected)
    heading = entity.get_transform_2d()[..., :2, 0]
    torch.testing.assert_close(heading, torch.stack([angles[2].cos(), angles[2].sin()]).expand_as(heading))
