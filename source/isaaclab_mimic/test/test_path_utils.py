# Copyright (c) 2024-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Nearest-point consistency and rejection of invalid navigation endpoints."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from isaaclab_mimic.locomanipulation_sdg import path_utils
from isaaclab_mimic.locomanipulation_sdg.occupancy_map_utils import OccupancyMap

pytestmark = pytest.mark.kitless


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
def test_find_nearest_distance_matches_nearest_point(length, query, expected_point, expected_distance):
    path = path_utils.ParameterizedPath(torch.tensor([[0.0, 0.0], [length, 0.0], [length, length]]))
    point, distance, _, _ = path.find_nearest(torch.tensor(query))

    torch.testing.assert_close(point, torch.tensor(expected_point), atol=1e-12, rtol=1e-6)
    assert float(distance) == pytest.approx(expected_distance, abs=1e-12)
    torch.testing.assert_close(path.get_point_by_distance(distance), point, atol=1e-12, rtol=1e-6)


@pytest.mark.parametrize(("start_xy", "end_xy"), [((-0.05, 0.5), (0.5, 0.5)), ((0.5, 0.5), (0.5, 1.05))])
def test_plan_path_rejects_endpoint_outside_map(start_xy, end_xy, monkeypatch):
    monkeypatch.setattr(
        path_utils, "_get_mobility_path_planner", lambda: pytest.fail("An out-of-bounds endpoint reached the planner")
    )
    occupied = np.zeros((10, 10), dtype=bool)
    omap = OccupancyMap.from_masks(~occupied, occupied, 0.1, (0.0, 0.0, 0.0))
    start = SimpleNamespace(get_pose_2d=lambda: torch.tensor([[*start_xy, 0.0]]))
    end = SimpleNamespace(get_pose_2d=lambda: torch.tensor([[*end_xy, 0.0]]))

    assert path_utils.plan_path(start, end, omap) is None
