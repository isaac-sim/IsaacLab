# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Checks for comparing particle and segment positions across benchmark runs."""

import numpy as np
import pytest

from scripts.benchmarks.benchmark_deformables import beam_corners, position_error


def test_position_error():
    """One point moves five meters and its counterpart in the other world stays put."""
    reference = np.zeros((2, 1, 3))
    positions = np.array([[[0.0, 3.0, -4.0]], [[0.0, 0.0, 0.0]]])
    error = position_error(reference, positions)
    assert error["max_error_m"] == pytest.approx(5.0)
    assert error["rms_error_m"] == pytest.approx(5.0 / np.sqrt(2))
    # Broadcasting a single reference world across the batch would silently score an unrelated rollout.
    with pytest.raises(ValueError, match="matching finite positions"):
        position_error(reference[:1], positions)


def test_beam_corners_track_material_points():
    """Keep the reference tied to initial material points when the beam bends past its original bounds."""
    corners = np.array([[[x, y, z] for x in (-3, 3) for y in (-1, 1) for z in (-1, 1)]])
    mesh = np.concatenate([np.zeros((1, 1, 3)), corners[:, ::-1]], axis=1)
    moved = mesh.copy()
    moved[0, 1] = [0, 0, 0]
    moved[0, 0] = [10, 10, 10]
    start, end = beam_corners(mesh, moved)
    np.testing.assert_array_equal(start, corners)
    np.testing.assert_array_equal(end[0, -1], [0, 0, 0])
