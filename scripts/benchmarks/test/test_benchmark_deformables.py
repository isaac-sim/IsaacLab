# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Checks for deformable benchmark throughput and position comparisons."""

from dataclasses import replace

import numpy as np
import pytest

from isaaclab.benchmark import StartupTime
from isaaclab.benchmark.builders import build_runtime

from scripts.benchmarks.benchmark_deformables import beam_corners, position_error, training_throughput


def test_training_throughput():
    """Two 30-frame iterations take four seconds total, including three seconds for the first."""
    runtime = build_runtime(
        startup_time_s=StartupTime(app_launch=0, env_creation=0, first_step=3),
        iteration_times_s=[3, 1],
        steps_per_iteration=30,
        collection_fps=[],
        total_fps=[10, 30],
    )
    assert training_throughput(runtime) == (15, 30)
    assert training_throughput(replace(runtime, iterations_completed=1, total_wall_time_s=3)) == (10, None)
    with pytest.raises(RuntimeError, match="timings"):
        training_throughput(replace(runtime, iterations_completed=0, total_wall_time_s=0))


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
