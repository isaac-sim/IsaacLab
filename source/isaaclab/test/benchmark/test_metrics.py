# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for the benchmark metrics helpers (Isaac-Sim-free)."""

import pytest

from isaaclab.benchmark.metrics import (
    SUCCESS_RATE_LOG_TAGS,
    SuccessRateTracker,
    get_success_rate_log,
    success_rate_step_value,
)

# Benchmark tests run in the nightly tier.
pytestmark = pytest.mark.nightly


def test_get_success_rate_log_prefers_first_tag():
    data = {"Episode/Metrics/success_rate": [0.5], "Metrics/success_rate": [0.9]}
    assert get_success_rate_log(data) == [0.9]
    assert get_success_rate_log({}) is None


def test_success_rate_tracker_convergence():
    t = SuccessRateTracker(threshold=0.5, window=2, num_steps_per_env=1)
    for v in (0.6, 0.7):
        t.record_step({"log": {"Metrics/success_rate": v}})
        # No process group is initialized, so the reduction leaves the local samples unchanged.
        t.all_reduce_iteration("cpu")
        t.end_iteration()
    assert t.converged is True
    assert t.tail_mean == pytest.approx(0.65)


def test_success_rate_tracker_multi_step_boundary():
    # num_steps_per_env=3: boundary fires after step 3, not after 1 or 2.
    t = SuccessRateTracker(threshold=0.5, window=1, num_steps_per_env=3)
    t.record_step({"log": {"Metrics/success_rate": 0.6}})
    assert t.at_iteration_boundary is False
    t.record_step({"log": {"Metrics/success_rate": 0.6}})
    assert t.at_iteration_boundary is False
    t.record_step({"log": {"Metrics/success_rate": 0.6}})
    assert t.at_iteration_boundary is True
    t.end_iteration()
    assert len(t.history) == 1
    # A step without success data still advances the step count but records nothing.
    t = SuccessRateTracker(threshold=0.5, window=1, num_steps_per_env=2)
    t.record_step({"log": {}})
    assert t.at_iteration_boundary is False
    assert t.end_iteration() is None
    assert t.history == []


def test_success_rate_step_value_reads_scalar():
    import torch

    tag = SUCCESS_RATE_LOG_TAGS[0]
    assert success_rate_step_value({tag: torch.tensor(0.75)}) == pytest.approx(0.75)
    assert success_rate_step_value({tag: 0.5}) == pytest.approx(0.5)
    assert success_rate_step_value({"other/metric": 1.0}) is None
