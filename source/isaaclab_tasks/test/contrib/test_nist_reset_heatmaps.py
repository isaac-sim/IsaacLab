# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for the NIST reset-label by assembly-variant heatmaps."""

from types import SimpleNamespace

import torch

from isaaclab_tasks.contrib.nist.utils.variant_event_combinators import variant_reset_accumulator


def test_cell_heatmaps_average_measured_slots_per_cell() -> None:
    """Success averages measured slots per cell, probability sums per cell, and unmeasured cells are gray."""
    accumulator = SimpleNamespace(
        state_tag_names=["approach", "insert"],
        _num_variants=2,
        _num_cells=4,
        state_cell_indices=torch.tensor([0, 0, 1, 2, 3, 3]),
        success_monitor=SimpleNamespace(
            success_rate=torch.tensor([1.0, 0.0, 0.5, 0.7, 0.2, 0.4]),
            success_size=torch.tensor([1, 1, 1, 0, 1, 0]),
        ),
        _sampler=SimpleNamespace(probabilities=SimpleNamespace(torch=torch.tensor([0.1, 0.1, 0.2, 0.2, 0.2, 0.2]))),
    )

    images = variant_reset_accumulator._cell_heatmaps(accumulator)

    success, probability = images["Metrics/reset_success_rate"], images["Metrics/reset_probability"]
    assert success.shape == probability.shape == (32, 32, 3)
    assert success.dtype == torch.uint8
    # cell centers, rows are reset labels and columns are assembly variants
    assert success[::16, ::16].tolist() == [[[128, 128, 0], [128, 128, 0]], [[128, 128, 128], [204, 51, 0]]]
    assert probability[::16, ::16].tolist() == [[[128, 128, 0], [128, 128, 0]], [[128, 128, 0], [0, 255, 0]]]
