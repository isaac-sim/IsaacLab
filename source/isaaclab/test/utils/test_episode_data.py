# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import pytest
import torch

from isaaclab.utils.datasets import EpisodeData

pytestmark = [pytest.mark.unit, pytest.mark.kitless]


def test_negative_index_past_start_returns_none() -> None:
    """Indices before the first sample are out of range, like those after the last."""
    episode = EpisodeData()
    episode.data = {"actions": torch.zeros(2, 1), "states": {"robot": torch.zeros(2, 1)}}
    assert episode.get_action(-3) is None
    assert episode.get_state(-3) is None
