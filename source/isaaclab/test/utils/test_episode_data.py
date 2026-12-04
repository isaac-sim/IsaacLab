# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Unit tests for indexing recorded episode samples."""

import pytest
import torch

from isaaclab.utils.datasets import EpisodeData

pytestmark = [pytest.mark.unit, pytest.mark.kitless]


def test_episode_index_bounds():
    """Indices past either end return None; valid negative indices count from the end."""
    actions = torch.tensor([[1.0], [2.0]])
    episode = EpisodeData()
    episode.data = {"actions": actions, "states": {"robot": actions}, "joint_targets": {"robot": torch.empty(0, 1)}}

    assert episode.get_action(-3) is None
    torch.testing.assert_close(episode.get_action(-1), actions[1])
    assert episode.get_state(-3) is None
    torch.testing.assert_close(episode.get_state(-1)["robot"], actions[1:])
    assert episode.get_joint_target(-1) is None
