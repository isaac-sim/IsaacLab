# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from types import SimpleNamespace

import pytest
import torch

from isaaclab_tasks.contrib.velocity.config.asimov_1.mdp.actions import JointZeroOffsetPositionAction

pytestmark = pytest.mark.kitless


def test_reset_keeps_zero_offset() -> None:
    """After reset, a zero action targets the refreshed default plus the environment's calibration zero offset."""
    action = object.__new__(JointZeroOffsetPositionAction)
    action.cfg = SimpleNamespace(use_default_offset=True, clip=None)
    action._joint_ids = slice(None)
    action._raw_actions = torch.zeros(2, 2)
    action._processed_actions = torch.zeros(2, 2)
    action._scale = 1.0
    action._offset = torch.zeros(2, 2)
    action._joint_zero_offset = torch.tensor([[0.1, 0.2], [0.3, 0.4]])
    defaults = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    action._asset = SimpleNamespace(data=SimpleNamespace(default_joint_pos=SimpleNamespace(torch=defaults)))

    action.reset(torch.tensor([1]))
    action.process_actions(torch.zeros(2, 2))

    torch.testing.assert_close(action.processed_actions, torch.tensor([[0.0, 0.0], [3.3, 4.4]]))
