# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from types import SimpleNamespace

import pytest
import torch

from isaaclab_tasks.contrib.velocity.config.asimov_1.mdp.actions import JointZeroOffsetPositionAction

pytestmark = pytest.mark.kitless


def test_reset_keeps_zero_offset():
    """Reset refreshes the default offset without dropping the per-environment calibration zero offset."""
    action = object.__new__(JointZeroOffsetPositionAction)
    action.cfg = SimpleNamespace(use_default_offset=True)
    action._joint_ids = slice(None)
    action._raw_actions = torch.zeros(2, 2)
    action._offset = torch.zeros(2, 2)
    action._zero_offset = torch.tensor([[0.1, 0.2], [0.3, 0.4]])
    defaults = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    action._asset = SimpleNamespace(data=SimpleNamespace(default_joint_pos=SimpleNamespace(torch=defaults)))

    action.reset(torch.tensor([1]))

    torch.testing.assert_close(action._offset, torch.tensor([[0.0, 0.0], [3.3, 4.4]]))
