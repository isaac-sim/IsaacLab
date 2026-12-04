# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from types import SimpleNamespace

import pytest
import torch

from isaaclab.envs.mdp.actions.joint_actions import JointPositionAction, JointVelocityAction

pytestmark = pytest.mark.kitless

DEFAULTS = torch.arange(6.0).reshape(2, 3)


def _make_action(action_type, use_default_offset: bool = True):
    """Build an action over joints 0 and 2 of two environments, with a stale offset of -1."""
    action = object.__new__(action_type)
    action.cfg = SimpleNamespace(use_default_offset=use_default_offset)
    action._joint_ids = [0, 2]
    action._raw_actions = torch.ones(2, 2)
    action._offset = torch.full((2, 2), -1.0)
    data = SimpleNamespace(
        default_joint_pos=SimpleNamespace(torch=DEFAULTS), default_joint_vel=SimpleNamespace(torch=-DEFAULTS)
    )
    action._asset = SimpleNamespace(data=data)
    return action


@pytest.mark.parametrize(("action_type", "sign"), [(JointPositionAction, 1.0), (JointVelocityAction, -1.0)])
def test_reset_refreshes_default_offset(action_type, sign):
    """Reset reloads the offset of the reset environments from defaults that reset events may have changed."""
    action = _make_action(action_type)
    expected = sign * DEFAULTS[:, [0, 2]]
    action.reset(torch.tensor([1]))
    torch.testing.assert_close(action._offset[0], torch.full((2,), -1.0))
    torch.testing.assert_close(action._offset[1], expected[1])
    action.reset()
    torch.testing.assert_close(action._offset, expected)

    action = _make_action(action_type, use_default_offset=False)
    action.reset()
    torch.testing.assert_close(action._offset, torch.full((2, 2), -1.0))
