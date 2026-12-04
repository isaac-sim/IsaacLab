# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from types import SimpleNamespace

import pytest
import torch

from isaaclab.envs.mdp.actions.joint_actions import JointAction, JointPositionAction, JointVelocityAction

pytestmark = pytest.mark.kitless

DEFAULTS = torch.arange(6.0).reshape(2, 3)


def _make_action(action_type: type[JointAction], use_default_offset: bool = True) -> JointAction:
    """Build an unscaled action over joints 0 and 2 of two environments, with a stale offset of -1."""
    action = object.__new__(action_type)
    action.cfg = SimpleNamespace(use_default_offset=use_default_offset, clip=None)
    action._joint_ids = torch.tensor([0, 2])
    action._raw_actions = torch.zeros(2, 2)
    action._processed_actions = torch.zeros(2, 2)
    action._scale = 1.0
    action._offset = torch.full((2, 2), -1.0)
    data = SimpleNamespace(
        default_joint_pos=SimpleNamespace(torch=DEFAULTS), default_joint_vel=SimpleNamespace(torch=-DEFAULTS)
    )
    action._asset = SimpleNamespace(data=data)
    return action


def _zero_action_target(action: JointAction) -> torch.Tensor:
    action.process_actions(torch.zeros(2, 2))
    return action.processed_actions


@pytest.mark.parametrize(("action_type", "sign"), [(JointPositionAction, 1.0), (JointVelocityAction, -1.0)])
def test_reset_refreshes_default_offset(action_type: type[JointAction], sign: float) -> None:
    """A zero action targets the defaults of reset environments, which reset events may have changed."""
    action = _make_action(action_type)
    expected = sign * DEFAULTS[:, [0, 2]]
    action.reset(torch.tensor([1]))
    torch.testing.assert_close(_zero_action_target(action), torch.stack((torch.full((2,), -1.0), expected[1])))
    action.reset()
    torch.testing.assert_close(_zero_action_target(action), expected)

    action = _make_action(action_type, use_default_offset=False)
    action.reset()
    torch.testing.assert_close(_zero_action_target(action), torch.full((2, 2), -1.0))
