# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Unit tests for MDP reward terms."""

import math
from types import SimpleNamespace

import pytest
import torch

from isaaclab.envs.mdp.rewards import joint_pos_target_l2
from isaaclab.managers import SceneEntityCfg

pytestmark = pytest.mark.unit


def _env_with_joint_pos(joint_pos: torch.Tensor) -> SimpleNamespace:
    robot = SimpleNamespace(data=SimpleNamespace(joint_pos=SimpleNamespace(torch=joint_pos)))
    return SimpleNamespace(scene={"robot": robot})


def test_joint_pos_target_l2_wraps_the_deviation_from_the_target() -> None:
    """A joint is penalized by its angular distance to the target, also across pi and after full revolutions."""
    # Per environment, with target 3 rad: 0.2 rad past the target across pi, 0.28 rad past it across -pi,
    # a full revolution past it, and 0.5 rad short of it without crossing pi.
    joint_pos = torch.tensor([[3.2], [-3.0], [3.0 + 2.0 * math.pi], [2.5]])
    env = _env_with_joint_pos(joint_pos)

    result = joint_pos_target_l2(env, target=3.0, asset_cfg=SceneEntityCfg("robot", joint_ids=[0]))

    expected = torch.tensor([0.2, 2.0 * math.pi - 6.0, 0.0, 0.5]).square()
    torch.testing.assert_close(result, expected, atol=1e-5, rtol=1e-4)


def test_joint_pos_target_l2_sums_the_selected_joints() -> None:
    """With a zero target, the penalty is the sum of the squared wrapped positions of the selected joints."""
    joint_pos = torch.tensor([[0.5, -1.0, 2.0 * math.pi + 0.25]])
    env = _env_with_joint_pos(joint_pos)

    result = joint_pos_target_l2(env, target=0.0, asset_cfg=SceneEntityCfg("robot", joint_ids=[0, 2]))

    torch.testing.assert_close(result, torch.tensor([0.5**2 + 0.25**2]), atol=1e-5, rtol=1e-4)
