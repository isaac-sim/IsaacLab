# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Unit tests for MDP reward terms."""

import math
from types import SimpleNamespace

import pytest
import torch

from isaaclab.envs.mdp.rewards import body_ang_vel_xy_l2, joint_pos_target_l2
from isaaclab.managers import SceneEntityCfg

pytestmark = pytest.mark.unit


def test_joint_pos_target_l2_wraps_the_deviation_from_the_target() -> None:
    """Each selected joint adds its squared angular distance to the target, also across pi and after a turn."""
    # Target 3 rad, joints 0 and 2 selected, joint 1 (3 rad away) not selected. Environment 0: 0.2 rad past the
    # target across pi, and a full revolution plus 0.1 rad past it. Environment 1: 0.28 rad past it across -pi,
    # and 0.5 rad short of it without crossing pi.
    joint_pos = torch.tensor([[3.2, 0.0, 3.0 + 2.0 * math.pi + 0.1], [-3.0, 0.0, 2.5]])
    robot = SimpleNamespace(data=SimpleNamespace(joint_pos=SimpleNamespace(torch=joint_pos)))
    env = SimpleNamespace(scene={"robot": robot})

    result = joint_pos_target_l2(env, target=3.0, asset_cfg=SceneEntityCfg("robot", joint_ids=[0, 2]))

    expected = torch.tensor([0.2**2 + 0.1**2, (2.0 * math.pi - 6.0) ** 2 + 0.5**2])
    torch.testing.assert_close(result, expected, atol=1e-5, rtol=1e-4)


def _env_with_body_ang_vel(body_ang_vel_w: torch.Tensor) -> SimpleNamespace:
    robot = SimpleNamespace(data=SimpleNamespace(body_ang_vel_w=SimpleNamespace(torch=body_ang_vel_w)))
    return SimpleNamespace(scene={"robot": robot})


def test_body_ang_vel_xy_l2_sums_roll_and_pitch_rates_over_the_selected_bodies() -> None:
    """The penalty is one value per environment: the squared x and y rates summed over the selected bodies."""
    # Two environments with three bodies each; the z rate (yaw) must not contribute.
    body_ang_vel_w = torch.tensor(
        [
            [[1.0, 2.0, 10.0], [3.0, 0.0, 20.0], [0.0, 4.0, 30.0]],
            [[0.0, 0.0, 40.0], [1.0, 1.0, 50.0], [2.0, 0.0, 60.0]],
        ]
    )
    env = _env_with_body_ang_vel(body_ang_vel_w)

    single = body_ang_vel_xy_l2(env, SceneEntityCfg("robot", body_ids=[0]))
    selected = body_ang_vel_xy_l2(env, SceneEntityCfg("robot", body_ids=[0, 2]))
    all_bodies = body_ang_vel_xy_l2(env, SceneEntityCfg("robot"))

    torch.testing.assert_close(single, torch.tensor([5.0, 0.0]))
    torch.testing.assert_close(selected, torch.tensor([21.0, 4.0]))
    torch.testing.assert_close(all_bodies, torch.tensor([30.0, 6.0]))
