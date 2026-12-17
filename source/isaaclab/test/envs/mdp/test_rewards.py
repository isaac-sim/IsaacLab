# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Unit tests for MDP reward terms."""

from types import SimpleNamespace

import pytest
import torch

from isaaclab.envs.mdp.rewards import body_ang_vel_xy_l2
from isaaclab.managers import SceneEntityCfg

pytestmark = pytest.mark.unit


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
