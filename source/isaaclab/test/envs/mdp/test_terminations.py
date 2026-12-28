# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Unit tests for MDP termination terms."""

import math
from types import SimpleNamespace

import torch

from isaaclab.envs.mdp.terminations import (
    bad_orientation,
    joint_effort_out_of_limit,
    joint_vel_out_of_manual_limit,
)
from isaaclab.managers import SceneEntityCfg


def test_joint_effort_limit_terminates_only_environments_with_clipped_selected_joints() -> None:
    """Terminate exactly the environments whose applied effort differs from the computed effort on selected joints."""
    computed = torch.tensor([10.0, 20.0, 30.0]).repeat(4, 1)
    # With joints 0 and 1 selected: environment 0 clips one selected joint, environment 1 clips nothing,
    # environment 2 clips both selected joints, and environment 3 clips only the unselected joint.
    applied = torch.tensor([[10.0, 19.0, 30.0], [10.0, 20.0, 30.0], [9.0, 17.0, 30.0], [10.0, 20.0, 29.0]])
    robot = SimpleNamespace(
        actuators=SimpleNamespace(
            computed_effort=SimpleNamespace(torch=computed), applied_effort=SimpleNamespace(torch=applied)
        )
    )
    env = SimpleNamespace(scene={"robot": robot})

    result = joint_effort_out_of_limit(env, SceneEntityCfg("robot", joint_ids=[0, 1]))

    torch.testing.assert_close(result, torch.tensor([True, False, True, False]))


def test_joint_velocity_limit_terminates_non_finite_values() -> None:
    """Terminate environments with non-finite joint velocities before they reach observations."""
    joint_vel = torch.tensor([[1.0, 2.0], [float("nan"), 2.0], [float("inf"), 2.0], [101.0, 2.0]])
    robot = SimpleNamespace(data=SimpleNamespace(joint_vel=SimpleNamespace(torch=joint_vel)))
    env = SimpleNamespace(scene={"robot": robot})

    result = joint_vel_out_of_manual_limit(env, max_velocity=100.0, asset_cfg=SceneEntityCfg("robot"))

    torch.testing.assert_close(result, torch.tensor([False, True, True, True]))


def test_bad_orientation_terminates_upside_down_root() -> None:
    """Terminate upside-down roots even when rounding pushes the projected gravity past unit length."""
    # Upside down with gravity rounded past one, exactly upside down, upright, and tilted by 0.5 rad.
    past_one = torch.nextafter(torch.tensor(1.0), torch.tensor(2.0)).item()
    gravity_z = torch.tensor([past_one, 1.0, -past_one, -math.cos(0.5)])
    gravity = torch.stack((torch.zeros(4), torch.zeros(4), gravity_z), dim=-1)
    robot = SimpleNamespace(data=SimpleNamespace(projected_gravity_b=SimpleNamespace(torch=gravity)))
    env = SimpleNamespace(scene={"robot": robot})

    result = bad_orientation(env, limit_angle=1.0)

    torch.testing.assert_close(result, torch.tensor([True, True, False, False]))
