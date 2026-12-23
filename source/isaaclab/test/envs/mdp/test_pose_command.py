# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Unit tests for pose command generators."""

from types import SimpleNamespace

import pytest
import torch

from isaaclab.envs.mdp.commands import UniformPoseCommand, UniformPoseCommandCfg

pytestmark = pytest.mark.unit


def _make_env(num_envs: int = 2) -> SimpleNamespace:
    root_pos = torch.zeros(num_envs, 3)
    identity_quat = torch.tensor([[0.0, 0.0, 0.0, 1.0]]).repeat(num_envs, 1)
    robot = SimpleNamespace(
        find_bodies=lambda _name: ([0], ["tool"]),
        data=SimpleNamespace(
            root_pos_w=SimpleNamespace(torch=root_pos),
            root_quat_w=SimpleNamespace(torch=identity_quat),
            body_pos_w=SimpleNamespace(torch=root_pos.unsqueeze(1)),
            body_quat_w=SimpleNamespace(torch=identity_quat.unsqueeze(1)),
        ),
    )
    return SimpleNamespace(
        num_envs=num_envs,
        device="cpu",
        scene={"robot": robot},
        sim=SimpleNamespace(vis_marker_registry=SimpleNamespace(clear_debug_vis_callback=lambda _term: None)),
        extras={},
    )


def test_uniform_pose_command_initializes_with_identity_xyzw_quaternion() -> None:
    """Initial pose command buffers hold the XYZW identity quaternion and match an upright body at the origin."""
    cfg = UniformPoseCommandCfg(
        asset_name="robot",
        body_name="tool",
        resampling_time_range=(1.0, 1.0),
        ranges=UniformPoseCommandCfg.Ranges(
            pos_x=(0.5, 0.5),
            pos_y=(0.0, 0.0),
            pos_z=(0.0, 0.0),
            roll=(0.0, 0.0),
            pitch=(0.0, 0.0),
            yaw=(0.0, 0.0),
        ),
        position_success_threshold=0.05,
        orientation_success_threshold=0.1,
    )
    term = UniformPoseCommand(cfg, _make_env(num_envs=2))

    expected_pose = torch.tensor([[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]])
    torch.testing.assert_close(term.pose_command_b, expected_pose)
    torch.testing.assert_close(term.pose_command_w, expected_pose)
    torch.testing.assert_close(term.compute_success(), torch.tensor([True, True]))

    # Resampling a subset of environments leaves the remaining environments at the identity pose.
    term._resample_command([0])
    torch.testing.assert_close(term.pose_command_b[0], torch.tensor([0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]))
    torch.testing.assert_close(term.pose_command_b[1], expected_pose[1])
