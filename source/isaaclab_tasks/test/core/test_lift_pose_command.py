# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Unit tests for the lift object pose command generator."""

from types import SimpleNamespace

import pytest
import torch

from isaaclab_tasks.core.lift.mdp.commands.pose_commands import ObjectUniformPoseCommand
from isaaclab_tasks.core.lift.mdp.commands.pose_commands_cfg import ObjectUniformPoseCommandCfg

pytestmark = pytest.mark.unit


def _make_env(num_envs: int = 2) -> SimpleNamespace:
    root_pos = torch.zeros(num_envs, 3)
    identity_quat = torch.tensor([[0.0, 0.0, 0.0, 1.0]]).repeat(num_envs, 1)
    identity_pose = torch.cat([root_pos, identity_quat], dim=-1)
    robot = SimpleNamespace(
        data=SimpleNamespace(
            root_pos_w=SimpleNamespace(torch=root_pos),
            root_quat_w=SimpleNamespace(torch=identity_quat),
        )
    )
    obj = SimpleNamespace(
        data=SimpleNamespace(
            root_link_pose_w=SimpleNamespace(torch=identity_pose),
        )
    )
    return SimpleNamespace(
        num_envs=num_envs,
        device="cpu",
        sim=SimpleNamespace(vis_marker_registry=SimpleNamespace(clear_debug_vis_callback=lambda _term: None)),
        scene={"robot": robot, "object": obj},
    )


def test_object_uniform_pose_command_initializes_with_identity_xyzw_quaternion() -> None:
    """Initial object pose command buffers hold the XYZW identity quaternion and yield zero error at the origin."""
    cfg = ObjectUniformPoseCommandCfg(
        asset_name="robot",
        object_name="object",
        resampling_time_range=(1.0, 1.0),
        position_only=False,
        ranges=ObjectUniformPoseCommandCfg.Ranges(
            pos_x=(0.5, 0.5),
            pos_y=(0.0, 0.0),
            pos_z=(0.0, 0.0),
            roll=(0.0, 0.0),
            pitch=(0.0, 0.0),
            yaw=(0.0, 0.0),
        ),
    )
    term = ObjectUniformPoseCommand(cfg, _make_env(num_envs=2))

    expected_pose = torch.tensor([[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]])
    torch.testing.assert_close(term.pose_command_b, expected_pose)
    torch.testing.assert_close(term.pose_command_w, expected_pose)

    term._update_metrics()
    torch.testing.assert_close(term.metrics["position_error"], torch.zeros(2))
    torch.testing.assert_close(term.metrics["orientation_error"], torch.zeros(2))
