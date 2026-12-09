# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Metric pose actions and named task state for an external agent on Franka Reach."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

import isaaclab.envs.mdp as mdp
from isaaclab.managers import ObservationGroupCfg, ObservationTermCfg
from isaaclab.utils import configclass
from isaaclab.utils import math as math_utils

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

ACTION_DESCRIPTION = (
    "Target pose of the panda_hand body in the robot base frame: position [x, y, z] in meters,"
    " then orientation quaternion [qx, qy, qz, qw]."
)


def metric_pose_action(pose: torch.Tensor, env: ManagerBasedRLEnv, env_ids: torch.Tensor) -> torch.Tensor:
    """Convert base-frame poses [m, xyzw] to the absolute IK controller's normalized input."""
    cfg = env.action_manager.get_term("arm_action").cfg
    norm = pose[:, 3:].norm(dim=-1, keepdim=True)
    identity = pose.new_tensor((0.0, 0.0, 0.0, 1.0)).expand_as(pose[:, 3:])
    pose[:, 3:] = torch.where(norm > 1e-6, pose[:, 3:] / norm.clamp_min(1e-6), identity)
    return (pose - pose.new_tensor(cfg.offset)) / pose.new_tensor(cfg.scale)


def hand_pose_b(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    """Return the commanded body's pose in the robot base frame.

    Returns:
        Tensor of shape (num_envs, 7): position [m], then orientation quaternion [xyzw].
    """
    command = env.command_manager.get_term(command_name)
    data = command.robot.data
    position, orientation = math_utils.subtract_frame_transforms(
        data.root_pos_w.torch,
        data.root_quat_w.torch,
        data.body_pos_w.torch[:, command.body_idx],
        data.body_quat_w.torch[:, command.body_idx],
    )
    return torch.cat((position, orientation), dim=-1)


@configclass
class AgentObservationsCfg(ObservationGroupCfg):
    """Named task state for the agent; the policy's observation group is unchanged."""

    hand_pose = ObservationTermCfg(func=hand_pose_b, params={"command_name": "ee_pose"})
    target_pose = ObservationTermCfg(func=mdp.generated_commands, params={"command_name": "ee_pose"})
    joint_pos = ObservationTermCfg(func=mdp.joint_pos)

    def __post_init__(self) -> None:
        self.concatenate_terms = False
