# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Frame offsets used by the heterogeneous multitask manipulation MDP terms."""

from types import SimpleNamespace

import torch

from isaaclab.utils import math as math_utils

from isaaclab_tasks.contrib.multitask_manipulation import mdp
from isaaclab_tasks.contrib.multitask_manipulation.mdp.utils import offset_body_pose

HANDLE_OFFSET_QUAT = (0.5, -0.5, -0.5, 0.5)
"""Drawer handle offset rotation in ``(x, y, z, w)``, as authored in the cabinet task terms."""


def _asset(body_poses: torch.Tensor) -> SimpleNamespace:
    """Articulation stub exposing body link poses of shape ``(num_envs, num_bodies, 7)``."""
    return SimpleNamespace(data=SimpleNamespace(body_link_pose_w=SimpleNamespace(torch=body_poses)))


def _selection(name: str, num_bodies: int) -> SimpleNamespace:
    """Single-environment selection stub that selects every body of the asset."""
    return SimpleNamespace(
        name=name,
        body_ids=list(range(num_bodies)),
        joint_ids=[],
        env_ids=torch.tensor([0]),
        instance_ids=torch.tensor([0]),
        scatter_to_envs=lambda values: values,
    )


def _pose(quat: torch.Tensor) -> torch.Tensor:
    """Pose ``(x, y, z, qx, qy, qz, qw)`` at the origin with the given ``(x, y, z, w)`` orientation."""
    return torch.cat((torch.zeros(3), quat))


def test_offset_body_pose_treats_offset_quat_as_xyzw() -> None:
    """The offset rotation is composed in ``(x, y, z, w)``; an identity offset keeps the body orientation."""
    body_quat = math_utils.quat_from_euler_xyz(torch.tensor([0.3]), torch.tensor([-0.2]), torch.tensor([1.1]))[0]
    env = SimpleNamespace(scene={"robot": _asset(_pose(body_quat).view(1, 1, 7))})
    robot_cfg = _selection("robot", 1)

    _, pos_w, quat_w = offset_body_pose(env, robot_cfg, (0.0, 0.0, 0.1))
    torch.testing.assert_close(quat_w[0], body_quat)
    torch.testing.assert_close(pos_w[0], math_utils.quat_apply(body_quat, torch.tensor([0.0, 0.0, 0.1])))

    _, _, quat_w = offset_body_pose(env, robot_cfg, (0.0, 0.0, 0.0), HANDLE_OFFSET_QUAT)
    expected = math_utils.quat_mul(body_quat, torch.tensor(HANDLE_OFFSET_QUAT))
    torch.testing.assert_close(quat_w[0], expected)


def test_cabinet_align_ee_handle_rewards_aligned_grasp() -> None:
    """A TCP whose z axis is the handle's -x axis and whose x axis is the handle's -y axis earns the full reward."""
    handle_rot = math_utils.matrix_from_quat(torch.tensor(HANDLE_OFFSET_QUAT))
    tcp_x, tcp_z = -handle_rot[:, 1], -handle_rot[:, 0]
    tcp_rot = torch.stack((tcp_x, torch.linalg.cross(tcp_z, tcp_x), tcp_z), dim=1)
    hand_quat = math_utils.quat_from_matrix(tcp_rot)
    identity = torch.tensor([0.0, 0.0, 0.0, 1.0])

    robot_poses = torch.stack((_pose(hand_quat), _pose(identity), _pose(identity))).unsqueeze(0)
    cabinet_poses = _pose(identity).view(1, 1, 7)
    env = SimpleNamespace(scene={"robot": _asset(robot_poses), "cabinet": _asset(cabinet_poses)})

    reward = mdp.cabinet_align_ee_handle(env, _selection("robot", 3), _selection("cabinet", 1))
    torch.testing.assert_close(reward, torch.ones(1))
