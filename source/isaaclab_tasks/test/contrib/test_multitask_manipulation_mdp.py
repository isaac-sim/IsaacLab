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
from isaaclab_tasks.contrib.multitask_manipulation.selection_utils import SceneEntitySelectionCfg


def test_cabinet_frame_offsets_and_aligned_grasp() -> None:
    handle_offset = (0.5, -0.5, -0.5, 0.5)
    handle_rot = math_utils.matrix_from_quat(torch.tensor(handle_offset))
    # Align TCP z with handle -x, and TCP x with handle -y.
    tcp_x, tcp_z = -handle_rot[:, 1], -handle_rot[:, 0]
    hand_quat = math_utils.quat_from_matrix(torch.stack((tcp_x, torch.linalg.cross(tcp_z, tcp_x), tcp_z), dim=1))
    robot_poses = torch.zeros(1, 3, 7)
    robot_poses[..., 6] = 1.0
    robot_poses[0, 0, 3:] = hand_quat
    cabinet_poses = torch.tensor([[[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]]])
    env = SimpleNamespace(scene={})
    robot_cfg = SceneEntitySelectionCfg("robot", body_ids=[0, 1, 2])
    cabinet_cfg = SceneEntitySelectionCfg("cabinet", body_ids=[0])
    for cfg, poses in ((robot_cfg, robot_poses), (cabinet_cfg, cabinet_poses)):
        env.scene[cfg.name] = SimpleNamespace(data=SimpleNamespace(body_link_pose_w=SimpleNamespace(torch=poses)))
        cfg.env_ids = torch.tensor([0])
        cfg.instance_ids = torch.tensor([0])

    _, pos_w, quat_w = offset_body_pose(env, robot_cfg, (0.0, 0.0, 0.1034))
    torch.testing.assert_close(quat_w[0], hand_quat)
    torch.testing.assert_close(pos_w[0], math_utils.quat_apply(hand_quat, torch.tensor([0.0, 0.0, 0.1034])))
    _, _, quat_w = offset_body_pose(env, robot_cfg, (0.0, 0.0, 0.0), handle_offset)
    torch.testing.assert_close(quat_w[0], math_utils.quat_mul(hand_quat, torch.tensor(handle_offset)))
    torch.testing.assert_close(mdp.cabinet_align_ee_handle(env, robot_cfg, cabinet_cfg), torch.ones(1))
