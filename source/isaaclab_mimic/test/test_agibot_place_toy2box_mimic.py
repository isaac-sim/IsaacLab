# Copyright (c) 2024-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from isaaclab.envs.mdp.actions.task_space_actions import DifferentialInverseKinematicsAction
from isaaclab.utils.math import axis_angle_from_quat, quat_from_matrix

from isaaclab_mimic.envs.agibot_place_toy2box_ik_rel_mimic_env import IKAgibotPlaceToy2BoxMimicEnv
from isaaclab_mimic.envs.agibot_place_toy2box_ik_rel_mimic_env_cfg import IKAgibotPlaceToy2BoxMimicEnvCfg


def _action_manager(cfg, num_envs):
    robot = Mock(num_joints=7, is_fixed_base=True, num_base_dofs=0)
    robot.find_joints.return_value = (list(range(7)), cfg.actions.arm_action.joint_names)
    robot.find_bodies.return_value = ([1], [cfg.actions.arm_action.body_name])
    scene = SimpleNamespace(num_envs=num_envs, device="cpu", scene={"robot": robot}, sim=Mock())
    arm = DifferentialInverseKinematicsAction(cfg.actions.arm_action, scene)
    return Mock(get_term=Mock(return_value=arm))


@pytest.mark.parametrize(
    ("target_z", "gripper", "expected_z"),
    [
        (0.38, -1.0, 0.38),  # Grasp below the box.
        (0.64, -1.0, 0.69),  # Carry the truck above the rim.
        (0.49, 1.0, 0.51),  # Open gripper on approach.
        (0.69, -1.0, 0.715),  # Taper the lift above the rim.
        (0.74, 1.0, 0.74),  # Release above the box.
    ],
)
def test_truck_clearance(target_z: float, gripper: float, expected_z: float) -> None:
    """Raise the wrist near the selected box rim while preserving the grasp and release targets."""
    env = object.__new__(IKAgibotPlaceToy2BoxMimicEnv)
    env.cfg = IKAgibotPlaceToy2BoxMimicEnvCfg()
    env.action_manager = _action_manager(env.cfg, 2)
    env.obs_buf = {
        "policy": {
            "eef_pos": torch.zeros(2, 3),
            "eef_quat": torch.tensor([[0.0, 0.0, 0.0, 1.0]]).repeat(2, 1),
            "box_positions": torch.tensor([[0.0, 0.0, 0.0], [0.9, 0.0, 0.5]]),
        }
    }
    target = torch.eye(4)
    target[:3, 3] = torch.tensor([0.8, 0.1, target_z])
    action = env.target_eef_pose_to_action({"agibot": target}, {"agibot": torch.tensor([gripper])}, env_id=1)
    torch.testing.assert_close(action, torch.tensor([0.8, 0.1, expected_z, 0.0, 0.0, 0.0, gripper]))
    assert target[2, 3] == target_z


def test_annotation_uses_bounded_wrist_command() -> None:
    """A recorded action can exceed both the translation and rotation limits of the wrist."""
    env = object.__new__(IKAgibotPlaceToy2BoxMimicEnv)
    env.cfg = IKAgibotPlaceToy2BoxMimicEnvCfg()
    env.cfg.actions.arm_action.scale = 0.5
    env.cfg.actions.arm_action.offset = (0.0, -0.005, 0.0, 0.0, 0.0, 0.0)
    env.action_manager = _action_manager(env.cfg, 1)
    env.obs_buf = {
        "policy": {"eef_pos": torch.tensor([[0.4, 0.0, 0.2]]), "eef_quat": torch.tensor([[0.0, 0.0, 0.0, 1.0]])}
    }
    raw = torch.tensor([[0.08, -0.01, 0.0, 0.0, 0.0, -0.4, 1.0]])

    (target,) = env.action_to_target_eef_pose(raw).values()

    torch.testing.assert_close(target[:, :3, 3], torch.tensor([[0.425, -0.01, 0.2]]))
    torch.testing.assert_close(
        axis_angle_from_quat(quat_from_matrix(target[:, :3, :3])), torch.tensor([[0.0, 0.0, -0.12]])
    )
