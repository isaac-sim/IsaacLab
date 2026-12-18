# Copyright (c) 2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from isaaclab.envs.mdp.actions.task_space_actions import DifferentialInverseKinematicsAction
from isaaclab.utils.math import axis_angle_from_quat, quat_from_matrix

from isaaclab_mimic.envs.galbot_left_stack_ik_mimic_env_cfg import (
    IKGalbotLeftArmGripperCubeStackAbsMimicEnvCfg,
    IKGalbotLeftArmGripperCubeStackRelMimicEnvCfg,
)
from isaaclab_mimic.envs.galbot_stack_ik_rel_mimic_env import IKGalbotCubeStackRelMimicEnv
from isaaclab_mimic.envs.galbot_suction_stack_ik_mimic_env_cfg import (
    IKGalbotRightArmSuctionCubeStackAbsMimicEnvCfg,
)


def test_absolute_galbot_records_on_relative_task() -> None:
    """The seven-value teleop command cannot drive an eight-value absolute action."""
    left = IKGalbotLeftArmGripperCubeStackAbsMimicEnvCfg()
    assert left.teleop_devices is None
    assert left.recording_task == "Isaac-Stack-Cube-Galbot-Left-Arm-Gripper-IK-Rel-Mimic-v0"

    right = IKGalbotRightArmSuctionCubeStackAbsMimicEnvCfg()
    assert right.teleop_devices is None
    assert right.recording_task == "IsaacContrib-Stack-Cube-Galbot-Right-Arm-Suction-IK-Rel-Mimic"


@pytest.mark.parametrize("device", ["cpu", *(["cuda:0"] if torch.cuda.is_available() else [])])
def test_galbot_annotation_uses_bounded_wrist_command(device: str) -> None:
    """Annotation matches arm.compute_command() for tuple scales/offsets and rotation clipping."""
    env = object.__new__(IKGalbotCubeStackRelMimicEnv)
    env.cfg = IKGalbotLeftArmGripperCubeStackRelMimicEnvCfg()
    env.cfg.actions.arm_action.scale = (0.5, 0.5, 0.5, 1.0, 1.0, 1.0)
    env.cfg.actions.arm_action.offset = (0.0, -0.005, 0.0, 0.0, 0.0, 0.0)
    env.cfg.actions.arm_action.clip = {"pos_.*": (-0.05, 0.05), "rot_.*": (-0.12, 0.12)}
    robot = Mock(num_joints=7, is_fixed_base=True, num_base_dofs=0)
    robot.find_joints.return_value = (list(range(7)), env.cfg.actions.arm_action.joint_names)
    robot.find_bodies.return_value = ([1], [env.cfg.actions.arm_action.body_name])
    scene = SimpleNamespace(num_envs=1, device=device, scene={"robot": robot}, sim=Mock())
    arm = DifferentialInverseKinematicsAction(env.cfg.actions.arm_action, scene)
    env.action_manager = Mock()
    env.action_manager.get_term.return_value = arm
    env.obs_buf = {
        "policy": {
            "eef_pos": torch.tensor([[0.4, 0.0, 0.2]], device=device),
            "eef_quat": torch.tensor([[0.0, 0.0, 0.0, 1.0]], device=device),
        }
    }

    for rot_in, expected_rot in ((0.05, 0.05), (0.30, 0.12), (-0.30, -0.12)):
        raw = torch.tensor([[0.20, -0.01, 0.0, 0.0, 0.0, rot_in, 1.0]], device=device)
        (target,) = env.action_to_target_eef_pose(raw).values()
        torch.testing.assert_close(target[:, :3, 3], torch.tensor([[0.45, -0.01, 0.2]], device=device))
        torch.testing.assert_close(
            axis_angle_from_quat(quat_from_matrix(target[:, :3, :3])),
            torch.tensor([[0.0, 0.0, expected_rot]], device=device),
        )
