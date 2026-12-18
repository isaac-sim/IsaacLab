# Copyright (c) 2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

from isaaclab_mimic.envs.galbot_left_stack_ik_mimic_env_cfg import IKGalbotLeftArmGripperCubeStackAbsMimicEnvCfg


def test_absolute_galbot_records_on_relative_task() -> None:
    """The seven-value teleop command cannot drive an eight-value absolute action."""
    cfg = IKGalbotLeftArmGripperCubeStackAbsMimicEnvCfg()
    assert cfg.teleop_devices is None
    assert cfg.recording_task == "Isaac-Stack-Cube-Galbot-Left-Arm-Gripper-IK-Rel-Mimic-v0"
