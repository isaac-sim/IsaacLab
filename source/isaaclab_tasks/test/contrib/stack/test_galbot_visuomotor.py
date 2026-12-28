# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import pytest

from isaaclab_tasks.contrib.stack.config.galbot import stack_rmp_rel_env_cfg, stack_visuomotor_env_cfg


def test_joint_policy_migration(monkeypatch: pytest.MonkeyPatch) -> None:
    """Old imports still load the joint policy and explicit XR users get migration guidance."""
    with pytest.warns(DeprecationWarning, match="stack_visuomotor_env_cfg"):
        legacy = stack_rmp_rel_env_cfg.GalbotLeftArmJointPositionCubeStackVisuomotorEnvCfg
    assert legacy is stack_visuomotor_env_cfg.GalbotLeftArmJointPositionCubeStackVisuomotorEnvCfg
    monkeypatch.setenv("USE_RELATIVE_MODE", "False")
    with pytest.warns(FutureWarning, match="joint positions"):
        cfg = legacy()
    assert cfg.isaac_teleop is None
    assert not cfg.teleop_devices.devices
