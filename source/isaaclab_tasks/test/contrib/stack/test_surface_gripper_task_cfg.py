# Copyright (c) 2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import pytest
from isaaclab_newton.physics import NewtonCfg

from isaaclab.utils import validate

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry

_NEWTON_SURFACE_GRIPPER_TASKS = [
    "IsaacContrib-Stack-Cube-UR10-Long-Suction-IK-Rel",
    "IsaacContrib-Stack-Cube-UR10-Short-Suction-IK-Rel",
]


@pytest.mark.parametrize("task_name", _NEWTON_SURFACE_GRIPPER_TASKS)
def test_ur10_suction_tasks_select_newton_and_accept_gpu(task_name: str) -> None:
    """The UR10 suction tasks select Newton physics for the surface gripper and accept a GPU simulation device."""
    env_cfg = load_cfg_from_registry(task_name, "env_cfg_entry_point")

    assert isinstance(env_cfg.sim.physics, NewtonCfg)
    assert env_cfg.scene.surface_gripper.target_prim_path == "{ENV_REGEX_NS}/Cube_.*"
    env_cfg.sim.device = "cuda:0"
    validate(env_cfg)


def test_galbot_suction_controls_use_the_right_arm_and_cup_frame() -> None:
    """The IK command, suction and end-effector observations must use the same arm."""
    cfg = load_cfg_from_registry("IsaacContrib-Stack-Cube-Galbot-Right-Arm-Suction-IK-Rel", "env_cfg_entry_point")
    assert isinstance(cfg.sim.physics, NewtonCfg)
    assert cfg.scene.robot.body_ordering is None
    assert cfg.scene.surface_gripper.target_prim_path == "{ENV_REGEX_NS}/Cube_.*"
    cfg.sim.device = "cuda:0"
    validate(cfg)
    arm = cfg.actions.arm_action
    assert arm.joint_names == ["right_arm_joint.*"]
    assert arm.body_name == "right_suction_cup_tcp_link"
    assert arm.controller.use_relative_mode
    assert arm.joint_limit_margin > 0
    assert cfg.scene.ee_frame.target_frames[0].prim_path.endswith("/" + arm.body_name)
    assert cfg.scene.surface_gripper.prim_path.endswith(f"/{arm.body_name}/SurfaceGripper")
    assert set(cfg.teleop_devices.devices) == {"keyboard", "spacemouse"}
