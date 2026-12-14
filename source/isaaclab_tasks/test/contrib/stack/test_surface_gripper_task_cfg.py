# Copyright (c) 2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import pytest
from isaaclab_newton.physics import NewtonCfg

from isaaclab.utils import validate

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import resolve_presets
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry

_SURFACE_GRIPPER_TASKS = [
    "IsaacContrib-Stack-Cube-Galbot-Right-Arm-Suction-RmpFlow",
    "IsaacContrib-Stack-Cube-UR10-Long-Suction-IK-Rel",
    "IsaacContrib-Stack-Cube-UR10-Short-Suction-IK-Rel",
]


@pytest.mark.parametrize("task_name", _SURFACE_GRIPPER_TASKS)
def test_surface_gripper_tasks_default_to_cpu(task_name: str) -> None:
    """Surface-gripper tasks select their only supported simulation device and reject a GPU override."""
    env_cfg = load_cfg_from_registry(task_name, "env_cfg_entry_point")

    assert env_cfg.sim.device == "cpu"
    validate(env_cfg)

    env_cfg.sim.device = "cuda:0"
    with pytest.raises(ValueError, match="only supported on the CPU simulation device"):
        validate(env_cfg)


@pytest.mark.parametrize("selected", [(), ("physx",)], ids=["default", "physx"])
def test_galbot_rmpflow_suction_task_enables_ccd(selected: tuple[str, ...]) -> None:
    """CCD is set in each option of the preset the parent uses, not on the preset itself."""
    env_cfg = load_cfg_from_registry("IsaacContrib-Stack-Cube-Galbot-Right-Arm-Suction-RmpFlow", "env_cfg_entry_point")
    env_cfg = resolve_presets(env_cfg, selected=selected)

    assert env_cfg.sim.physics.enable_ccd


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
