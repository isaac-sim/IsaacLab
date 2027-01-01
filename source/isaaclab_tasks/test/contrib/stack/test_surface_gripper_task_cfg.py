# Copyright (c) 2026-2027, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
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
