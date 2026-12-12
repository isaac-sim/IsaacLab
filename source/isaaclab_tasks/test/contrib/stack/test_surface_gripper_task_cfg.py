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
def test_surface_gripper_tasks_run_on_newton(task_name: str) -> None:
    """Surface-gripper tasks select Newton, the only backend that implements surface grippers."""
    env_cfg = resolve_presets(load_cfg_from_registry(task_name, "env_cfg_entry_point"))

    assert isinstance(env_cfg.sim.physics, NewtonCfg)
    validate(env_cfg)
