# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from isaaclab_newton.physics import NewtonCfg

from isaaclab.test.utils import launch_test_simulation

launch_test_simulation(cfg=NewtonCfg())

import pytest

import isaaclab_tasks  # noqa: F401

# Local imports should be imported last
from env_test_utils import _check_random_actions, setup_environment  # isort: skip

pytestmark = [pytest.mark.isaacsim_ci, pytest.mark.kitless]


@pytest.mark.parametrize("num_envs, device", [(2, "cuda"), (1, "cuda")])
@pytest.mark.parametrize(
    "task_name",
    setup_environment(
        multi_agent=True,
        physics_preset_name="newton_mjwarp",
        tier="core",
        exclude_task_names=("Isaac-Shadow-Handover-Direct",),
    ),
)
def test_environments(task_name, num_envs, device):
    """Run all Newton multi-agent environments with random actions and check that they return valid signals."""
    _check_random_actions(task_name, device, num_envs, multi_agent=True, physics_preset_name="newton_mjwarp")
