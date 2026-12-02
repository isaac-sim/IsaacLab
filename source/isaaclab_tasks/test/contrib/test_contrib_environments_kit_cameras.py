# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Smoke tests for contributed environments that render with Isaac Sim's RTX renderer."""

import sys

# Import pinocchio before the Kit launcher so Isaac Lab's dependency wins over Isaac Sim's bundled copy.
if sys.platform != "win32":
    import pinocchio  # noqa: F401

from isaaclab.test.utils import launch_test_simulation

launch_test_simulation(enable_cameras=True)

import pytest

import isaaclab_tasks  # noqa: F401

# Local imports should be imported last
from contrib_env_test_utils import contrib_environment_params, num_envs  # isort: skip
from env_test_utils import _check_random_actions  # isort: skip


# Contributed environments are not core contracts: their smoke tests run nightly.
pytestmark = pytest.mark.nightly


@pytest.mark.parametrize("task_name", contrib_environment_params("kit_cameras"))
def test_contrib_environments_kit_cameras(task_name):
    _check_random_actions(task_name, "cuda", num_envs(task_name))
