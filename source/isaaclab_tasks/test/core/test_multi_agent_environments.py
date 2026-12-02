# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Smoke tests for the multi-agent environments.

Every multi-agent task defaults to Newton, so these run without Isaac Sim. ``Isaac-Pendulum-MARL-Direct`` with two
environments is covered per PR by ``test_environments_pr_smoke.py``.
"""

import pytest

import isaaclab_tasks  # noqa: F401

# Local imports should be imported last
from env_test_utils import _check_random_actions, setup_environment  # isort: skip

_TASKS = setup_environment(multi_agent=True, tier="core")


@pytest.mark.parametrize("task_name", [task for task in _TASKS if task != "Isaac-Pendulum-MARL-Direct"])
def test_environments(task_name):
    """Run the multi-agent environments with random actions and check that they return valid signals."""
    _check_random_actions(task_name, "cuda", 2, multi_agent=True)


@pytest.mark.nightly
@pytest.mark.parametrize("task_name", _TASKS)
def test_single_environment(task_name):
    _check_random_actions(task_name, "cuda", 1, multi_agent=True)
