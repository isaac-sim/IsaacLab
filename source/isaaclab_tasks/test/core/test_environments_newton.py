# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Smoke tests for core environments using the Newton MJWarp runtime."""

import pytest

import isaaclab_tasks  # noqa: F401

# Local imports should be imported last
from env_test_utils import SINGLE_ENVIRONMENT_TASKS, _check_random_actions, setup_environment, split_family_sample  # isort: skip

# Full sweep: runs after merge; PRs run a representative subset.
pytestmark = pytest.mark.postmerge


_COVERED_TASKS = [
    "Isaac-Cartpole",  # Already covered by test_environments_pr_smoke.py
]

_ENVIRONMENT_TASKS = setup_environment(
    multi_agent=False,
    physics_preset_name="newton_mjwarp",
    tier="core",
    exclude_task_names=_COVERED_TASKS,
)


# Merge steps one task per variant family and environment class, so every Direct environment implementation
# is stepped before merge on this (kitless) backend; the full matrix runs nightly.
@pytest.mark.parametrize("task_name", split_family_sample(_ENVIRONMENT_TASKS, distinct_env_classes=True))
def test_environments_newton(task_name):
    _check_random_actions(task_name, "cuda", 2, physics_preset_name="newton_mjwarp")


# The num_envs=1 path is covered per PR by Isaac-Cartpole-Direct in test_environments_pr_smoke.py.
@pytest.mark.nightly
@pytest.mark.parametrize("task_name", [task for task in _ENVIRONMENT_TASKS if task in SINGLE_ENVIRONMENT_TASKS])
def test_single_environment_newton(task_name):
    _check_random_actions(task_name, "cuda", 1, physics_preset_name="newton_mjwarp")
