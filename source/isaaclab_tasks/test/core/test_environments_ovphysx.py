# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Smoke tests for core environments using the optional OvPhysX runtime."""

import pytest

# OvPhysX runs kitless and its runtime wheel is optional. CI jobs that exercise
# this backend install the wheel explicitly.
pytest.importorskip("ovphysx.types", reason="ovphysx wheel not installed")

import isaaclab_tasks  # noqa: E402, F401

# Local imports should be imported last
from env_test_utils import SINGLE_ENVIRONMENT_TASKS, _check_random_actions, setup_environment, split_family_sample  # isort: skip

# Full sweep: runs after merge; PRs run a representative subset.
pytestmark = [pytest.mark.ov, pytest.mark.postmerge]


# Keep this physics smoke suite renderer-free. Matching state tasks cover the dynamics,
# while the dedicated kitless rendering tests cover the camera pipelines.
_COVERED_TASKS = [
    "Isaac-Cartpole",  # Already covered by test_environments_ovphysx_pr_smoke.py
    "Isaac-Cartpole-Camera",
    "Isaac-Cartpole-Camera-Direct",
    "Isaac-Lift-KukaAllegro-Camera",
    "Isaac-Reorient-Cube-Shadow-Camera",
    "Isaac-Reorient-Cube-Shadow-Camera-Direct",
    "Isaac-Reorient-KukaAllegro-Camera",
]

_ENVIRONMENT_TASKS = setup_environment(
    multi_agent=False,
    physics_preset_name="ovphysx",
    tier="core",
    exclude_task_names=_COVERED_TASKS,
)


# Merge steps one task per variant family; the full matrix runs nightly.
@pytest.mark.parametrize("task_name", split_family_sample(_ENVIRONMENT_TASKS))
def test_environments_ovphysx(task_name):
    _check_random_actions(task_name, "cuda", 2, physics_preset_name="ovphysx")


# Merge steps the num_envs=1 path on this backend with Isaac-Cartpole (the PR smoke covers it on Newton only);
# the other single-environment tasks run nightly.
@pytest.mark.parametrize(
    "task_name",
    [
        "Isaac-Cartpole",
        *(
            pytest.param(task, marks=pytest.mark.nightly)
            for task in _ENVIRONMENT_TASKS
            if task in SINGLE_ENVIRONMENT_TASKS and task != "Isaac-Cartpole"
        ),
    ],
)
def test_single_environment_ovphysx(task_name):
    _check_random_actions(task_name, "cuda", 1, physics_preset_name="ovphysx")
