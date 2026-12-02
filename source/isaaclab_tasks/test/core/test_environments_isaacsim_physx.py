# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from isaaclab.test.utils import launch_test_simulation

launch_test_simulation(enable_cameras=True)

import pytest

import isaaclab_tasks  # noqa: F401

# Local imports should be imported last
from env_test_utils import SINGLE_ENVIRONMENT_TASKS, _check_random_actions, setup_environment, split_family_sample  # isort: skip

# Full sweep: runs after merge; PRs run a representative subset.
pytestmark = pytest.mark.postmerge


_COVERED_TASKS = [
    "Isaac-Velocity-Rough-AnymalD",  # Already covered by test_environment_determinism.py
]

_ENVIRONMENT_TASKS = setup_environment(
    multi_agent=False,
    physics_preset_name="isaacsim_physx",
    tier="core",
    exclude_task_names=_COVERED_TASKS,
)


# Merge steps one task per variant family; the full matrix runs nightly.
@pytest.mark.parametrize("task_name", split_family_sample(_ENVIRONMENT_TASKS))
@pytest.mark.isaacsim_ci
def test_environments_isaacsim_physx(task_name):
    _check_random_actions(task_name, "cuda", 2, physics_preset_name="isaacsim_physx")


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
@pytest.mark.isaacsim_ci
def test_single_environment_isaacsim_physx(task_name):
    _check_random_actions(task_name, "cuda", 1, physics_preset_name="isaacsim_physx")
