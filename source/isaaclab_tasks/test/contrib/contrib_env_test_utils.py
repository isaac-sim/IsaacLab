# Copyright (c) 2022-2027, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Shared parametrization for the contributed-environment smoke tests.

Contributed environments are intentionally sampled once per task package and robot directory.
Additional variants in the same family do not add smoke tests.
"""

from collections import defaultdict

import gymnasium as gym
import pytest

# Local imports should be imported last
from env_test_utils import setup_environment  # isort: skip

_SKIPPED_TASKS = {
    "IsaacContrib-AutoMate-Assembly-Direct": "Requires CUDA support outside the standard environment test runner.",
    "IsaacContrib-AutoMate-Disassembly-Direct": "Requires CUDA support outside the standard environment test runner.",
    "IsaacContrib-Cartpole-Lidar": "Requires OVRTX tiled lidar and CUDA.",
    "IsaacContrib-Cartpole-Lidar-Direct": "Requires OVRTX tiled lidar and CUDA.",
}
_SKIPPED_TASK_SUBSTRINGS = {
    "Skillgen": "Requires cuRobo-specific coverage.",
}
_COVERED_TASKS = [
    "IsaacContrib-Lift-Cube-Franka",  # Already covered by test_environment_determinism.py
]
_COVERED_TASK_PREFIXES = (
    # The VLA assets are downloaded from Hugging Face; the reset and task bindings have native coverage.
    "IsaacContrib-VLA-",
)


def _skip_reason(task_name: str) -> str | None:
    """Return the documented reason for skipping a contributed environment."""
    if task_name in _SKIPPED_TASKS:
        return _SKIPPED_TASKS[task_name]
    return next((reason for substring, reason in _SKIPPED_TASK_SUBSTRINGS.items() if substring in task_name), None)


def _variant_family(task_name: str) -> tuple[str, str]:
    """Return the task package and robot directory an environment's configuration is defined in.

    Contributed tasks keep per-robot configurations under ``<task package>/config/<robot>/``; a task without
    that layout is its own robot. Preserve nested robot directories, such as OpenArm's unimanual and
    bimanual configurations.
    """
    entry_point = gym.spec(task_name).kwargs["env_cfg_entry_point"]
    module = entry_point.partition(":")[0] if isinstance(entry_point, str) else entry_point.__module__
    parts = module.split(".")
    if "config" not in parts[:-1]:
        return ".".join(parts[:-1]), ""
    config_index = parts.index("config")
    robot = ".".join(parts[config_index + 1 : -1])
    return ".".join(parts[:config_index]), robot


def contrib_environment_params() -> list:
    """Return exactly one environment per task package and robot directory.

    Prefer runnable rough-terrain variants, which also exercise the height scanner, then the shortest task ID.
    Keep one entry for all-skipped families so their skip reason stays visible.
    """
    tasks_by_family: dict[tuple[str, str], list[str]] = defaultdict(list)
    task_marks = {}
    covered = [*_COVERED_TASKS, *(name for name in gym.registry if name.startswith(_COVERED_TASK_PREFIXES))]
    for task_param in setup_environment(multi_agent=False, tier="contrib", exclude_task_names=covered):
        task_name = getattr(task_param, "values", (task_param,))[0]
        task_marks[task_name] = getattr(task_param, "marks", ())
        tasks_by_family[_variant_family(task_name)].append(task_name)

    params = []
    for (package, _), task_names in sorted(tasks_by_family.items()):
        task_name = min(
            task_names, key=lambda name: (_skip_reason(name) is not None, "-Rough-" not in name, len(name), name)
        )
        marks = task_marks[task_name]
        if package == "isaaclab_tasks.contrib.mpm":
            from newton.solvers import experimental

            if not hasattr(getattr(experimental, "mpm_activity", None), "ParticleStreamingCached"):
                marks = (*marks, pytest.mark.skip(reason="MPM tasks require Newton's streaming tile cache."))
        if (skip_reason := _skip_reason(task_name)) is not None:
            marks = (*marks, pytest.mark.skip(reason=skip_reason))
        params.append(pytest.param(task_name, id=task_name, marks=marks))
    return params


def num_envs(task_name: str) -> int:
    """Return how many environments the smoke test steps for a task."""
    if task_name == "IsaacContrib-NIST-Franka":
        return 64
    if task_name in ("IsaacContrib-Franka-Pour", "IsaacContrib-G1-Terrain"):
        return 1
    return 3 if task_name == "IsaacContrib-Multitask-Manipulation" else 2
