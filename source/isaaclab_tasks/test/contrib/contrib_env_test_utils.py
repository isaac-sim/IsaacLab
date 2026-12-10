# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Shared parametrization for the contributed-environment smoke tests.

The smoke tests are split by the runtime each environment needs, so a test process only starts what its
environments use: ``kitless`` environments run without Isaac Sim, ``kit`` environments need Isaac Sim for
PhysX but no renderer, and ``kit_cameras`` environments also need the RTX renderer, the expensive part of
starting Isaac Sim. The runtime comes from the requirements ``launch_simulation`` checks to decide
whether to start Isaac Sim, so a new environment lands in the right file
without being listed anywhere.

Contributed environments are intentionally sampled once per task package, robot directory, and runtime.
Additional variants in the same family do not add smoke tests.
"""

from collections import defaultdict
from typing import Literal

import gymnasium as gym
import pytest
from isaaclab_visualizers.newton import NewtonGLBackendCfg

from isaaclab.app import validate_launch

from isaaclab_tasks.utils.parse_cfg import parse_env_cfg

# Local imports should be imported last
from env_test_utils import setup_environment  # isort: skip

Runtime = Literal["kitless", "kit", "kit_cameras"]

_SKIPPED_TASKS = {
    "IsaacContrib-AutoMate-Assembly-Direct": "Requires CUDA support outside the standard environment test runner.",
    "IsaacContrib-AutoMate-Disassembly-Direct": "Requires CUDA support outside the standard environment test runner.",
    "IsaacContrib-Cartpole-Lidar": "Requires OVRTX tiled lidar and CUDA.",
    "IsaacContrib-Cartpole-Lidar-Direct": "Requires OVRTX tiled lidar and CUDA.",
    "IsaacContrib-Stack-Cube-Galbot-Left-Arm-Gripper-Visuomotor": "Uses RMPFlow; lula ships only with Isaac Sim.",
}
_SKIPPED_TASK_SUBSTRINGS = {
    "RmpFlow": "Uses SingleArticulation, which requires an update.",
    "Skillgen": "Requires cuRobo-specific coverage.",
    "Suction": "Requires CPU simulation.",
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


def _task_launch(task_name: str) -> tuple[Runtime, bool]:
    """Return the runtime and whether Omniverse runtime libraries are used by ``task_name``."""
    args = {}
    configs, kit_sources = validate_launch(parse_env_cfg(task_name), args)
    uses_ov = any(
        type(node).__module__.startswith("isaaclab_ov.")
        or (isinstance(node, NewtonGLBackendCfg) and node.initial_renderer == "rtx")
        for node in configs
    )
    if not kit_sources:
        return "kitless", uses_ov
    return ("kit_cameras" if args["enable_cameras"] else "kit"), uses_ov


def task_runtime(task_name: str) -> Runtime:
    """Return the runtime an environment's default configuration launches with."""
    return _task_launch(task_name)[0]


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


def contrib_environment_params(runtime: Runtime) -> list:
    """Return exactly one environment per task package and robot directory for ``runtime``.

    Prefer runnable rough-terrain variants, which also exercise the height scanner, then the shortest task ID.
    Keep one entry for all-skipped families so their skip reason stays visible.
    """
    tasks_by_family: dict[tuple[str, str, Runtime], list[str]] = defaultdict(list)
    task_marks = {}
    task_uses_ov = {}
    covered = [*_COVERED_TASKS, *(name for name in gym.registry if name.startswith(_COVERED_TASK_PREFIXES))]
    for task_param in setup_environment(multi_agent=False, tier="contrib", exclude_task_names=covered):
        task_name = getattr(task_param, "values", (task_param,))[0]
        task_marks[task_name] = getattr(task_param, "marks", ())
        family_runtime, uses_ov = _task_launch(task_name)
        task_uses_ov[task_name] = uses_ov
        tasks_by_family[(*_variant_family(task_name), family_runtime)].append(task_name)

    params = []
    for (_, _, family_runtime), task_names in sorted(tasks_by_family.items()):
        if family_runtime != runtime:
            continue
        task_name = min(
            task_names, key=lambda name: (_skip_reason(name) is not None, "-Rough-" not in name, len(name), name)
        )
        marks = task_marks[task_name]
        if task_uses_ov[task_name]:
            marks = (*marks, pytest.mark.ov)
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
