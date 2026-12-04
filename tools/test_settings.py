# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""
This file contains the settings for the tests.
"""

import ast
import os

ISAACLAB_PATH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
"""Path to the root directory of the Isaac Lab repository."""

DEFAULT_TIMEOUT = 1000
"""The default timeout for each test in seconds."""


PER_TEST_TIMEOUTS = {
    "test_articulation.py": 3000,
    "test_stage_in_memory.py": 1000,
    "test_imu.py": 1000,
    "test_environments_isaacsim_physx.py": 10000,
    "test_environments_newton.py": 10000,
    "test_environments_ovphysx.py": 10000,
    # Bound contrib hangs before the 120-minute CI job timeout so the orchestrator can collect diagnostics.
    "test_contrib_environments_kit.py": 1200,
    "test_contrib_environments_kit_cameras.py": 1200,
    "test_contrib_environments_kitless.py": 1200,
    "test_environment_determinism.py": 1000,  # This test runs through many the environments for 100 steps each
    "test_multi_agent_environments.py": 800,  # This test runs through multi-agent environments for 100 steps each
    "test_generate_dataset_franka_state.py": 3200,  # Annotation and generation each have a 1500 s subprocess cap
    "test_generate_dataset_franka_visuomotor.py": 1600,
    "test_generate_dataset_gr1t2_nutpour.py": 1600,
    "test_generate_dataset_gr1t2_pickplace.py": 1600,
    "test_generate_dataset_skillgen.py": 1600,
    "test_pink_ik.py": 1000,  # This test runs through all the pink IK environments through various motions
    "test_environments_training.py": (
        10000
    ),  # This test runs through training for several environments and compares thresholds
    "test_simulation_render_config.py": 1000,
    "test_operational_space.py": 1000,
    "test_non_headless_launch.py": 1000,  # This test launches the app in non-headless mode and starts simulation
    "test_standalone_scripts.py": 3600,  # Runs every supported standalone launch in the selected CI runtime group
    "test_action_state_recorder_term.py": 1000,
    "test_manager_based_rl_env_obs_spaces_task_integration.py": 1000,
    "test_visuotactile_sensor.py": 1000,
    "test_visuotactile_render.py": 1000,
    "test_outdated_sensor.py": 1000,
    "test_multi_tiled_camera.py": 1000,
    "test_multirotor.py": 1000,
    "test_shadow_hand_camera_presets.py": 5000,
    "test_surface_gripper.py": 3000,
    "test_contact_sensor.py": 2000,
}
"""A dictionary of tests and their timeouts in seconds.

Note: Any tests not listed here will use the default timeout.
"""

GIT_ASSET_STARTUP_TIMEOUT = 1000
"""Startup timeout for tests that may populate the external Git asset cache."""

PER_TEST_STARTUP_TIMEOUTS = {
    "test_environments_isaacsim_physx.py": GIT_ASSET_STARTUP_TIMEOUT,
    "test_environments_newton.py": GIT_ASSET_STARTUP_TIMEOUT,
    "test_environments_ovphysx.py": GIT_ASSET_STARTUP_TIMEOUT,
    "test_multi_agent_environments.py": GIT_ASSET_STARTUP_TIMEOUT,
    "test_usd_export.py": GIT_ASSET_STARTUP_TIMEOUT,  # the task round trips download task assets
}
"""Per-test startup timeouts for cold external asset downloads."""

PYTEST_WORKERS = {
    # Keep standalone launches concurrent within the CI job's existing slot budget.
    "test_standalone_scripts.py": 4,
    # Contributed-environment smoke tests: environment runs of several seconds to 2 min each. The camera file
    # stays whole: its workers would each start the RTX renderer, and one environment dominates it.
    "test_contrib_environments_kit.py": 2,
    "test_contrib_environments_kitless.py": 2,
}
"""Test files split across ``pytest-xdist`` workers, and how many.

Every worker starts its own process -- and its own Kit app and simulation, for files that launch one -- so
splitting only pays off for files whose tests take far longer than that startup. List a file here when it
is the long pole of its CI job. Each worker holds one of the job's ``TEST_JOBS`` slots; a file never gets
more workers than the job has slots.
"""

EXCLUSIVE_TESTS = [
    # Both assert wall-clock limits, which other files running at the same time would eat into.
    "test_kit_startup_performance.py",
    "test_robot_load_performance.py",
    # Kit's native extension loading and shutdown can deadlock when several apps run concurrently.
    "test_rmpflow_reset_stability.py",
]
"""Test files that run with no other test file alongside them, when a job runs several files at once."""

CUROBO_PLANNER_TESTS = [
    "test_curobo_planner_franka.py",
    "test_curobo_planner_cube_stack.py",
    "test_pink_ik.py",
]
"""Tests for the cuRobo motion planner and Pink IK controller.

These tests are skipped in the base image CI jobs and run in the dedicated
``test-curobo`` CI job which uses the cuRobo Docker image.
"""

CUROBO_TESTS = [
    *CUROBO_PLANNER_TESTS,
    "test_generate_dataset_skillgen.py",
]
"""A list of tests that require cuRobo installation.

These tests are skipped in the base image CI jobs and run separately in the
dedicated ``test-curobo`` CI job which uses the cuRobo Docker image.
"""

CONTRIB_ENVIRONMENT_TESTS = [
    "test_contrib_environments_kit.py",
    "test_contrib_environments_kit_cameras.py",
    "test_contrib_environments_kitless.py",
]
"""Contributed-environment smoke tests.

These tests are skipped in the package CI jobs and run in the dedicated
``test-contrib-environments`` CI job.
"""

QUARANTINED_TESTS: list[str] = [
    # Mimic dataset generation needs several Kit launches and minutes of GPU time.
    # Keep these integration tests available for manual runs while Mimic is being deprecated.
    "test_generate_dataset_franka_state.py",
    "test_generate_dataset_franka_visuomotor.py",
    "test_generate_dataset_gr1t2_nutpour.py",
    "test_generate_dataset_gr1t2_pickplace.py",
]
"""A list of tests quarantined due to known instability or excessive CI cost.

These tests are skipped in normal CI runs. When the ``test-quarantined``
CI job is enabled (gated by the ``RUN_QUARANTINED_TESTS`` repository
variable), they run in a dedicated job where failures do not block PR
merges. The job is currently disabled. Add test filenames here to
quarantine them from regular CI.
"""

TESTS_TO_SKIP = [
    # lab
    # lab_tasks
    "test_record_video.py",  # Failing
    # curobo / skillgen - require cuRobo installation; run via test-curobo and test-skillgen CI jobs
    *CUROBO_TESTS,
    # contributed environments - run via the test-contrib-environments CI job
    *CONTRIB_ENVIRONMENT_TESTS,
    # quarantined tests - run in dedicated CI job that does not block PR merges
    *QUARANTINED_TESTS,
    "test_environments_training.py",  # Long-running RL training test; runs in dedicated CI job
    # Exercises tools/conftest.py itself, including a hang that has to be waited out in real time.
    # Needs no Isaac Sim and is not worth the CI spend. To run it when changing the orchestrator:
    #   PYTHONPATH=tools:source/isaaclab pytest --noconftest \
    #     source/isaaclab/test/cli/test_test_orchestrator_result_handling.py
    "test_test_orchestrator_result_handling.py",
]
"""A list of tests to skip in CI (see conftest.py)."""

TEST_RL_ENVS = [
    # classic control
    "Isaac-Ant",
    "Isaac-Cartpole",
    # manipulation
    "Isaac-Lift-Franka",
    "Isaac-Open-Drawer-Franka",
    # dexterous manipulation
    "Isaac-Reorient-Cube-Allegro",
    # locomotion
    "Isaac-Velocity-Flat-UnitreeGo2",
    "Isaac-Velocity-Rough-AnymalD",
    "Isaac-Velocity-Rough-G1",
]
"""A list of RL environments to test training on by run_train_envs.py"""

_KIT_LAUNCHER_CALLS = frozenset(("AppLauncher", "SimulationApp", "KitLauncher"))
"""Constructor calls that directly start an Isaac Sim / Omniverse Kit runtime."""

_KIT_MODULES = ("omni", "carb")
"""Top-level Omniverse Kit module roots that require an Isaac Sim installation."""

_KIT_SUBPROCESS_TESTS = frozenset(("test_teleop_scripts_smoke.py",))
"""Test files that spawn Kit-based entry-point scripts as subprocesses."""


def _is_kit_module(module_name: str) -> bool:
    """Return whether ``module_name`` belongs to an Omniverse Kit runtime namespace."""
    return any(module_name == root or module_name.startswith(f"{root}.") for root in _KIT_MODULES)


def requires_kit_runtime(path: str) -> bool:
    """Return whether ``path`` requires an Isaac Sim / Omniverse Kit runtime to execute.

    Used by CI test collection and multi-GPU shard discovery so Kit-based tests are skipped
    without paying Kit startup time. A file with a syntax error returns ``False`` so it still
    runs and fails on its own instead of being silently dropped during collection.
    """
    normalized = path.replace("\\", "/")
    if "/isaaclab_isaacsim/" in f"/{normalized}":
        return True
    if os.path.basename(normalized) in _KIT_SUBPROCESS_TESTS:
        return True

    try:
        with open(path, encoding="utf-8") as handle:
            tree = ast.parse(handle.read(), filename=path)
    except (OSError, SyntaxError):
        return False

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            if any(_is_kit_module(alias.name) for alias in node.names):
                return True
        elif isinstance(node, ast.ImportFrom) and node.module:
            if _is_kit_module(node.module):
                return True
        elif isinstance(node, ast.Call):
            func = node.func
            func_name = (
                func.id if isinstance(func, ast.Name) else (func.attr if isinstance(func, ast.Attribute) else None)
            )
            if func_name in _KIT_LAUNCHER_CALLS:
                return True
            if func_name == "launch_test_simulation":
                # Calling launch_test_simulation without an explicit cfg launches the default Kit runtime.
                has_cfg = bool(node.args) or any(keyword.arg == "cfg" for keyword in node.keywords)
                if not has_cfg:
                    return True

    return False
