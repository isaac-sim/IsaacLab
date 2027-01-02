# Copyright (c) 2022-2027, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""
This file contains the settings for the tests.
"""

import os

ISAACLAB_PATH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
"""Path to the root directory of the Isaac Lab repository."""

DEFAULT_TIMEOUT = 1000
"""The default timeout for each test in seconds."""


PER_TEST_TIMEOUTS = {
    "test_articulation.py": 3000,
    "test_imu.py": 1000,
    "test_environments_newton.py": 10000,
    "test_environments_ovphysx.py": 10000,
    # Bound contrib hangs before the 120-minute CI job timeout so the orchestrator can collect diagnostics.
    "test_contrib_environments_kitless.py": 1200,
    "test_environment_determinism.py": 1000,
    "test_multi_agent_environments.py": 800,  # This test runs through multi-agent environments for 100 steps each
    "test_operational_space.py": 1000,
    "test_standalone_scripts.py": 3600,  # Runs every supported standalone launch
    "test_action_state_recorder_term.py": 1000,
    "test_manager_based_rl_env_obs_spaces_task_integration.py": 1000,
    "test_visuotactile_render.py": 1000,
    "test_outdated_sensor.py": 1000,
    "test_shadow_hand_camera_presets.py": 5000,
    "test_surface_gripper.py": 3000,
    "test_contact_sensor.py": 2000,
}
"""A dictionary of tests and their timeouts in seconds.

Note: Any tests not listed here will use the default timeout.
"""

GIT_ASSET_STARTUP_TIMEOUT = 1000
"""Startup timeout for tests that may populate the external Git asset cache."""

PER_TEST_PROGRESS_TIMEOUTS = {
    "test_environments_newton.py": 1200,
    "test_environments_ovphysx.py": 1200,
}
"""Seconds a test file may go without a crash-journal record after collection before it times out.

Bounds a hung test well inside the file's :data:`PER_TEST_TIMEOUTS` budget. Console output is not progress.
"""

PER_TEST_STARTUP_TIMEOUTS = {
    "test_environments_newton.py": GIT_ASSET_STARTUP_TIMEOUT,
    "test_environments_ovphysx.py": GIT_ASSET_STARTUP_TIMEOUT,
    "test_multi_agent_environments.py": GIT_ASSET_STARTUP_TIMEOUT,
    "test_usd_export.py": GIT_ASSET_STARTUP_TIMEOUT,  # the task round trips download task assets
}
"""Per-test startup timeouts for cold external asset downloads."""

PYTEST_WORKERS = {
    "test_standalone_scripts.py": 8,
    "test_contrib_environments_kitless.py": 4,
    "test_environments_newton.py": 2,
    "test_environments_ovphysx.py": 2,
    "test_experimental_mdp2_environments.py": 2,
    "test_operational_space.py": 2,
    "test_ovrtx_renderer_contract.py": 2,
    "test_rendering_kitless_newton_ovrtx.py": 2,
    "test_rendering_kitless_ovphysx_ovrtx.py": 2,
    "test_visualizers_rtx.py": 2,
}
"""Test files split across ``pytest-xdist`` workers, and how many.

Every worker starts its own process and simulation, so splitting only pays off for files whose tests take far
longer than startup. List a file here when it is the long pole of its CI job. Each worker holds one of the
job's ``TEST_JOBS`` slots; a file never gets more workers than the job has slots.
"""

LONG_RUNNING_TESTS = {"test_nerd_solver.py", "test_contact_sensor.py"}
"""Start long single-worker files early so shorter tests can fill the remaining slots."""

EXCLUSIVE_TESTS = [
    "test_ovrtx_split_search_memory.py",  # Needs about 13 GB of GPU memory.
    "test_system_check.py",  # The real CPU benchmark skips noisy measurements.
]
"""Test files that run with no other test file alongside them, when a job runs several files at once."""

CUROBO_PLANNER_TESTS = [
    "test_curobo_planner_franka.py",
]
"""Tests for the cuRobo motion planner.

These tests are skipped in the base image CI jobs. The ``build-curobo`` CI job runs them in the cuRobo Docker
image, and the ``test-curobo`` check reports their failures.
"""

CUROBO_TESTS = [
    *CUROBO_PLANNER_TESTS,
]
"""A list of tests that require cuRobo installation.

These tests are skipped in the base image CI jobs. The ``build-curobo`` CI job runs them in the cuRobo Docker
image, and the ``test-curobo`` check reports their failures.
"""

CONTRIB_ENVIRONMENT_TESTS = [
    "test_contrib_environments_kitless.py",
]
"""Contributed-environment smoke tests.

These tests are skipped in the package CI jobs and run in the dedicated
``test-contrib-environments`` CI job.
"""

QUARANTINED_TESTS: list[str] = []
"""A list of tests quarantined due to known instability or excessive CI cost.

These tests are skipped in CI. Add test filenames here to quarantine them.
"""

TESTS_TO_SKIP = [
    # curobo - require cuRobo installation; run by the build-curobo CI job
    *CUROBO_TESTS,
    # contributed environments - run via the test-contrib-environments CI job
    *CONTRIB_ENVIRONMENT_TESTS,
    # quarantined tests - not run in CI
    *QUARANTINED_TESTS,
    # Exercises tools/conftest.py itself, including a hang that has to be waited out in real time.
    # Needs no simulator and is not worth the CI spend. To run it when changing the orchestrator:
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
    # dexterous manipulation
    "Isaac-Open-Drawer-Franka",
    "Isaac-Reorient-Cube-Allegro",
    # locomotion
    "Isaac-Velocity-Flat-UnitreeGo2",
    "Isaac-Velocity-Rough-AnymalD",
    "Isaac-Velocity-Rough-G1",
]
"""A list of RL environments to test training on by run_train_envs.py"""
