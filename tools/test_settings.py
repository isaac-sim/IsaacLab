# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Per-file settings for the ``pytest tools`` orchestrator (``tools/conftest.py``).

Files are named by basename. Anything not listed here gets the defaults below.
"""

DEFAULT_TIMEOUT = 1000
"""Hard timeout in seconds for one test file's process."""

PER_TEST_TIMEOUTS = {
    "test_articulation.py": 3000,
    "test_surface_gripper.py": 3000,
    "test_contact_sensor.py": 2000,
    "test_shadow_hand_camera_presets.py": 5000,
    "test_standalone_scripts.py": 1800,  # every supported standalone launch in the selected runtime group
    "test_environments_isaacsim_physx.py": 5400,
    "test_environments_newton.py": 5400,
    "test_environments_ovphysx.py": 5400,
    # Bounded below the contrib job's 120-minute limit so the orchestrator can still collect diagnostics.
    "test_contrib_environments_kit.py": 1200,
    "test_contrib_environments_kit_cameras.py": 1200,
    "test_contrib_environments_kitless.py": 1200,
    "test_multi_agent_environments.py": 800,
    # Five Kit subprocesses (franka_state annotates, then generates), each capped at 1500 s.
    "test_generate_dataset.py": 7800,
    "test_generate_dataset_skillgen.py": 1600,  # one Kit subprocess capped at 1500 s
}
"""Hard timeouts in seconds for files that legitimately run longer than :data:`DEFAULT_TIMEOUT`."""

DEFAULT_STARTUP_TIMEOUT = 120
"""Seconds a process may take to boot Kit or finish pytest collection before it counts as a startup hang."""

PER_TEST_STARTUP_TIMEOUTS = {
    # Environment discovery may clone the external Git asset cache cold.
    "test_environments_isaacsim_physx.py": 1000,
    "test_environments_newton.py": 1000,
    "test_environments_ovphysx.py": 1000,
    "test_multi_agent_environments.py": 1000,
    "test_usd_export.py": 1000,  # the task round trips download task assets
}
"""Startup timeouts for files whose startup may download assets."""

PYTEST_WORKERS = {
    "test_standalone_scripts.py": 4,
    # Contributed-environment smoke tests take seconds to minutes per environment. The camera file stays whole:
    # each worker would start its own RTX renderer.
    "test_contrib_environments_kit.py": 2,
    "test_contrib_environments_kitless.py": 2,
}
"""Files split across this many ``pytest-xdist`` workers. Each worker boots its own runtime, so this only pays off
for the long pole of a CI job. Each worker holds one of the job's ``TEST_JOBS`` slots."""

EXCLUSIVE_TESTS = [
    # Both assert wall-clock limits that concurrent files would eat into.
    "test_kit_startup_performance.py",
    "test_robot_load_performance.py",
    # Kit's native extension loading and shutdown can deadlock when several apps run at once.
    "test_rmpflow_reset_stability.py",
]
"""Files that run with no other file alongside them when a job runs several at once."""

PROCESS_GROUPS: dict[str, list[str]] = {}
"""Files that run together in ONE pytest process when a job selects more than one of them, keyed by a group name.

Only group files that share a launch signature (no simulator, or the same ``launch_test_simulation(...)`` call),
leave no process-global state behind (``sys.modules`` stubs, monkeypatched libraries), and have distinct basenames.
A crash or hang in a group blames the in-flight test from the crash journal, as for a single file. Settings of a
group are the sum (timeout) or maximum (startup timeout) of its members' settings.
"""

TESTS_TO_SKIP = [
    # Need the cuRobo image; run in build.yaml's test-curobo job.
    "test_curobo_planner_franka.py",
    "test_curobo_planner_cube_stack.py",
    "test_pink_ik.py",
    "test_generate_dataset_skillgen.py",
    # Run in build.yaml's test-contrib-environments job.
    "test_contrib_environments_kit.py",
    "test_contrib_environments_kit_cameras.py",
    "test_contrib_environments_kitless.py",
]
"""Files the general package jobs leave out because a dedicated job runs them (``TEST_INCLUDE_FILES`` overrides)."""
