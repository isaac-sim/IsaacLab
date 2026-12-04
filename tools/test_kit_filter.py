# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Unit tests for ``tools/test_settings.py:requires_kit_runtime``."""

from __future__ import annotations

from pathlib import Path

import pytest
import test_settings

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    ("rel_path", "source", "expected"),
    [
        ("source/isaaclab/test/sim/test_default_launch.py", "launch_test_simulation()\n", True),
        ("source/isaaclab/test/sensors/test_cam.py", "launch_test_simulation(enable_cameras=True)\n", True),
        ("source/isaaclab/test/app/test_app.py", "app = AppLauncher(headless=True).app\n", True),
        ("source/isaaclab/test/app/test_sim_app.py", "sim = SimulationApp({'headless': True})\n", True),
        ("source/isaaclab/test/app/test_kit.py", "launcher = KitLauncher({})\n", True),
        ("source/isaaclab_visualizers/test/test_viz.py", "import omni.kit.app\n", True),
        ("source/isaaclab_teleop/test/test_dev.py", "from carb import settings\n", True),
        ("source/isaaclab_isaacsim/test/test_pure_unit.py", "def test_ok():\n    assert True\n", True),
        ("source/isaaclab_teleop/test/test_teleop_scripts_smoke.py", "def test_smoke():\n    pass\n", True),
        (
            "source/isaaclab_newton/test/test_newton.py",
            "launch_test_simulation(SimulationCfg(physics=NewtonCfg()))\n",
            False,
        ),
        (
            "source/isaaclab_mimic/test/test_planner.py",
            "launch_test_simulation(cfg=NewtonCfg())\n",
            False,
        ),
        ("source/isaaclab/test/utils/test_math.py", "import torch\n\ndef test_add():\n    assert 1 + 1 == 2\n", False),
        ("source/isaaclab/test/utils/test_broken.py", "def broken(:\n", False),
    ],
)
def test_requires_kit_runtime_classification(tmp_path: Path, rel_path: str, source: str, expected: bool) -> None:
    """Kit launches, omni/carb imports, and isaaclab_isaacsim tests are skipped; explicit cfg is kept."""
    target = tmp_path / rel_path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(source, encoding="utf-8")

    assert test_settings.requires_kit_runtime(str(target)) is expected


def test_repository_kitless_suites_remain_collected() -> None:
    """Representative kit-less suites stay runnable while known Kit suites are filtered out."""
    ov_tests = sorted((REPO_ROOT / "source/isaaclab_ov/test").rglob("test_*.py"))
    assert ov_tests
    assert not [path for path in ov_tests if test_settings.requires_kit_runtime(str(path))]

    for kitless_file in (
        "source/_isaaclab_testing/test/rendering/test_rendering_kitless_newton_ovrtx.py",
        "source/_isaaclab_testing/test/rendering/test_rendering_kitless_ovphysx_ovrtx.py",
        "source/_isaaclab_testing/test/rendering/test_visualizers_rtx.py",
        "source/isaaclab_tasks/test/contrib/test_contrib_environments_kitless.py",
        "source/isaaclab_tasks/test/contrib/test_cartpole_lidar.py",
    ):
        assert not test_settings.requires_kit_runtime(str(REPO_ROOT / kitless_file)), kitless_file

    for kit_file in (
        "source/_isaaclab_testing/test/rendering/test_rendering_kit.py",
        "source/_isaaclab_testing/test/rendering/test_visualizers_kit.py",
        "source/isaaclab_tasks/test/core/test_environments_isaacsim_physx.py",
        "source/isaaclab_tasks/test/contrib/test_contrib_environments_kit.py",
        "source/isaaclab_teleop/test/test_teleop_scripts_smoke.py",
    ):
        assert test_settings.requires_kit_runtime(str(REPO_ROOT / kit_file)), kit_file
