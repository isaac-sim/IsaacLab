# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Configuration import isolation and the neural library dependency boundary."""

import ast
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = [pytest.mark.unit, pytest.mark.kitless]


def test_configuration_imports_without_tasks_or_native_runtime():
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
class Missing:
    def find_spec(self, name, path=None, target=None):
        if name.split('.')[0] in {'isaaclab_tasks', 'newton_neural'}:
            raise ModuleNotFoundError(name)
sys.meta_path.insert(0, Missing())
from isaaclab_neural import NeRDCfg, NeRDTrainingCfg
from isaaclab_neural.physics import NeRDSolverCfg, MJWarpNeRDSolverCfg
from isaaclab_neural.record.recording_cfg import NeRDRecorderCfg
for cfg in (NeRDCfg, NeRDTrainingCfg, NeRDSolverCfg, MJWarpNeRDSolverCfg, NeRDRecorderCfg):
    cfg()
""",
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr


def test_library_does_not_import_tasks():
    """The neural library must not depend on ``isaaclab_tasks``; task composition lives in the tasks package."""
    library = Path(__file__).resolve().parents[1] / "isaaclab_neural"
    for path in (*library.rglob("*.py"), *library.rglob("*.pyi")):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.ImportFrom):
                assert not (node.module or "").startswith("isaaclab_tasks"), path
            elif isinstance(node, ast.Import):
                assert not any(alias.name.startswith("isaaclab_tasks") for alias in node.names), path
