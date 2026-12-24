# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for CLI utility functions used by the uv installation path."""

import os
import subprocess
import sys
from pathlib import Path
from unittest import mock

import pytest

from isaaclab.cli.utils import (
    extract_isaacsim_path,
    run_command,
    run_python_command,
)

pytestmark = pytest.mark.unit


def test_run_python_command_preloads_system_libgomp_path_on_aarch64():
    """Python subprocesses on aarch64 preload the system libgomp ahead of existing entries."""
    with (
        mock.patch("isaaclab.cli.utils.extract_python_exe", return_value=sys.executable),
        mock.patch("isaaclab.cli.utils.platform.system", return_value="Linux"),
        mock.patch("isaaclab.cli.utils.platform.machine", return_value="aarch64"),
        mock.patch("isaaclab.cli.utils.glob.glob", return_value=["/lib/aarch64-linux-gnu/libgomp.so.1"]),
        mock.patch("isaaclab.cli.utils.run_command") as run,
        mock.patch.dict(os.environ, {"LD_PRELOAD": "libcarb.env.shim.so"}, clear=True),
    ):
        run_python_command("train.py", [])

    assert run.call_args.kwargs["env"]["LD_PRELOAD"] == "/lib/aarch64-linux-gnu/libgomp.so.1:libcarb.env.shim.so"


@pytest.mark.parametrize(
    ("cmd", "expected"),
    [
        (["build.bat", "--release"], 'cmd.exe /s /c "build.bat --release"'),
        (
            ["C:\\Isaac Sim\\python.bat", "-c", "import sys; print(sys.version_info.major)"],
            'cmd.exe /s /c ""C:\\Isaac Sim\\python.bat" -c "import sys; print(sys.version_info.major)""',
        ),
        (
            ["python.bat", "-m", "pip", "install", "setuptools<82.0.0"],
            'cmd.exe /s /c "python.bat -m pip install setuptools^<82.0.0"',
        ),
        (["python.bat", "-c", 'print("a|b")'], 'cmd.exe /s /c "python.bat -c "print(""a|b"")""'),
    ],
)
def test_run_command_passes_batch_command_line_unchanged_on_windows(cmd, expected):
    """Batch calls reach subprocess as one cmd.exe line, so arguments are not re-quoted and split."""
    with (
        mock.patch("isaaclab.cli.utils.is_windows", return_value=True),
        mock.patch("isaaclab.cli.utils.subprocess.run") as run,
    ):
        run_command(cmd)

    assert run.call_args.args[0] == expected


class TestExtractIsaacsimPath:
    """Tests for :func:`extract_isaacsim_path`."""

    def test_returns_none_when_not_required(self):
        """When required=False and Isaac Sim is not found, return None."""
        with (
            mock.patch("isaaclab.cli.utils.DEFAULT_ISAAC_SIM_PATH", Path("/nonexistent/path")),
            mock.patch(
                "isaaclab.cli.utils.subprocess.run",
                return_value=subprocess.CompletedProcess(args=[], returncode=1),
            ),
        ):
            result = extract_isaacsim_path(required=False)
            assert result is None

    def test_exits_when_required(self):
        """When required=True and Isaac Sim is not found, sys.exit."""
        with (
            mock.patch("isaaclab.cli.utils.DEFAULT_ISAAC_SIM_PATH", Path("/nonexistent/path")),
            mock.patch(
                "isaaclab.cli.utils.subprocess.run",
                return_value=subprocess.CompletedProcess(args=[], returncode=1),
            ),
            pytest.raises(SystemExit),
        ):
            extract_isaacsim_path(required=True)

    def test_returns_path_when_symlink_exists(self, tmp_path):
        """When the default path exists, return it."""
        fake_sim = tmp_path / "_isaac_sim"
        fake_sim.mkdir()

        with mock.patch("isaaclab.cli.utils.DEFAULT_ISAAC_SIM_PATH", fake_sim):
            result = extract_isaacsim_path(required=True)
            assert result == fake_sim


@pytest.mark.parametrize("option", ["--install", "--conda", "--uv", "--isaacsim_source", "--sim"])
def test_removed_options_fail(option: str) -> None:
    result = subprocess.run(
        [sys.executable, "-m", "isaaclab", option],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 2
    assert "unrecognized arguments" in result.stderr
