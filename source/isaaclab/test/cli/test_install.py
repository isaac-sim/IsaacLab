# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for CLI utility functions used by the uv installation path."""

import subprocess
import sys
from unittest import mock

import pytest

from isaaclab.cli.utils import run_command

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    ("cmd", "expected"),
    [
        (["build.bat", "--release"], 'cmd.exe /s /c "build.bat --release"'),
        (
            ["C:\\Program Files\\python.bat", "-c", "import sys; print(sys.version_info.major)"],
            'cmd.exe /s /c ""C:\\Program Files\\python.bat" -c "import sys; print(sys.version_info.major)""',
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


@pytest.mark.parametrize("option", ["--install", "--conda", "--uv"])
def test_removed_installer_options_fail(option: str) -> None:
    result = subprocess.run(
        [sys.executable, "-m", "isaaclab", option],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 2
    assert "unrecognized arguments" in result.stderr
