# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for CLI utility functions used by the uv installation path."""

import os
import subprocess
import sys
from unittest import mock

import pytest

from isaaclab.cli.utils import run_python_command

pytestmark = pytest.mark.unit


def test_run_python_command_preloads_system_libgomp_path_on_aarch64():
    """Python subprocesses on aarch64 preload the system libgomp ahead of existing entries."""
    with (
        mock.patch("isaaclab.cli.utils.platform.system", return_value="Linux"),
        mock.patch("isaaclab.cli.utils.platform.machine", return_value="aarch64"),
        mock.patch("isaaclab.cli.utils.glob.glob", return_value=["/lib/aarch64-linux-gnu/libgomp.so.1"]),
        mock.patch("isaaclab.cli.utils.run_command") as run,
        mock.patch.dict(os.environ, {"LD_PRELOAD": "libcarb.env.shim.so"}, clear=True),
    ):
        run_python_command("train.py", [])

    assert run.call_args.args[0][0] == sys.executable
    assert run.call_args.kwargs["env"]["LD_PRELOAD"] == "/lib/aarch64-linux-gnu/libgomp.so.1:libcarb.env.shim.so"


@pytest.mark.parametrize(
    "option", ["--install", "--conda", "--uv", "--isaacsim_source", "--sim", "-s", "--editor --isaac_path old"]
)
def test_removed_options_fail(option: str) -> None:
    result = subprocess.run(
        [sys.executable, "-m", "isaaclab", *option.split()],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 2
    assert "unrecognized arguments" in result.stderr
