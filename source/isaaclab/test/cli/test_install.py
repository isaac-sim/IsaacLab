# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for CLI utility functions used by the uv installation path."""

import subprocess
import sys

import pytest

pytestmark = pytest.mark.unit


class TestExtractIsaacsimPath:
    """Tests for :func:`extract_isaacsim_path`."""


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
