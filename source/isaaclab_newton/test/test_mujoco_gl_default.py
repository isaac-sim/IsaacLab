# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for the ``MUJOCO_GL`` default set by ``isaaclab_newton``."""

import os
import subprocess
import sys

import pytest


def _mujoco_gl_after_import(mujoco_gl: str | None) -> str:
    env = {key: value for key, value in os.environ.items() if key != "MUJOCO_GL"}
    if mujoco_gl is not None:
        env["MUJOCO_GL"] = mujoco_gl
    code = "import os, isaaclab_newton; print(os.environ.get('MUJOCO_GL'))"
    result = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True)
    return result.stdout.strip().splitlines()[-1]


@pytest.mark.parametrize(("requested", "expected"), [(None, "disable"), ("egl", "egl"), ("glfw", "glfw")])
def test_mujoco_gl_defaults_to_disable_and_keeps_user_choice(requested, expected):
    assert _mujoco_gl_after_import(requested) == expected
