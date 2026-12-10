# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for the ``MUJOCO_GL`` default set by ``isaaclab``."""

import importlib.util
import os
import subprocess
import sys

import pytest


def _run(code: str, **env_overrides: str) -> str:
    env = {key: value for key, value in os.environ.items() if key != "MUJOCO_GL"}
    env.update(env_overrides)
    result = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    return result.stdout.strip().splitlines()[-1]


@pytest.mark.parametrize(
    ("requested", "expected"), [(None, "disable"), ("egl", "egl"), ("glfw", "glfw")], ids=["unset", "egl", "glfw"]
)
def test_mujoco_gl_defaults_to_disable_and_keeps_user_choice(requested, expected):
    overrides = {} if requested is None else {"MUJOCO_GL": requested}
    assert _run("import os, isaaclab; print(os.environ.get('MUJOCO_GL'))", **overrides) == expected


@pytest.mark.skipif(
    importlib.util.find_spec("mujoco") is None or importlib.util.find_spec("glfw") is None,
    reason="needs mujoco and the glfw package that its default renderer imports",
)
def test_importing_mujoco_does_not_load_glfw_in_a_wayland_session():
    """A Wayland-only GLFW loaded by MuJoCo breaks the later imgui_bundle import of the Newton viewers."""
    code = "import sys, isaaclab, mujoco; print('glfw' in sys.modules)"
    assert _run(code, XDG_SESSION_TYPE="wayland") == "False"
