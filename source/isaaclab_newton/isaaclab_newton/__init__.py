# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Package containing the Newton simulation interfaces for IsaacLab core package."""

import importlib.metadata
import os

try:
    __version__ = importlib.metadata.version("isaaclab_newton")
except importlib.metadata.PackageNotFoundError:
    __version__ = "0.0.0"

# Isaac Lab uses MuJoCo only for physics, so turn off its renderer unless the user chose a backend. MuJoCo's default
# backend imports the Python ``glfw`` package, which loads a Wayland-only GLFW in a Wayland session and then breaks
# the ``imgui_bundle`` import of the Newton viewers (``undefined symbol: glfwGetX11Window``). The ``egl`` backend
# breaks the windowed viewers instead. The Isaac Lab Docker image sets the same default. This must run before
# ``mujoco`` is first imported, so import ``isaaclab_newton`` before any code that imports it.
os.environ.setdefault("MUJOCO_GL", "disable")
