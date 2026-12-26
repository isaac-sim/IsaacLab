# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Package containing task implementations for various robotic environments.

The package is structured as follows:

- ``core``: Core task families maintained as part of Isaac Lab.
- ``contrib``: Contributed task families. These may depend on ``core`` tasks, but
  ``core`` tasks never depend on ``contrib`` tasks.
- ``benchmark``: Benchmark-only task families used to measure simulation and rendering
  throughput. These may depend on ``core`` and ``contrib`` tasks, but neither depends
  on ``benchmark`` tasks.
- ``testing``: Reusable environment smoke-test helpers for in-tree and external test suites.
- ``utils``: These include utility functions for the tasks.

"""

import importlib.metadata
import os

try:
    __version__ = importlib.metadata.version("isaaclab_tasks")
except importlib.metadata.PackageNotFoundError:
    __version__ = "0.0.0"

##
# Register Gym environments.
##

import builtins

from .utils import import_packages

# Keep the flag on builtins so re-importing this package does not register Gym environments twice.
if not getattr(builtins, "_isaaclab_tasks_registered", False):
    _BLACKLIST_PKGS = ["utils", "testing", ".mdp", "contrib.humanoid_amp.motions"]
    import_packages(__name__, _BLACKLIST_PKGS)
    builtins._isaaclab_tasks_registered = True
