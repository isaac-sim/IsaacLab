# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Assert that Warp resolved its kernel cache to the directory CI mounted.

Run inside the test container when ``WARP_CACHE_PATH`` is set. A Warp that
silently ignores the mount is indistinguishable from a working cache that never
gets a hit, so this fails the job loudly instead.

Lives under ``tools/`` rather than beside the action because ``.dockerignore``
excludes ``.github/``, so a copy there would be missing from any container that
is not bind-mounted.
"""

import os
import re
from importlib.metadata import version

import warp as wp

wp.init()

expected = os.path.realpath(os.environ["WARP_CACHE_PATH"])
actual = os.path.realpath(wp.config.kernel_cache_dir)

installed_version = version("warp-lang")
print(f"Warp version: {installed_version}")
print(f"Warp kernel cache directory: {actual}")

if os.path.commonpath([actual, expected]) != expected:
    raise SystemExit(f"Warp cache path mismatch: expected {expected}, got {actual}")

# Cache identity follows the distribution version, including its CUDA build tag.
# wp.config.version reports the API version and omits tags such as +cu12.
with open("uv.lock") as handle:
    pinned = re.search(r'name = "warp-lang"\nversion = "([^"]+)"', handle.read())

if pinned and pinned.group(1) != installed_version:
    raise SystemExit(
        f"Warp version mismatch: uv.lock pins {pinned.group(1)} but the container runs"
        f" {installed_version}; the cache key must identify the installed CUDA build"
    )
