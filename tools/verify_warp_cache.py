# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Check that Warp uses the restored CI cache and the version pinned in uv.lock."""

import os
import re

import warp as wp

wp.init()

expected = os.path.realpath(os.environ["WARP_CACHE_PATH"])
actual = os.path.realpath(wp.config.kernel_cache_dir)

print(f"Warp version: {wp.config.version}")
print(f"Warp kernel cache directory: {actual}")

if os.path.commonpath([actual, expected]) != expected:
    raise SystemExit(f"Warp cache path mismatch: expected {expected}, got {actual}")

# The cache key is scoped on the warp-lang version pinned in the lockfile, and
# Warp namespaces its cache dir by its own version. If the two disagree the key
# names a namespace nothing ever writes, so every restore misses while looking
# like a working cache. Fail instead of degrading silently.
with open("uv.lock") as handle:
    pinned = re.search(r'name = "warp-lang"\nversion = "([^"]+)"', handle.read())

if pinned and pinned.group(1) != wp.config.version:
    raise SystemExit(
        f"Warp version mismatch: uv.lock pins {pinned.group(1)} but the runner uses"
        f" {wp.config.version}; the cache key would never match what Warp writes"
    )
