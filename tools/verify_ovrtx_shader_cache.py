# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Assert that the standalone OVRTX shader cache directory CI mounted is present and writable.

Run inside the test container before tests start. Unlike ``verify_warp_cache``,
this cannot confirm the redirect took effect - the settings extension has no
read-back and the redirect happens in the pytest process - so it checks that
``OVRTX_SHADER_CACHE_PATH`` is mounted and writable.

Lives under ``tools/`` like ``verify_warp_cache`` because ``.dockerignore``
excludes ``.github/``.
"""

from __future__ import annotations

import os
import sys

CACHE_PATH_ENV = "OVRTX_SHADER_CACHE_PATH"


def check_cache_dir(cache_path: str) -> bool:
    """Report whether ``cache_path`` exists and can be written to."""
    probe = os.path.join(cache_path, ".ovrtx_cache_probe")
    try:
        with open(probe, "w") as handle:
            handle.write("ok")
        os.remove(probe)
    except OSError as exc:
        print(f"[verify_ovrtx_shader_cache] cache is not usable: {cache_path!r} - {exc}", file=sys.stderr)
        return False

    print(f"[verify_ovrtx_shader_cache] cache OK - path={cache_path!r}")
    return True


def main() -> int:
    cache_path = os.environ.get(CACHE_PATH_ENV)
    if not cache_path:
        print("[verify_ovrtx_shader_cache] OVRTX_SHADER_CACHE_PATH is not set; skipping.", file=sys.stderr)
        return 0

    return 0 if check_cache_dir(cache_path) else 1


if __name__ == "__main__":
    raise SystemExit(main())
