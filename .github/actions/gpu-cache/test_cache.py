# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Exercise snapshot publication independently of CUDA and the GitHub cache service."""

import runpy
from pathlib import Path


def test_only_publish_changed_nonempty_warmer_snapshots(monkeypatch, tmp_path):
    """A same-size replacement matters. A consumer's writes must never become the next seed."""
    for name in ("GITHUB_ENV", "GITHUB_OUTPUT", "GITHUB_STEP_SUMMARY"):
        monkeypatch.setenv(name, str(tmp_path / name))
    monkeypatch.setenv("RUNNER_TEMP", str(tmp_path))
    monkeypatch.setenv("RUNNER_TOOL_CACHE", str(tmp_path))
    monkeypatch.setenv("WARP_MODE", "save")
    monkeypatch.setenv("OVRTX_MODE", "restore")
    cache = runpy.run_path(str(Path(__file__).with_name("cache.py")))
    for directory in cache["CACHES"].values():
        directory.mkdir(parents=True)
        (directory / "data").write_bytes(b"first")
    cache["measure"](restored=True)
    for entry in (tmp_path / "GITHUB_ENV").read_text().splitlines():
        monkeypatch.setenv(*entry.split("=", 1))

    output = tmp_path / "GITHUB_OUTPUT"
    warp = cache["CACHES"]["warp"]
    (cache["CACHES"]["ovrtx"] / "data").write_bytes(b"other")
    cache["measure"](restored=False)
    (warp / "data").unlink()
    cache["measure"](restored=False)
    assert not output.exists()
    (warp / "data").write_bytes(b"other")
    cache["measure"](restored=False)
    assert output.read_text().strip() == f"warp={warp}"
