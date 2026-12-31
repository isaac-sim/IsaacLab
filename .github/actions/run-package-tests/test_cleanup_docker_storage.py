# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for CI Docker storage cleanup helpers."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).with_name("cleanup_docker_storage.sh").resolve()


@pytest.mark.parametrize(
    "root, before, after, error",
    [
        ("/var/lib/docker", 70, 70, ""),
        ("/mnt/docker", 91, 70, ""),
        ("/var/lib/docker", 91, 89, "remains at 89%"),
        ("", 0, 0, "Could not determine"),
    ],
)
def test_docker_cleanup(tmp_path: Path, root: str, before: int, after: int, error: str):
    """Protect the base image and fail if storage is still full or cannot be measured."""
    docker = tmp_path / "docker"
    docker.write_text(
        """#!/bin/bash
echo "$*" >> commands
case "$1" in
    info) echo "$ROOT" ;;
    create) echo pinned-base ;;
esac
"""
    )
    df = tmp_path / "df"
    df.write_text(
        """#!/bin/bash
[[ "$2" == "$ROOT" ]] || exit 1
echo "Filesystem 1024-blocks Used Available Capacity Mounted on"
echo "/dev/test 100 90 10 $(head -1 usage)% $ROOT"
tail -1 usage > remaining && mv remaining usage
"""
    )
    docker.chmod(0o755)
    df.chmod(0o755)
    (tmp_path / "usage").write_text(f"{before}\n{after}\n")
    result = subprocess.run(
        ["bash", SCRIPT, "base:latest"],
        cwd=tmp_path,
        env={"PATH": f"{tmp_path}:{os.defpath}", "ROOT": root},
        capture_output=True,
        text=True,
    )
    if error:
        assert result.returncode == 1 and error in result.stderr
    else:
        assert result.returncode == 0, result.stderr
    commands = (tmp_path / "commands").read_text()
    prune = commands.index("image prune")
    assert commands.index("create --pull=never base:latest") < prune < commands.index("rm -v pinned-base")
    assert "volume prune -f" in commands
    if before >= 85:
        assert commands.index("container prune") < commands.index("volume prune")
        assert "builder prune -a -f --filter until=24h" in commands
        assert "image prune -a -f --filter until=24h" in commands
    else:
        assert "builder prune" not in commands
        assert "image prune -a -f --filter until=72h" in commands
