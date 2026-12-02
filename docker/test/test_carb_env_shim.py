# Copyright (c) 2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import re
import stat
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
DOCKER_DIR = REPO_ROOT / "docker"
SHIM_INSTALLER = DOCKER_DIR / "scripts" / "install_carb_env_shim.sh"
DEPS_HASH_ACTION = REPO_ROOT / ".github" / "actions" / "_lib" / "compute-deps-hash" / "action.yml"

pytestmark = pytest.mark.pr


@pytest.mark.parametrize("preload_terminator", ["", "\n"], ids=["without_final_newline", "with_final_newline"])
def test_carb_env_shim_installer_copies_shim_and_preserves_preloads(tmp_path: Path, preload_terminator: str):
    """Verify the shared installer copies the shim and adds one preload entry."""
    isaacsim_root = tmp_path / "isaac-sim"
    source_shim = isaacsim_root / "kit" / "kernel" / "plugins" / "libcarb.env.shim.so"
    source_shim.parent.mkdir(parents=True)
    source_shim.write_bytes(b"carbonite environment shim")

    installed_shim = tmp_path / "usr" / "local" / "lib" / "libcarb.env.shim.so"
    preload_file = tmp_path / "etc" / "ld.so.preload"
    preload_file.parent.mkdir(parents=True)
    preload_file.write_text(f"/usr/local/lib/existing-shim.so{preload_terminator}", encoding="utf-8")

    command = ["bash", str(SHIM_INSTALLER), str(isaacsim_root), str(installed_shim), str(preload_file)]
    for _ in range(2):
        result = subprocess.run(command, check=False, capture_output=True, text=True)
        assert result.returncode == 0, result.stderr

    assert installed_shim.read_bytes() == source_shim.read_bytes()
    assert stat.S_IMODE(installed_shim.stat().st_mode) == 0o755
    assert preload_file.read_text(encoding="utf-8").splitlines() == [
        "/usr/local/lib/existing-shim.so",
        str(installed_shim),
    ]


@pytest.mark.parametrize("dockerfile_name", ["Dockerfile.base", "Dockerfile.kitless", "Dockerfile.curobo"])
def test_dependency_cache_hash_tracks_docker_helpers_copied_into_the_image(dockerfile_name: str):
    """Every ``docker/`` helper a Dockerfile copies must invalidate the dependency image cache."""
    dockerfile_text = (DOCKER_DIR / dockerfile_name).read_text(encoding="utf-8")
    copied = set(re.findall(r"^COPY\s+(docker/\S+)\s", dockerfile_text, re.MULTILINE))
    assert copied, f"{dockerfile_name} copies no docker/ helpers; update this test"

    action_text = DEPS_HASH_ACTION.read_text(encoding="utf-8")
    deps_block = re.search(r"deps_files=\((.*?)\n\s*\)", action_text, re.DOTALL)
    assert deps_block is not None, "compute-deps-hash no longer defines deps_files"
    hashed = {line.split("#")[0].strip() for line in deps_block.group(1).splitlines()} - {""}

    missing = {path for path in copied if not any(path == h or path.startswith(h + "/") for h in hashed)}
    assert not missing, f"{dockerfile_name} copies helpers the deps cache hash ignores: {sorted(missing)}"
