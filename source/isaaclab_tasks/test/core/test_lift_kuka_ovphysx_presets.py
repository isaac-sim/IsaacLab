# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for the Kuka-Allegro object presets."""

import json
import subprocess
import sys

import pytest

from isaaclab.sim import MultiAssetSpawnerCfg

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import resolve_task_config


@pytest.mark.parametrize(
    "task_name,preset_args",
    [
        ("Isaac-Lift-KukaAllegro", ("physics=ovphysx",)),
        ("Isaac-Lift-KukaAllegro", ("physics=ovphysx", "presets=shapes")),
        ("Isaac-Reorient-KukaAllegro", ("presets=shapes", "physics=ovphysx")),
    ],
)
def test_ovphysx_uses_heterogeneous_shapes(task_name: str, preset_args: tuple[str, ...]):
    """OVPhysX defaults to heterogeneous shapes and accepts explicit selection in either CLI order."""
    old_argv = sys.argv.copy()
    try:
        sys.argv = [sys.argv[0], *preset_args]
        env_cfg, _ = resolve_task_config(task_name, "rsl_rl_cfg_entry_point")
    finally:
        sys.argv = old_argv

    assert isinstance(env_cfg.scene.object.spawn, MultiAssetSpawnerCfg)
    assert len(env_cfg.scene.object.spawn.assets_cfg) == 16


@pytest.mark.parametrize(
    "asset_root,profile,expected_root",
    [
        (None, None, "https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.2"),
        (None, "china", "https://simready-cn.s3.oss-cn-shanghai.aliyuncs.com/Assets/Isaac/6.2"),
        ("https://mirror.example/Assets/Isaac/6.3/", "china", "https://mirror.example/Assets/Isaac/6.2"),
        ("/offline/mirror", None, "/offline/mirror"),
    ],
    ids=["default", "china", "versioned-mirror", "unversioned-mirror"],
)
def test_simready_uses_versioned_catalog(monkeypatch, asset_root, profile, expected_root):
    """The bundled props select their release on the configured host or mirror."""
    for variable, value in (("ISAACSIM_ASSET_ROOT", asset_root), ("ISAACSIM_ASSET_REGION_PROFILE", profile)):
        if value is None:
            monkeypatch.delenv(variable, raising=False)
        else:
            monkeypatch.setenv(variable, value)

    # Isaac Lab reads the asset-root environment when first imported.
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            """
import json
from isaaclab_tasks.utils import resolve_task_config

cfg, _ = resolve_task_config(
    "Isaac-Reorient-KukaAllegro", None, overrides=["physics=newton_mjwarp", "presets=simready"]
)
print(json.dumps(cfg.scene.object.spawn.usd_path))
""",
        ],
        capture_output=True,
        check=True,
        text=True,
        timeout=60,
    )
    usd_paths = json.loads(result.stdout.splitlines()[-1])
    assert len(usd_paths) == 100
    assert all(path.startswith(f"{expected_root}/Isaac/SimReady/") for path in usd_paths)
