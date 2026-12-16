# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for the environment-listing script."""

import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.kitless


def test_list_envs_reuses_configs_and_isolates_preset_runs(monkeypatch, capsys) -> None:
    """A listing constructs shared task defaults once without leaking validation changes between runs."""
    import gymnasium as gym
    from gymnasium.envs.registration import EnvSpec

    from isaaclab.cli.commands.list_envs import command_list_envs
    from isaaclab.utils import configclass

    from isaaclab_tasks.utils.hydra import preset

    created = []

    @configclass
    class ListingCfg:
        scale = preset(default=1.0, small=0.5, large=2.0)
        validated = []

        def __post_init__(self):
            created.append(self)

        def validate_config(self):
            if self.validated:
                raise ValueError("Validation from another run leaked into this configuration.")
            self.validated.append(self.scale)

    # Use a string entry point, as task aliases do in the registered catalog.
    monkeypatch.setattr(sys.modules[__name__], "ListingCfg", ListingCfg, raising=False)
    for suffix in ("A", "B"):
        task_id = f"Preset-Listing-Regression-{suffix}"
        monkeypatch.setitem(
            gym.registry,
            task_id,
            EnvSpec(task_id, entry_point="builtins:object", kwargs={"env_cfg_entry_point": f"{__name__}:ListingCfg"}),
        )

    command_list_envs(["--keyword", "Preset-Listing-Regression-", "--show_presets"])

    captured = capsys.readouterr()
    assert len(created) == 1
    assert created[0].validated == []
    for suffix in ("A", "B"):
        assert f"Preset-Listing-Regression-{suffix}" in captured.out
        assert f"Resolving presets: Preset-Listing-Regression-{suffix}" in captured.err
    assert captured.out.count("(defaults) [default]") == 2
    assert captured.out.count("presets=small") == 2
    assert captured.out.count("presets=large") == 2


def test_list_envs_runs_without_launching_isaac_sim() -> None:
    """Environment discovery must work in the default Kit-less environment."""
    repository_root = Path(__file__).parents[2]
    result = subprocess.run(
        [
            sys.executable,
            str(repository_root / "scripts" / "environments" / "list_envs.py"),
            "--keyword",
            "Nonexistent-Task",
            "--show_presets",
        ],
        cwd=repository_root,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr
    assert "Available Environments in Isaac Lab" in result.stdout
