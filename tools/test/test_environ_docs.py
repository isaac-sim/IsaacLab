# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for environment documentation generation helpers."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import gymnasium as gym
import pytest


def _bootstrap_paths() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    paths = [repo_root / "tools"]
    source_dir = repo_root / "source"
    if source_dir.is_dir():
        paths.extend(path for path in source_dir.iterdir() if (path / path.name).is_dir())
    for path in reversed(paths):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))


_bootstrap_paths()

from environ_docs import (  # noqa: E402
    ENVIRONMENT_BROWSER_TASKS_END_MARKER,
    ENVIRONMENT_BROWSER_TASKS_START_MARKER,
    EnvironmentDocRow,
    apply_rl_library_overrides,
    collect_environment_browser_preview_images,
    collect_environment_doc_rows,
    format_presets_rst,
    is_training_task,
    parse_rl_libraries_from_kwargs,
    patch_environment_browser_javascript,
    render_environment_browser_task_rows,
)

import isaaclab_tasks  # noqa: E402, F401
from isaaclab_tasks.utils.hydra import PresetTarget  # noqa: E402


def test_is_training_task_filters_non_training_variants():
    assert is_training_task("Isaac-Cartpole")
    assert not is_training_task("IsaacContrib-Assemble-Trocar-G129-Dex3-Eval")
    assert not is_training_task("Isaac-RenderBenchmark-Franka-Cabinet")


def test_parse_rl_libraries_from_kwargs_handles_multi_agent_and_amp():
    agents = parse_rl_libraries_from_kwargs(
        {
            "env_cfg_entry_point": "ignored",
            "rl_games_cfg_entry_point": "agents:rl_games.yaml",
            "skrl_cfg_entry_point": "agents:skrl.yaml",
            "skrl_ippo_cfg_entry_point": "agents:ippo.yaml",
            "skrl_mappo_cfg_entry_point": "agents:mappo.yaml",
            "skrl_amp_cfg_entry_point": "agents:amp.yaml",
        }
    )
    assert agents["rl_games"] == ["PPO"]
    assert agents["skrl"] == ["PPO", "AMP", "IPPO", "MAPPO"]


def test_apply_rl_library_overrides_supplements_registry_gaps():
    assert apply_rl_library_overrides("IsaacContrib-Assemble-Trocar-G129-Dex3", {}) == {"rlinf": ["PPO"]}


def test_format_presets_rst_keeps_release_backends_and_hides_aliases():
    formatted = format_presets_rst(
        {
            PresetTarget.PHYSICS: ["physx", "isaacsim_physx", "newton_mjwarp", "ovphysx"],
            PresetTarget.RENDERER: ["rtx", "isaacsim_rtx", "ovrtx"],
            PresetTarget.DOMAIN: ["isaacsim_physx", "rgb"],
        }
    )
    assert "``isaacsim_physx``" in formatted
    assert "``newton_mjwarp``" in formatted
    assert "``ovphysx``" in formatted
    assert "``isaacsim_rtx``" in formatted
    assert "``ovrtx``" in formatted
    assert "**presets=** ``rgb``" in formatted
    assert "``physx``" not in formatted
    assert "``rtx``" not in formatted


@pytest.mark.parametrize(
    "task_name, expected",
    [
        ("IsaacContrib-AutoMate-Assembly-Direct", {"||": ["ovphysx"]}),
        ("Isaac-Lift-Soft-Franka", {"||": ["tetrahedralization"]}),
    ],
)
def test_collect_environment_doc_rows_includes_required_extras(task_name, expected):
    row = collect_environment_doc_rows([gym.spec(task_name)])[0]
    rendered = render_environment_browser_task_rows([row])
    browser_row = json.loads(rendered.splitlines()[1].strip().removesuffix(","))
    assert expected.items() <= browser_row[8].items()


def test_environment_browser_training_checkpoint_requirement():
    row = collect_environment_doc_rows([gym.spec("Isaac-Velocity-Rough-G1-Depth-Student")])[0]
    rendered = render_environment_browser_task_rows([row])
    browser_row = json.loads(rendered.splitlines()[1].strip().removesuffix(","))
    assert browser_row[9] == ["rsl_rl"]


def test_environment_browser_rows_include_mappo_as_the_skrl_default():
    rendered = render_environment_browser_task_rows(
        [
            EnvironmentDocRow(
                task_name="Isaac-Multi-Agent-Direct",
                rl_libraries={"skrl": ["PPO", "IPPO", "MAPPO"]},
                presets=None,
            )
        ]
    )
    assert '["Isaac-Multi-Agent-Direct", "skrl", "", "", "", "", {}, {"skrl": "MAPPO"}]' in rendered


def test_collect_environment_browser_preview_images_preserves_generated_assignments():
    content = (
        f"{ENVIRONMENT_BROWSER_TASKS_START_MARKER}\n"
        'const taskRows = [\n    ["Isaac-Cartpole", "rsl_rl", "newton_mjwarp", "", "", '
        '"tasks/classic/cartpole.jpg"],\n];\n'
        f"{ENVIRONMENT_BROWSER_TASKS_END_MARKER}\n"
    )
    assert collect_environment_browser_preview_images(content) == {"Isaac-Cartpole": "tasks/classic/cartpole.jpg"}


def test_patch_environment_browser_rejects_markers_around_non_generated_code():
    original = (
        f"{ENVIRONMENT_BROWSER_TASKS_START_MARKER}\n"
        "const taskRows = [];\n"
        "const preserved = true;\n"
        f"{ENVIRONMENT_BROWSER_TASKS_END_MARKER}\n"
    )
    with pytest.raises(ValueError, match="only the generated taskRows array"):
        patch_environment_browser_javascript(original, "const taskRows = [];")
