# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import ast
import random
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from isaaclab_tasks.contrib.stack.config.franka.stack_ik_rel_visuomotor_env_cfg import FrankaCubeStackVisuomotorEnvCfg
from isaaclab_tasks.contrib.stack.mdp import stack_events


def _load_robust_eval_settings() -> tuple[str, ...]:
    """Read EVALUATION_SETTINGS from robust_eval.py without importing optional Linux-only robomimic."""
    root = next(
        (
            p
            for p in Path(__file__).resolve().parents
            if (p / "scripts/imitation_learning/robomimic/robust_eval.py").is_file()
        ),
        None,
    )
    if root is None:
        pytest.skip("test requires an Isaac Lab source checkout")
    tree = ast.parse((root / "scripts/imitation_learning/robomimic/robust_eval.py").read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "EVALUATION_SETTINGS":
                    return tuple(ast.literal_eval(node.value))
    raise AssertionError("EVALUATION_SETTINGS not found in robust_eval.py")


class _FakeAttribute:
    def __init__(self) -> None:
        self.value = None

    def Set(self, value) -> None:
        self.value = value


class _FakeLightPrim:
    def __init__(self) -> None:
        self.attrs: dict[str, _FakeAttribute] = {}

    def GetAttribute(self, name: str) -> _FakeAttribute:
        return self.attrs.setdefault(name, _FakeAttribute())


def _apply_lighting_setting(cfg: FrankaCubeStackVisuomotorEnvCfg, setting: str) -> dict[str, object]:
    prim = _FakeLightPrim()
    cfg.eval_mode = True
    cfg.eval_type = setting
    env = SimpleNamespace(cfg=cfg, scene={"light": SimpleNamespace(prim=prim)})
    stack_events.randomize_scene_lighting_domelight(env, torch.tensor([0]), **cfg.events.randomize_light.params)
    return {name: attr.value for name, attr in prim.attrs.items()}


def test_robust_eval_settings_match_active_visuomotor_randomization() -> None:
    """Every non-vanilla setting in robust_eval.py mutates the visuomotor scene relative to vanilla."""
    settings = _load_robust_eval_settings()
    assert "table_texture" not in settings
    assert "robot_texture" not in settings
    assert settings[0] == "vanilla"

    random.seed(0)
    cfg = FrankaCubeStackVisuomotorEnvCfg()
    assert not hasattr(cfg.events, "randomize_table_visual_material")
    assert not hasattr(cfg.events, "randomize_robot_arm_visual_texture")

    vanilla = _apply_lighting_setting(cfg, "vanilla")
    for setting in settings[1:]:
        state = _apply_lighting_setting(cfg, setting)
        changed = {k for k, v in state.items() if v != vanilla[k]}
        assert changed, f"robust_eval setting {setting!r} produced identical visual state to 'vanilla'"
        if setting == "all":
            assert changed == {"inputs:intensity", "inputs:color", "inputs:texture:file"}
