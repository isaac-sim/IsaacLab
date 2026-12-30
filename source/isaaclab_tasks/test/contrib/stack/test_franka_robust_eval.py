# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import random
import runpy
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import torch

from pxr import Usd, UsdLux

from isaaclab.paths import ISAACLAB_ROOT

from isaaclab_tasks.contrib.stack.config.franka.stack_ik_rel_visuomotor_env_cfg import FrankaCubeStackVisuomotorEnvCfg
from isaaclab_tasks.contrib.stack.mdp.stack_events import LIGHTING_SETTINGS


def test_robust_eval_settings_match_active_visuomotor_randomization(monkeypatch):
    """Each lighting mode changes exactly its advertised USD attributes."""
    stage = Usd.Stage.CreateInMemory()
    light = UsdLux.DomeLight.Define(stage, "/Light")
    cfg = FrankaCubeStackVisuomotorEnvCfg()
    cfg.eval_mode = True
    env = SimpleNamespace(cfg=cfg, scene={"light": SimpleNamespace(prim=light.GetPrim())})
    event = cfg.events.randomize_light
    monkeypatch.setattr("isaaclab_tasks.contrib.stack.mdp.stack_events.random", random.Random(0))
    attrs = {
        "light_intensity": light.GetIntensityAttr(),
        "light_color": light.GetColorAttr(),
        "light_texture": light.GetTextureFileAttr(),
    }
    states = {}
    for setting in LIGHTING_SETTINGS:
        cfg.eval_type = setting
        event.func(env, torch.tensor([0]), **event.params)
        states[setting] = {key: attr.Get() for key, attr in attrs.items()}
    baseline = states.pop("vanilla")
    assert states.keys() == attrs.keys() | {"all"}
    for setting, state in states.items():
        changed = {key for key in attrs if state[key] != baseline[key]}
        assert changed == (attrs.keys() if setting == "all" else {setting})


def test_robust_eval_preserves_trials_per_setting(monkeypatch, tmp_path):
    """Completed trials stay readable under their lighting setting throughout evaluation."""
    script = ISAACLAB_ROOT / "scripts/imitation_learning/robomimic/robust_eval.py"
    (tmp_path / "model_epoch_100.pth").touch()
    args = ["--input_dir", str(tmp_path), "--log_dir", str(tmp_path), "--seeds", "0", "--num_rollouts", "2"]
    monkeypatch.setattr(sys, "argv", [str(script), *args])
    for name in ("robomimic", "robomimic.utils", "robomimic.utils.file_utils", "robomimic.utils.torch_utils"):
        monkeypatch.setitem(sys.modules, name, Mock())
    evaluate = runpy.run_path(str(script))["evaluate_models"]
    evaluate.__globals__["FileUtils"].policy_from_checkpoint.return_value = (None, None)
    monkeypatch.setattr("gymnasium.make", Mock())
    log = tmp_path / "results_seed_0"
    trials_on_disk = []

    def rollout(*args):
        trials_on_disk.append(log.read_text().count("] Trial "))
        return True, {}

    monkeypatch.setitem(evaluate.__globals__, "rollout", rollout)
    evaluate(None, None)

    assert trials_on_disk == list(range(2 * len(LIGHTING_SETTINGS)))
    sections = log.read_text().split("Evaluation setting: ")[1:]
    assert [section.splitlines()[0] for section in sections] == list(LIGHTING_SETTINGS)
    assert all(section.count("] Trial ") == 2 for section in sections)
