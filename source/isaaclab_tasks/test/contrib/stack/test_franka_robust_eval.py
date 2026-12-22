# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import random
from types import SimpleNamespace

import torch

from pxr import Usd, UsdLux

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
