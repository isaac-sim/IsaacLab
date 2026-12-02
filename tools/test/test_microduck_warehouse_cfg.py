# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Configuration-only coverage for the warehouse demo's explicit OVRTX variants."""

import runpy
import sys
from pathlib import Path

import pytest

from isaaclab_tasks.utils.hydra import resolve_presets


@pytest.mark.parametrize("renderer", ["ovrtx", "ovrtx_minimal"])
def test_warehouse_minimal_startup_preserves_shadows(monkeypatch, renderer):
    """The optimized selection keeps the demo lighting, while the ordinary selection stays unrestricted."""
    script = Path(__file__).resolve().parents[2] / "examples/demos/microduck_warehouse.py"
    monkeypatch.setattr(sys, "argv", [str(script)])
    cfg_cls = runpy.run_path(str(script))["WarehouseDemoCfg"]

    cfg = resolve_presets(cfg_cls(), selected=(renderer, "minimal"))

    assert cfg.scene.camera.data_types == ["simple_shading_full_mdl"]
    assert cfg.scene.camera.renderer_cfg.minimal_only is (renderer == "ovrtx_minimal")
    assert cfg.scene.camera.renderer_cfg.enable_shadows is True
