# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for :class:`TerrainImporterCfg` defaults that need no simulator."""

import pytest

from isaaclab.sim import PreviewSurfaceCfg
from isaaclab.terrains import TerrainImporterCfg

pytestmark = pytest.mark.pr


def test_visual_material_defaults():
    """Resolves omitted visual materials by terrain type while preserving an explicit None."""
    generator_cfg = TerrainImporterCfg(prim_path="/World/generated")
    assert isinstance(generator_cfg.visual_material, PreviewSurfaceCfg)
    assert generator_cfg.visual_material.diffuse_color == (0.0, 0.0, 0.0)

    plane_cfg = TerrainImporterCfg(prim_path="/World/plane", terrain_type="plane")
    assert plane_cfg.visual_material is None

    unmaterialized_generator_cfg = TerrainImporterCfg(
        prim_path="/World/unmaterialized", terrain_type="generator", visual_material=None
    )
    assert unmaterialized_generator_cfg.visual_material is None
