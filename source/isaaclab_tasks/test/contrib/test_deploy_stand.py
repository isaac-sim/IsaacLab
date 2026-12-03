# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Deploy task stands must import their authored visual normals into Newton."""

import numpy as np
import pytest
from newton.usd import get_mesh

from pxr import Usd, UsdGeom

from isaaclab.sim import use_stage

from isaaclab_tasks.contrib.deploy.gear_assembly.gear_assembly_env_cfg import GearAssemblySceneCfg
from isaaclab_tasks.contrib.deploy.reach.reach_env_cfg import SceneCfg

pytestmark = pytest.mark.kitless


@pytest.mark.parametrize("asset_cfg", [SceneCfg().table, GearAssemblySceneCfg().stand], ids=["reach", "gear_assembly"])
def test_deploy_stand_visual_normals_import(asset_cfg):
    """Both task families spawn a stand whose normals describe the imported surface."""
    stage = Usd.Stage.CreateInMemory()
    with use_stage(stage):
        root = asset_cfg.spawn.func("/Stand", asset_cfg.spawn)

    visual = root.GetChild("Visuals").GetChild("Base")
    authored = UsdGeom.Mesh(visual)
    mesh = get_mesh(visual, load_normals=True, load_uvs=True, compute_inertia=False)
    assert len(mesh.normals) == len(mesh.vertices)
    assert np.isfinite(mesh.normals).all()
    assert len(mesh.indices) == len(authored.GetFaceVertexIndicesAttr().Get())
    assert root.GetChild("Collisions").IsInstance()
