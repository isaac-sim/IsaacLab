# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import pytest

from pxr import Usd, UsdGeom, UsdPhysics, UsdShade

from isaaclab.sim import MjcfFileCfg, UsdFileCfg, use_stage
from isaaclab.sim.spawners.from_files.from_files import spawn_from_usd_file
from isaaclab.sim.spawners.materials.physics_materials_cfg import UsdPhysicsRigidBodyMaterialCfg

pytestmark = pytest.mark.kitless


@pytest.mark.parametrize("cfg_type", [UsdFileCfg, MjcfFileCfg])
def test_file_override_uninstances_colliders(tmp_path, cfg_type):
    """Converted assets honor ``make_uninstanceable`` so overrides can author on their instanced prims."""
    asset_path = str(tmp_path / "asset.usda")
    asset = Usd.Stage.CreateNew(asset_path)
    asset.SetDefaultPrim(UsdGeom.Xform.Define(asset, "/Robot").GetPrim())
    UsdPhysics.CollisionAPI.Apply(UsdGeom.Cube.Define(asset, "/Prototypes/body/geom").GetPrim())
    body = asset.DefinePrim("/Robot/body")
    body.GetReferences().AddInternalReference("/Prototypes/body")
    body.SetInstanceable(True)
    asset.Save()
    stage = Usd.Stage.CreateInMemory()

    cfg = cfg_type(make_uninstanceable=True, physics_material=UsdPhysicsRigidBodyMaterialCfg(static_friction=0.73))
    with use_stage(stage):
        spawn_from_usd_file("/World/Robot", asset_path, cfg)

    geom = stage.GetPrimAtPath("/World/Robot/body/geom")
    assert geom.IsValid()
    assert not geom.IsInstanceProxy()
    assert not stage.GetPrimAtPath("/World/Robot/body").IsInstance()
    material = stage.GetPrimAtPath("/World/Robot/material")
    bound, _ = UsdShade.MaterialBindingAPI(geom).ComputeBoundMaterial(materialPurpose="physics")
    assert bound.GetPath() == material.GetPath()
    assert material.GetAttribute("physics:staticFriction").Get() == pytest.approx(0.73)
