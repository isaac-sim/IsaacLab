# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import pytest

from pxr import Usd, UsdGeom

from isaaclab.sim import MjcfFileCfg, UrdfFileCfg, use_stage
from isaaclab.sim.spawners.from_files.from_files import spawn_from_usd_file

pytestmark = pytest.mark.kitless


@pytest.mark.parametrize("cfg_type", [MjcfFileCfg, UrdfFileCfg])
def test_converted_asset_make_uninstanceable(tmp_path, cfg_type):
    """Converted assets honor ``make_uninstanceable`` so overrides can author on their instanced prims."""
    asset_path = str(tmp_path / "asset.usda")
    asset = Usd.Stage.CreateNew(asset_path)
    asset.SetDefaultPrim(UsdGeom.Xform.Define(asset, "/Robot").GetPrim())
    UsdGeom.Cube.Define(asset, "/Prototypes/body/geom")
    body = asset.DefinePrim("/Robot/body")
    body.GetReferences().AddInternalReference("/Prototypes/body")
    body.SetInstanceable(True)
    asset.Save()
    stage = Usd.Stage.CreateInMemory()

    with use_stage(stage):
        spawn_from_usd_file("/World/Robot", asset_path, cfg_type(asset_path="unused", make_uninstanceable=True))

    assert not stage.GetPrimAtPath("/World/Robot/body/geom").IsInstanceProxy()
