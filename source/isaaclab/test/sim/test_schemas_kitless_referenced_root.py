# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Fixing a referenced articulation root link with pure USD, without Isaac Sim."""

import pathlib

import pytest

newton_usd_schemas = pytest.importorskip("newton_usd_schemas")

from pxr import Plug, Sdf, Usd, UsdGeom, UsdPhysics

# pxr is imported before isaaclab exposes the schemas, so register them before the registry is built
Plug.Registry().RegisterPlugins(str(pathlib.Path(newton_usd_schemas.__file__).parent))

from isaaclab.sim.schemas import schemas, schemas_cfg  # noqa: E402

pytestmark = pytest.mark.kitless


def test_fix_root_link_relocates_referenced_newton_root(tmp_path):
    """Relocating a root whose Newton properties live in a referenced layer must not raise.

    Converted assets carry the articulation root in the referenced layer, which the edit target
    cannot remove opinions from; the former root must still end up without a Newton value.
    """
    asset_path = str(tmp_path / "robot.usda")
    asset = Usd.Stage.CreateNew(asset_path)
    asset.SetDefaultPrim(UsdGeom.Xform.Define(asset, "/Robot").GetPrim())
    base = UsdGeom.Xform.Define(asset, "/Robot/base").GetPrim()
    UsdPhysics.RigidBodyAPI.Apply(base)
    UsdPhysics.ArticulationRootAPI.Apply(base)
    base.AddAppliedSchema("NewtonArticulationRootAPI")
    base.CreateAttribute("newton:selfCollisionEnabled", Sdf.ValueTypeNames.Bool).Set(False)
    asset.Save()
    stage = Usd.Stage.CreateInMemory()
    stage.DefinePrim("/World/Robot").GetReferences().AddReference(asset_path)

    with pytest.warns(DeprecationWarning):
        schemas.modify_articulation_root_properties(
            "/World/Robot/base", schemas_cfg.ArticulationRootBaseCfg(fix_root_link=True), stage=stage
        )

    root = stage.GetPrimAtPath("/World/Robot/base")
    parent = stage.GetPrimAtPath("/World/Robot")
    assert parent.GetAttribute("newton:selfCollisionEnabled").Get() is False
    assert "NewtonArticulationRootAPI" in parent.GetAppliedSchemas()
    assert root.GetAttribute("newton:selfCollisionEnabled").Get() is None
    assert "NewtonArticulationRootAPI" not in root.GetAppliedSchemas()
