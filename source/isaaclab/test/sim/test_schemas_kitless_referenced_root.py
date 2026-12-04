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

from isaaclab.physics import PhysicsManager  # noqa: E402
from isaaclab.sim.schemas import schemas, schemas_cfg  # noqa: E402
from isaaclab.sim.schemas.backend_hooks import register_articulation_root_companion  # noqa: E402

pytestmark = pytest.mark.kitless


@pytest.mark.parametrize("legacy_writer", [True, False])
@pytest.mark.parametrize("referenced", [True, False])
def test_articulation_root_relocation_preserves_properties(tmp_path, legacy_writer, referenced):
    """Both writers move complete property specs and clear the former root, including referenced opinions."""
    asset_path = str(tmp_path / "robot.usda")
    asset = Usd.Stage.CreateNew(asset_path)
    asset.SetDefaultPrim(UsdGeom.Xform.Define(asset, "/Robot").GetPrim())
    base = UsdGeom.Xform.Define(asset, "/Robot/base").GetPrim()
    UsdPhysics.RigidBodyAPI.Apply(base)
    UsdPhysics.ArticulationRootAPI.Apply(base)
    base.AddAppliedSchema("NewtonArticulationRootAPI")
    base.CreateAttribute("newton:selfCollisionEnabled", Sdf.ValueTypeNames.Bool).Set(False)
    register_articulation_root_companion("NewtonArticulationRootAPI", "newton")
    base.AddAppliedSchema("NewtonCollisionAPI")
    base.CreateAttribute("newton:contactMargin", Sdf.ValueTypeNames.Float).Set(0.03)
    base.AddAppliedSchema("PhysxArticulationAPI")
    threshold = base.CreateAttribute("physxArticulation:sleepThreshold", Sdf.ValueTypeNames.Float)
    threshold.Set(0.1, Usd.TimeCode(1))
    threshold.Set(0.2, Usd.TimeCode(2))
    threshold.SetMetadata("documentation", "sampled threshold")
    threshold.AddConnection("/Robot/driver.output")
    base.CreateRelationship("physxArticulation:link").SetTargets(["/Robot/driver"])
    asset.Save()
    stage = Usd.Stage.CreateInMemory() if referenced else asset
    if referenced:
        stage.DefinePrim("/Robot").GetReferences().AddReference(asset_path)
    root = stage.GetPrimAtPath("/Robot/base")

    if legacy_writer:
        with pytest.warns(DeprecationWarning):
            schemas.modify_articulation_root_properties(
                "/Robot/base", schemas_cfg.ArticulationRootBaseCfg(fix_root_link=True), stage=stage
            )
    else:
        PhysicsManager.relocate_articulation_root(root, "PhysxArticulationAPI", "physxArticulation")

    parent = stage.GetPrimAtPath("/Robot")
    assert parent.GetAttribute("newton:selfCollisionEnabled").Get() is False
    assert "NewtonArticulationRootAPI" in parent.GetAppliedSchemas()
    assert root.GetAttribute("newton:selfCollisionEnabled").Get() is None
    assert "NewtonArticulationRootAPI" not in root.GetAppliedSchemas()
    moved = parent.GetAttribute(threshold.GetName())
    assert moved.GetTimeSamples() == [1, 2]
    assert [moved.Get(t) for t in (1, 2)] == pytest.approx([0.1, 0.2])
    assert moved.GetMetadata("documentation") == "sampled threshold"
    assert moved.GetConnections() == [Sdf.Path("/Robot/driver.output")]
    assert parent.GetRelationship("physxArticulation:link").GetTargets() == [Sdf.Path("/Robot/driver")]
    assert not root.GetRelationship("physxArticulation:link").GetTargets()
    old = root.GetAttribute(threshold.GetName())
    assert old.Get(1) is None and not old.GetConnections()
    assert root.HasAPI(UsdPhysics.RigidBodyAPI) and not parent.HasAPI(UsdPhysics.RigidBodyAPI)
    assert root.GetAttribute("newton:contactMargin").Get() == pytest.approx(0.03)
    assert not parent.GetAttribute("newton:contactMargin").HasAuthoredValue()
