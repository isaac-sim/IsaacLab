# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Regression tests for world fixed joints and articulation-root relocation with pure USD.

These tests run on an in-memory USD stage and intentionally do NOT launch Isaac Sim /
Kit. :func:`create_world_fixed_joint` is the single fixed-root-link authoring path for
every backend, so passing here also covers kitless backends (e.g. Newton) where
``omni.physx`` is unavailable.
"""

import math

import pytest

from isaaclab.physics import PhysicsManager
from isaaclab.sim.schemas import schemas, schemas_cfg
from isaaclab.sim.schemas.backend_hooks import register_articulation_root_companion
from isaaclab.sim.schemas.schemas import create_world_fixed_joint
from isaaclab.sim.utils.queries import find_global_fixed_joint_prim

# Isaac Lab exposes optional schema plugins before USD builds its registry.
# isort: split
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics

pytestmark = pytest.mark.kitless


def _make_root_prim(stage: Usd.Stage, path: str, translation: tuple[float, float, float]) -> Usd.Prim:
    """Create an xform articulation-root prim with a rigid body and a world translation."""
    xform = UsdGeom.Xform.Define(stage, path)
    xform.AddTranslateOp().Set(Gf.Vec3d(*translation))
    prim = xform.GetPrim()
    UsdPhysics.ArticulationRootAPI.Apply(prim)
    UsdPhysics.RigidBodyAPI.Apply(prim)
    return prim


def _find_fixed_joint(stage: Usd.Stage) -> UsdPhysics.FixedJoint | None:
    """Return the first ``UsdPhysics.FixedJoint`` authored on the stage."""
    for prim in stage.Traverse():
        if prim.IsA(UsdPhysics.FixedJoint):
            return UsdPhysics.FixedJoint(prim)
    return None


def test_create_world_fixed_joint_authors_world_anchored_joint():
    """Authoring must materialize a ``UsdPhysics.FixedJoint`` anchored to the world.

    A world-attached fixed joint targets only ``body1`` (the root link), leaving ``body0``
    empty, and anchors ``localPos0`` at the root link's world translation.
    """
    stage = Usd.Stage.CreateInMemory()
    prim = _make_root_prim(stage, "/World/Robot", translation=(1.0, 2.0, 3.0))

    create_world_fixed_joint(prim, stage)

    joint = _find_fixed_joint(stage)
    assert joint is not None, "no UsdPhysics.FixedJoint was authored"
    # world-attached joint: body0 empty, body1 -> root link
    assert joint.GetBody0Rel().GetTargets() == []
    assert joint.GetBody1Rel().GetTargets() == [prim.GetPath()]
    # localPos0 anchors the joint at the root link's world pose
    local_pos0 = joint.GetLocalPos0Attr().Get()
    assert math.isclose(local_pos0[0], 1.0) and math.isclose(local_pos0[1], 2.0) and math.isclose(local_pos0[2], 3.0)
    # the joint must be effectively unbreakable
    assert joint.GetBreakForceAttr().Get() > 1e37
    assert joint.GetBreakTorqueAttr().Get() > 1e37


def test_create_world_fixed_joint_skips_instanceable_root():
    """The joint must be authored on a writable ancestor when the root prim is instanceable.

    Instanceable/instance-proxy/prototype prims are not authorable, so the joint prim must
    be created under the first writable ancestor rather than under the instanceable root.
    """
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.Xform.Define(stage, "/World")
    prim = _make_root_prim(stage, "/World/Robot", translation=(0.0, 0.0, 0.0))
    prim.SetInstanceable(True)
    assert prim.IsInstanceable()

    create_world_fixed_joint(prim, stage)

    joint = _find_fixed_joint(stage)
    assert joint is not None, "no UsdPhysics.FixedJoint was authored"
    # the joint prim must not be parented under the instanceable root
    joint_path = joint.GetPrim().GetPath().pathString
    assert not joint_path.startswith("/World/Robot/"), f"joint authored under instanceable root: {joint_path}"
    # it still targets the root link
    assert joint.GetBody1Rel().GetTargets() == [prim.GetPath()]


@pytest.mark.parametrize(
    "joint_type, world_endpoint, found",
    [
        (UsdPhysics.FixedJoint, "/Robot", True),
        (UsdPhysics.FixedJoint, "/Other/rigid", False),
        (UsdPhysics.FixedJoint, "/Other/static", False),
        (UsdPhysics.Joint, "/Robot", False),
    ],
    ids=["mjcf_fix_base", "rigid_body", "static_collider", "generic_joint"],
)
def test_find_global_fixed_joint_prim_below_root(joint_type, world_endpoint, found):
    """A fixed joint below the root that welds it to a non-rigid prim attaches it to the world.

    MJCF assets converted with ``fix_base`` target the asset Xform as the world side; joints to
    rigid bodies or static colliders and generic D6 joints stay internal.
    """
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.Xform.Define(stage, "/Robot")
    root = UsdGeom.Xform.Define(stage, "/Robot/palm").GetPrim()
    UsdPhysics.RigidBodyAPI.Apply(root)
    UsdPhysics.RigidBodyAPI.Apply(UsdGeom.Xform.Define(stage, "/Other/rigid").GetPrim())
    UsdPhysics.CollisionAPI.Apply(UsdGeom.Xform.Define(stage, "/Other/static").GetPrim())
    joint = joint_type.Define(stage, "/Robot/palm/root_joint")
    joint.CreateBody0Rel().SetTargets([world_endpoint])
    joint.CreateBody1Rel().SetTargets([root.GetPath()])

    result = find_global_fixed_joint_prim("/Robot/palm", stage=stage)

    assert (result.GetPath() if result else None) == (joint.GetPath() if found else None)


@pytest.mark.parametrize("legacy_writer, referenced", [(True, False), (False, True)])
def test_articulation_root_relocation_preserves_properties(tmp_path, legacy_writer, referenced):
    """Both writers move complete property specs and clear the former root, including referenced opinions."""
    pytest.importorskip("newton_usd_schemas")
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
