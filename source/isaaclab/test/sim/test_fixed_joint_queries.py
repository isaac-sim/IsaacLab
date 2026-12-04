# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""World-joint discovery on in-memory USD stages, without a simulation runtime."""

import pytest

from pxr import Usd, UsdGeom, UsdPhysics

from isaaclab.sim.schemas import ArticulationRootBaseCfg, modify_articulation_root_properties
from isaaclab.sim.utils.queries import find_global_fixed_joint_prim

pytestmark = pytest.mark.unit


@pytest.fixture
def fixed_base_stage():
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.Xform.Define(stage, "/Robot")
    root = UsdGeom.Xform.Define(stage, "/Robot/Geometry/palm").GetPrim()
    UsdPhysics.RigidBodyAPI.Apply(root)
    UsdPhysics.ArticulationRootAPI.Apply(root)
    joint = UsdPhysics.FixedJoint.Define(stage, "/Robot/Geometry/palm/PhysicsFixedJoint")
    joint.CreateBody0Rel().SetTargets(["/Robot"])
    joint.CreateBody1Rel().SetTargets([root.GetPath()])
    return stage, root, joint


def test_fix_root_link_reuses_mjcf_world_attachment(fixed_base_stage):
    """Fixing an already welded MJCF root re-enables its joint without adding another."""
    stage, root, joint = fixed_base_stage
    joint.CreateJointEnabledAttr(False)
    for _ in range(2):
        with pytest.warns(DeprecationWarning, match="modify_articulation_root_properties"):
            modify_articulation_root_properties(
                str(root.GetPath()), ArticulationRootBaseCfg(fix_root_link=True), stage=stage
            )
        assert joint.GetJointEnabledAttr().Get() is True
        assert [prim.GetPath() for prim in stage.Traverse() if prim.IsA(UsdPhysics.Joint)] == [joint.GetPath()]
        assert root.HasAPI(UsdPhysics.ArticulationRootAPI)

    joint.GetJointEnabledAttr().Set(False)
    assert find_global_fixed_joint_prim(root.GetPath(), stage=stage).GetPath() == joint.GetPath()
    assert find_global_fixed_joint_prim(root.GetPath(), check_enabled_only=True, stage=stage) is None


@pytest.mark.parametrize("endpoint", ["rigid", "rigid_child", "static", "static_child", "generic"])
def test_find_world_joint_preserves_internal_attachments(fixed_base_stage, endpoint):
    """Authored body pairs and generic D6 joints are not mistaken for world welds."""
    stage, root, joint = fixed_base_stage
    if endpoint == "generic":
        path = joint.GetPath()
        stage.RemovePrim(path)
        joint = UsdPhysics.Joint.Define(stage, path)
        joint.CreateBody0Rel().SetTargets(["/Robot"])
        joint.CreateBody1Rel().SetTargets([root.GetPath()])
    else:
        other = UsdGeom.Xform.Define(stage, "/Other").GetPrim()
        if endpoint.startswith("rigid"):
            UsdPhysics.RigidBodyAPI.Apply(other)
        else:
            UsdPhysics.CollisionAPI.Apply(other)
        target = UsdGeom.Xform.Define(stage, "/Other/child").GetPrim() if endpoint.endswith("child") else other
        joint.GetBody0Rel().SetTargets([target.GetPath()])

    assert find_global_fixed_joint_prim(root.GetPath(), stage=stage) is None
    if endpoint == "generic":
        joint.GetBody0Rel().ClearTargets(True)
        assert find_global_fixed_joint_prim(root.GetPath(), stage=stage).GetPath() == joint.GetPath()
