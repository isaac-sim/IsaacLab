# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Newton collider adaptation of the assemble trocar assets."""

import pytest

from pxr import Usd, UsdGeom, UsdPhysics

from isaaclab_tasks.contrib.assemble_trocar.config.assemble_trocar_assets import _expand_merged_mesh_colliders


@pytest.mark.parametrize("instanced", ["collider", "link", "meshes"])
def test_merged_collider_moves_onto_meshes_inside_instances(instanced):
    """A collider Xform's API moves onto its meshes whether its link, itself, or its meshes are instanced."""
    meshes = Usd.Stage.CreateInMemory()
    meshes.SetDefaultPrim(UsdGeom.Xform.Define(meshes, "/Meshes").GetPrim())
    for name in ("a", "b"):
        UsdGeom.Mesh.Define(meshes, f"/Meshes/{name}")
    geometry = Usd.Stage.CreateInMemory()
    geometry.SetDefaultPrim(UsdGeom.Xform.Define(geometry, "/Collisions").GetPrim())
    group = geometry.DefinePrim("/Collisions/group")
    group.GetReferences().AddReference(meshes.GetRootLayer().identifier)
    group.SetInstanceable(instanced == "meshes")
    link = Usd.Stage.CreateInMemory()
    link.SetDefaultPrim(UsdGeom.Xform.Define(link, "/Link").GetPrim())
    collider = link.DefinePrim("/Link/collisions")
    collider.GetReferences().AddReference(geometry.GetRootLayer().identifier)
    UsdPhysics.CollisionAPI.Apply(collider)
    collider.SetInstanceable(instanced == "collider")

    stage = Usd.Stage.CreateInMemory()
    robot = stage.DefinePrim("/Robot/hand_palm_link")
    robot.GetReferences().AddReference(link.GetRootLayer().identifier)
    robot.SetInstanceable(instanced == "link")

    assert _expand_merged_mesh_colliders(stage, "/Robot") == 2

    target = stage.GetPrimAtPath("/Robot/hand_palm_link/collisions")
    assert not target.HasAPI(UsdPhysics.CollisionAPI)
    for name in ("a", "b"):
        assert stage.GetPrimAtPath(f"/Robot/hand_palm_link/collisions/group/{name}").HasAPI(UsdPhysics.CollisionAPI)
