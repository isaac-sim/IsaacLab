# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Newton collider adaptation of the assemble trocar assets."""

from pxr import Usd, UsdGeom, UsdPhysics

from isaaclab_tasks.contrib.assemble_trocar.config.assemble_trocar_assets import _expand_merged_mesh_colliders


def test_instanced_collider_moves_onto_meshes_in_nested_instances():
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.Mesh.Define(stage, "/Meshes/a")
    meshes = stage.DefinePrim("/Collisions/meshes")
    meshes.GetReferences().AddInternalReference("/Meshes")
    meshes.SetInstanceable(True)
    collider = stage.DefinePrim("/Robot/link/collisions")
    collider.GetReferences().AddInternalReference("/Collisions")
    UsdPhysics.CollisionAPI.Apply(collider)
    collider.SetInstanceable(True)

    assert _expand_merged_mesh_colliders(stage, "/Robot") == 1
    assert not collider.HasAPI(UsdPhysics.CollisionAPI)
    assert stage.GetPrimAtPath("/Robot/link/collisions/meshes/a").HasAPI(UsdPhysics.CollisionAPI)
