# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Shared collision preparation for the packing-table USD asset."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import MISSING
from typing import TYPE_CHECKING

from isaaclab.assets import AssetBaseCfg
from isaaclab.sim import UsdFileCfg
from isaaclab.utils import configclass

from .spawn_wrapping import wrap_spawn

if TYPE_CHECKING:
    from pxr import Usd


def _spawn_with_mesh_collisions(prim_path: str, cfg: PackingTableUsdFileCfg, *args, **kwargs) -> Usd.Prim:
    from pxr import Usd, UsdGeom, UsdPhysics

    import isaaclab.sim as sim_utils

    prim = cfg.original_spawn(prim_path, cfg, *args, **kwargs)
    stage = prim.GetStage()
    sim_utils.make_uninstanceable(str(prim.GetPath()), stage=stage)
    for child in list(Usd.PrimRange(prim)):
        if not child.HasAPI(UsdPhysics.MeshCollisionAPI) or child.IsA(UsdGeom.Gprim):
            continue
        approximation = UsdPhysics.MeshCollisionAPI(child).GetApproximationAttr().Get()
        child.RemoveAPI(UsdPhysics.MeshCollisionAPI)
        child.RemoveAPI(UsdPhysics.CollisionAPI)
        # Defining the copies edits the stage, so iterate over a snapshot of the meshes.
        for mesh in [mesh for mesh in Usd.PrimRange(child) if mesh.IsA(UsdGeom.Mesh)]:
            path = str(_define_collider_copy(mesh).GetPath())
            sim_utils.apply_collision_properties(
                path,
                [sim_utils.UsdPhysicsCollisionCfg(collision_enabled=True)],
                stage=stage,
                create_if_missing=True,
            )
            sim_utils.apply_mesh_collision_properties(
                path,
                [sim_utils.UsdPhysicsMeshCollisionCfg(mesh_approximation_name=approximation or "boundingCube")],
                stage=stage,
            )
    if cfg.physx_offsets:
        from isaaclab_isaacsim.sim.schemas import PhysxCollisionCfg

        sim_utils.apply_collision_properties(
            str(prim.GetPath()) + "/.*",
            [PhysxCollisionCfg(contact_offset=0.001, rest_offset=0.0)],
            stage=stage,
        )
    return prim


@configclass
class PackingTableUsdFileCfg(UsdFileCfg):
    """Declared spawn-time collision preparation for the packing-table asset."""

    original_spawn: Callable | str = MISSING
    physx_offsets: bool = False
    func: Callable | str = _spawn_with_mesh_collisions


def configure_packing_table_collisions(table_cfg: AssetBaseCfg, *, physx_offsets: bool = False) -> None:
    """Move the asset's non-geometric collision anchor onto collision copies of its meshes.

    The source USD attaches a bounding-cube collision approximation to an Xform.
    Both standalone backends need concrete geometry. Each mesh below that Xform
    gets a guide-purpose copy with the same geometry, local transform and
    approximation, and the common schema writers turn the copy into a collider.
    The authored meshes stay visual-only, so viewers that hide colliders on
    bodies with visual geometry, such as the Newton visualizer, still draw the
    table. The five bin colliders are left intact; no backend-specific cooking
    implementation is needed.
    """
    if table_cfg.spawn is None:
        return
    table_cfg.spawn = wrap_spawn(table_cfg.spawn, PackingTableUsdFileCfg, _spawn_with_mesh_collisions)
    table_cfg.spawn.physx_offsets = physx_offsets


def _define_collider_copy(mesh: Usd.Prim) -> Usd.Prim:
    """Define ``<mesh>_collider`` next to ``mesh``: a guide-purpose copy of its geometry and local transform."""
    from pxr import UsdGeom

    copy = UsdGeom.Mesh.Define(
        mesh.GetStage(), mesh.GetPath().GetParentPath().AppendChild(f"{mesh.GetName()}_collider")
    )
    for name in ("points", "faceVertexCounts", "faceVertexIndices", "orientation", "extent"):
        attribute = mesh.GetAttribute(name)
        if attribute and attribute.HasValue():
            copy.GetPrim().CreateAttribute(name, attribute.GetTypeName()).Set(attribute.Get())
    copy.AddTransformOp().Set(UsdGeom.Xformable(mesh).GetLocalTransformation())
    copy.CreatePurposeAttr(UsdGeom.Tokens.guide)
    return copy.GetPrim()
