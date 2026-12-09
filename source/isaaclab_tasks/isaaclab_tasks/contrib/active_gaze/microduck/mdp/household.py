# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Household objects to stand on a floor, and the kitchen they stand in."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

import isaaclab.sim as sim_utils
from isaaclab.sim.spawners.shapes.shapes import spawn_geom_from_prim_type
from isaaclab.sim.utils import clone, create_prim, get_current_stage
from isaaclab.utils import configclass
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR, ISAACLAB_NUCLEUS_DIR, retrieve_file_path

if TYPE_CHECKING:
    from pxr import Usd

YCB_DIR = f"{ISAAC_NUCLEUS_DIR}/Props/YCB/Axis_Aligned"
"""The YCB objects on the Nucleus server."""

KITCHEN_USD = f"{ISAACLAB_NUCLEUS_DIR}/Environments/RizonSharpaCoffee/kitchen.usda"
"""An L-shaped kitchen: a room of 5.7 m by 5.2 m with cabinets along two walls and a fridge."""

KITCHEN_FLOOR_HEIGHT = -0.75
"""Height of the kitchen's floor in its own frame [m]; its worktops are near zero."""

KITCHEN_FREE_FLOOR = ((-1.2, 3.4), (-3.05, 1.3))
"""The x and y ranges of the kitchen's open floor in its own frame [m]: between the cabinets and the walls."""


def _strip_physics(prim: Usd.Prim) -> None:
    """Remove every physics schema an asset applied to a prim."""
    for api in prim.GetAppliedSchemas():
        if api.startswith(("Physics", "Physx")):
            schema, separator, instance = api.partition(":")
            if separator:
                prim.RemoveAPI(schema, instance)
            else:
                prim.RemoveAPI(schema)


def _localize_packaged_textures(prim: Usd.Prim) -> None:
    """Point a shader's textures that sit inside a USDZ package at a local copy of the package.

    The Newton Warp renderer reads textures from files and cannot open a package served over HTTP.
    """
    from pxr import Ar, Sdf, UsdShade

    if not prim.IsA(UsdShade.Shader):
        return
    for attribute in prim.GetAttributes():
        if attribute.GetTypeName() != Sdf.ValueTypeNames.Asset:
            continue
        value = attribute.Get()
        if value is None:
            continue
        path = value.resolvedPath or value.path
        if Ar.IsPackageRelativePath(path):
            package, member = Ar.SplitPackageRelativePathOuter(path)
            attribute.Set(Sdf.AssetPath(Ar.JoinPackageRelativePath(retrieve_file_path(package), member)))


def _block_malformed_normals(prim: Usd.Prim) -> None:
    """Repair a mesh whose ``primvars:normals`` holds the normals' interpolation and not normals.

    The kitchen's meshes carry a token such as "faceVarying" there. Newton's importer reads that primvar before the
    mesh's own normals and fails on it, and then takes the mesh's normals as one per vertex. The token is moved to
    where the interpolation belongs.
    """
    from pxr import UsdGeom

    attribute = prim.GetAttribute("primvars:normals")
    if not (attribute and attribute.HasValue()):
        return
    if str(attribute.GetTypeName()).startswith(("normal3", "vector3", "float3", "double3")):
        return
    tokens = attribute.Get()
    attribute.Block()
    if tokens and prim.IsA(UsdGeom.Mesh):
        UsdGeom.Mesh(prim).SetNormalsInterpolation(tokens[0])


@clone
def spawn_household_object(
    prim_path: str,
    cfg: HouseholdObjectCfg,
    translation: tuple[float, float, float] | None = None,
    orientation: tuple[float, float, float, float] | None = None,
    **kwargs,
) -> Usd.Prim:
    """Create a rigid body that carries a household object's visible geometry.

    The body's origin is over the middle of the object's footprint, ``cfg.rest_height`` above its lowest point, so a
    body at that height stands on the floor. The body's only collider is a small sphere at its origin, clear of the
    floor; whatever physics the asset carries is removed.
    """
    from pxr import Usd, UsdGeom

    prim = spawn_geom_from_prim_type(prim_path, cfg, "Sphere", {"radius": cfg.radius}, translation, orientation)
    stage = get_current_stage()
    # The sphere is only there to give the body a shape; the object is what a camera should see.
    UsdGeom.Imageable(stage.GetPrimAtPath(f"{prim_path}/geometry/mesh")).MakeInvisible()
    holder = create_prim(f"{prim_path}/geometry/object", stage=stage)
    # The YCB assets that stand have their tops along -y: a quarter turn about x stands them upright.
    turn = (-(2**-0.5), 0.0, 0.0, 2**-0.5) if cfg.top_axis == "-Y" else (0.0, 0.0, 0.0, 1.0)
    create_prim(f"{prim_path}/geometry/object/upright", orientation=turn, stage=stage)
    sim_utils.spawn_from_usd(
        f"{prim_path}/geometry/object/upright/asset",
        sim_utils.UsdFileCfg(usd_path=cfg.usd_path, make_uninstanceable=True),
    )
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
    bounds = cache.ComputeUntransformedBound(holder).ComputeAlignedRange()
    if bounds.IsEmpty():
        raise ValueError(f"The household asset has no geometry: {cfg.usd_path}")
    centre, low = bounds.GetMidpoint(), bounds.GetMin()
    xform = UsdGeom.Xformable(holder)
    xform.ClearXformOpOrder()
    xform.AddTranslateOp().Set((-centre[0], -centre[1], -low[2] - cfg.rest_height))
    for child in Usd.PrimRange(holder):
        _localize_packaged_textures(child)
        _strip_physics(child)
    return prim


def footprint_half_extents(prim_path: str) -> tuple[float, float]:
    """Half the length of a spawned household object's bounding box along its body's x and y axes [m].

    Args:
        prim_path: Path of the object's body, or an expression that matches the bodies of its copies.
    """
    from pxr import Usd, UsdGeom

    prim = sim_utils.find_first_matching_prim(prim_path)
    if prim is None:
        raise ValueError(f"No household object is spawned at {prim_path}")
    holder = prim.GetStage().GetPrimAtPath(f"{prim.GetPath()}/geometry/object")
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
    size = cache.ComputeUntransformedBound(holder).ComputeAlignedRange().GetSize()
    return size[0] / 2.0, size[1] / 2.0


@configclass
class HouseholdObjectCfg(sim_utils.SphereCfg):
    """A household object as a kinematic body: something to look at and walk up to, not to push."""

    func: Callable | str = "{DIR}.household:spawn_household_object"
    usd_path: str = ""
    """USD file of the object."""
    top_axis: str = "Z"
    """Axis of the asset that points up when the object stands as it does in a home, "-Y" or "Z"."""
    radius: float = 0.005
    """Radius of the invisible sphere that is the body's only collider [m]."""
    rest_height: float = 0.03
    """Height of the body's origin above the object's lowest point [m]: where the body rests on a floor. It keeps the
    collider far enough from the floor that the two make no contact."""
    rigid_props: sim_utils.UsdPhysicsRigidBodyCfg = sim_utils.UsdPhysicsRigidBodyCfg(kinematic_enabled=True)
    collision_props: sim_utils.UsdPhysicsCollisionCfg = sim_utils.UsdPhysicsCollisionCfg(collision_enabled=True)


def _ycb(file: str, top_axis: str = "-Y") -> HouseholdObjectCfg:
    return HouseholdObjectCfg(usd_path=f"{YCB_DIR}/{file}.usd", top_axis=top_axis)


HOUSEHOLD_OBJECTS = {
    # YCB objects at their real sizes. Their order is their identity: the policy is told what to reach as an index
    # into it. The assets' tops point along -y; the few that rest flat are left lying.
    "mug": _ycb("025_mug"),
    "banana": _ycb("011_banana", top_axis="Z"),
    "mustard_bottle": _ycb("006_mustard_bottle"),
    "cracker_box": _ycb("003_cracker_box"),
    "bowl": _ycb("024_bowl"),
    "power_drill": _ycb("035_power_drill", top_axis="Z"),
    "soup_can": _ycb("005_tomato_soup_can"),
    "bleach": _ycb("021_bleach_cleanser"),
    "sugar_box": _ycb("004_sugar_box"),
    "pitcher": _ycb("019_pitcher_base"),
    "tuna_can": _ycb("007_tuna_fish_can"),
    "master_chef_can": _ycb("002_master_chef_can"),
    "foam_brick": _ycb("061_foam_brick", top_axis="Z"),
    "pudding_box": _ycb("008_pudding_box"),
    "marker": _ycb("040_large_marker", top_axis="Z"),
    "clamp": _ycb("051_large_clamp", top_axis="Z"),
}
"""The kinds of household object of the tasks, by name."""


@clone
def spawn_kitchen(
    prim_path: str,
    cfg: KitchenCfg,
    translation: tuple[float, float, float] | None = None,
    orientation: tuple[float, float, float, float] | None = None,
    **kwargs,
) -> Usd.Prim:
    """Load the kitchen as scenery: no physics, and without the parts named in ``cfg.hidden``.

    The kitchen hangs under a parent that takes the pose, so the placement its own file gives its root is kept and
    :data:`KITCHEN_FLOOR_HEIGHT` and :data:`KITCHEN_FREE_FLOOR` hold in the parent's frame.
    """
    from pxr import Usd

    stage = get_current_stage()
    prim = create_prim(prim_path, translation=translation, orientation=orientation, stage=stage)
    sim_utils.spawn_from_usd(
        f"{prim_path}/asset", sim_utils.UsdFileCfg(usd_path=cfg.usd_path, make_uninstanceable=True)
    )
    for name in cfg.hidden:
        part = stage.GetPrimAtPath(f"{prim_path}/asset/{name}")
        if not part.IsValid():
            raise ValueError(f"The kitchen has no part named {name}")
        part.SetActive(False)
    for child in Usd.PrimRange(prim):
        _localize_packaged_textures(child)
        _strip_physics(child)
        _block_malformed_normals(child)
    return prim


@configclass
class KitchenCfg(sim_utils.UsdFileCfg):
    """The kitchen as scenery for a robot on its floor."""

    func: Callable | str = "{DIR}.household:spawn_kitchen"
    usd_path: str = KITCHEN_USD
    hidden: tuple[str, ...] = (
        # The ceiling and what hangs from it: the scene's sun lights the room from above.
        "KitchenRoom/Ceiling",
        "RectLight_001_Fixture",
        "RectLight_002_Fixture",
        "RectLight_003_Fixture",
        "RectLight_004_Fixture",
        "PendantLightRow",
        "PendantLightRow_Bulb_0_Fixture",
        "PendantLightRow_Bulb_1_Fixture",
        "PendantLightRow_Bulb_2_Fixture",
        # The kitchen's own lights and cameras: the scene brings its own.
        "OutsideEnvironment",
        "DiskLight",
        "DiskLight_01",
        "DiskLight_02",
        "RoomFill",
        "Corner_sw",
        "Corner_se",
        "Corner_nw",
        "Corner_ne",
        "Sink_detail",
        "Top_down",
    )
    """Parts of the kitchen that are left out, by their path under its root."""
