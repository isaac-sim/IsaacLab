# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""USD cloning preserves hierarchy, authored overrides, and relationship targets; USD collision groups compose."""

from types import SimpleNamespace

import numpy as np
import pytest

from pxr import Sdf, Usd, UsdGeom, UsdPhysics

from isaaclab.assets import AssetBaseCfg
from isaaclab.cloner import ClonePlan, UsdReplicateContext, make_clone_plan, usd_replicate
from isaaclab.physics import CollisionGroupCfg
from isaaclab.physics.collision_filter import collision_memberships, compile_collision_filter, filters_collision
from isaaclab.physics.usd_collision_filter import (
    GENERATED_COLLISION_ROOT,
    assets_missing_usd_destinations,
    author_collider_groups,
    author_environment_isolation,
    requires_collider_groups,
)
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SpawnerCfg
from isaaclab.utils import validate


def test_usd_replicate_preserves_ancestors_and_relationships():
    """Noncontiguous copies define missing ancestors and rebase only targets inside the copied subtree."""
    stage = Usd.Stage.CreateInMemory()
    root = "/World/envs/env_0/Groceries/Object"
    for prefix in Sdf.Path(root).GetPrefixes():
        stage.DefinePrim(prefix, "Xform")
    stage.DefinePrim("/World/envs/env_2", "Xform")
    for prefix in Sdf.Path("/World/envs/env_7/Groceries").GetPrefixes():
        stage.DefinePrim(prefix, "Xform")
    layer = stage.GetRootLayer()
    source = Sdf.CreatePrimInLayer(layer, root + "/source")
    target = Sdf.CreatePrimInLayer(layer, root + "/target")
    Sdf.CreatePrimInLayer(layer, root + "/paint")
    Sdf.CreatePrimInLayer(layer, "/World/global")
    binding = Sdf.RelationshipSpec(source, "material:binding", custom=False)
    binding.targetPathList.explicitItems = [Sdf.Path(root + "/paint")]
    unrelated = Sdf.RelationshipSpec(source, "control:target", custom=False)
    unrelated.targetPathList.prependedItems = [Sdf.Path("/World/global")]
    output = Sdf.AttributeSpec(source, "output", Sdf.ValueTypeNames.Float)
    input_attribute = Sdf.AttributeSpec(target, "input", Sdf.ValueTypeNames.Float)
    input_attribute.connectionPathList.explicitItems = [output.path]
    joint = Sdf.CreatePrimInLayer(layer, root + "/joint")
    body = Sdf.RelationshipSpec(joint, "physics:body1", custom=False)
    body.targetPathList.explicitItems = [Sdf.Path(root + "/target")]

    template = "/World/envs/env_{}/Groceries/Object"
    usd_replicate(stage, [root], [template], np.asarray([0, 2, 7], dtype=np.int64))

    for world in (0, 2, 7):
        destination = template.format(world)
        assert stage.GetPrimAtPath(destination).IsDefined()
        assert stage.GetPrimAtPath(destination).GetParent().IsDefined()
        binding_path = destination + "/source.material:binding"
        assert layer.GetRelationshipAtPath(binding_path).targetPathList.explicitItems == [destination + "/paint"]
        assert stage.GetRelationshipAtPath(binding_path).GetTargets() == [destination + "/paint"]
        unrelated = layer.GetRelationshipAtPath(destination + "/source.control:target")
        assert unrelated.targetPathList.prependedItems == ["/World/global"]
        connection = layer.GetAttributeAtPath(destination + "/target.input").connectionPathList
        assert connection.explicitItems == [destination + "/source.output"]
        body = layer.GetRelationshipAtPath(destination + "/joint.physics:body1")
        assert body.targetPathList.explicitItems == [destination + "/target"]
    assert stage.GetPrimAtPath("/World/envs/env_7/Groceries").GetTypeName() == "Xform"


@pytest.mark.parametrize("independent_child, routed_assets", [(False, (0, 1)), (True, (0, 1)), (False, (0,))])
def test_context_clones_nested_declarations_parent_first(independent_child, routed_assets):
    """Selected children, overrides, and existing world transforms survive parent-first cloning."""
    stage = Usd.Stage.CreateInMemory()
    for world in range(2):
        root = UsdGeom.Xform.Define(stage, f"/World/envs/env_{world}")
        if world == 0:
            root.AddTranslateOp().Set((10, 20, 30))
        root.AddRotateZOp().Set(90)
        root.AddScaleOp().Set((2, 3, 4))
        root.SetResetXformStack(True)
    stage.DefinePrim("/Sources/Robot/Camera", "Camera").CreateAttribute("marker", Sdf.ValueTypeNames.Int).Set(1)
    stage.DefinePrim("/Sources/Robot/Body", "Xform")
    stage.DefinePrim("/Sources/Camera", "Camera").CreateAttribute("marker", Sdf.ValueTypeNames.Int).Set(2)
    child_source = "/Sources/Camera" if independent_child else "/Sources/Robot/Camera"
    cfgs = (
        AssetBaseCfg(prim_path="/World/envs/env_[^/]+/Robot/Camera", spawn=SpawnerCfg(spawn_path=child_source)),
        AssetBaseCfg(prim_path="/World/envs/env_[^/]+/Robot", spawn=SpawnerCfg(spawn_path="/Sources/Robot")),
    )
    positions = np.asarray([[1, 2, 3], [4, 5, 6]], dtype=np.float32)
    plan = make_clone_plan(cfgs, ((0, 1), (0,)), 2, positions=positions)
    UsdReplicateContext(SimpleNamespace(stage=stage)).replicate(plan, routed_assets)
    for world in range(2):
        assert bool(stage.GetPrimAtPath(f"/World/envs/env_{world}/Robot/Body")) == (world == 0 and 1 in routed_assets)
        camera = stage.GetPrimAtPath(f"/World/envs/env_{world}/Robot/Camera")
        assert camera.GetAttribute("marker").Get() == (2 if independent_child else 1)
        transform = UsdGeom.Xformable(camera).ComputeLocalToWorldTransform(0)
        np.testing.assert_allclose(transform.Transform((1, 0, 0)), positions[world] + [0, 2, 0], atol=1e-6)
        assert UsdGeom.Xformable(stage.GetPrimAtPath(f"/World/envs/env_{world}")).GetResetXformStack()


_INVERT = "physxScene:invertCollisionGroupFilter"
"""Scene-wide allow-list attribute; the compiler is exercised the way PhysX backends call it."""


def test_compiled_group_filter_uses_full_paths_and_symmetric_deny_wins():
    groups = {
        "exact": CollisionGroupCfg(prim_path_exprs=(r"{ENV_REGEX_NS}/Exact/collider",)),
        "robot": CollisionGroupCfg(
            prim_path_exprs=(r"{ENV_REGEX_NS}/Robot/.*",),
            filtered_groups=("supports",),
        ),
        "objects": CollisionGroupCfg(prim_path_exprs=(r"{ENV_REGEX_NS}/Object/.*",)),
        "supports": CollisionGroupCfg(prim_path_exprs=(r"{ENV_REGEX_NS}/Support/.*",)),
        "nut_sdf": CollisionGroupCfg(
            prim_path_exprs=(r"{ENV_REGEX_NS}/Nut/sdf",),
            filtered_groups=("bolt_sdf",),
            invert_filtered_groups=True,
        ),
        "bolt_sdf": CollisionGroupCfg(
            prim_path_exprs=(r"{ENV_REGEX_NS}/Bolt/sdf",),
            filtered_groups=("nut_sdf",),
            invert_filtered_groups=True,
        ),
        "other_convex": CollisionGroupCfg(prim_path_exprs=(r"{ENV_REGEX_NS}/Other/convex",)),
    }
    policy = compile_collision_filter(groups, "/World/cells/cell_{}")

    exact = "/World/cells/cell_12/Exact/collider"
    assert collision_memberships(policy, exact) == ("exact",)
    assert collision_memberships(policy, f"/prefix{exact}") == ()
    assert collision_memberships(policy, f"{exact}/child") == ()
    assert not filters_collision(policy, ("robot",), ("objects",))
    assert not filters_collision(policy, ("objects",), ("supports",))
    assert filters_collision(policy, ("robot",), ("supports",))
    assert filters_collision(policy, ("supports",), ("robot",))
    assert not filters_collision(policy, ("nut_sdf",), ("bolt_sdf",))
    assert filters_collision(policy, ("nut_sdf",), ("other_convex",))
    assert filters_collision(policy, ("bolt_sdf",), ("other_convex",))
    assert filters_collision(policy, ("nut_sdf",), ())
    assert filters_collision(policy, ("nut_sdf",), ("bolt_sdf", "other_convex"))


def test_collision_group_rejects_a_bare_string():
    with pytest.raises(TypeError, match="prim_path_exprs must be a list or tuple"):
        validate(CollisionGroupCfg(prim_path_exprs=r"/World/Robot/.*"))


def test_scene_rejects_filters_of_undeclared_groups():
    groups = {"robot": CollisionGroupCfg(prim_path_exprs=(r"/World/Robot/.*",), filtered_groups=("missing_support",))}
    with pytest.raises(ValueError, match="undeclared groups: missing_support"):
        validate(InteractiveSceneCfg(num_envs=1, env_spacing=1.0, collision_filter=groups))


def _collider(stage: Usd.Stage, path: str) -> None:
    UsdGeom.Cube.Define(stage, path)
    UsdPhysics.CollisionAPI.Apply(stage.GetPrimAtPath(path))


def _stage(root_path: str = "/World") -> Usd.Stage:
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.Xform.Define(stage, root_path)
    UsdPhysics.Scene.Define(stage, "/physicsScene")
    return stage


def _apply(stage: Usd.Stage, plan: ClonePlan, groups: dict[str, CollisionGroupCfg] | None = None) -> None:
    """Dispatch as the PhysX managers do."""
    policy = compile_collision_filter(groups, plan.env_template) if groups else None
    if requires_collider_groups(stage, plan, policy):
        author_collider_groups(stage, "/physicsScene", plan, policy, _INVERT)
    else:
        author_environment_isolation(stage, "/physicsScene", plan, _INVERT)


def _group_for(stage: Usd.Stage, collider_path: str) -> UsdPhysics.CollisionGroup:
    matches = []
    for prim in Usd.PrimRange(stage.GetPrimAtPath(GENERATED_COLLISION_ROOT)):
        if prim.IsA(UsdPhysics.CollisionGroup):
            group = UsdPhysics.CollisionGroup(prim)
            if group.GetCollidersCollectionAPI().ComputeMembershipQuery().IsPathIncluded(collider_path):
                matches.append(group)
    assert len(matches) == 1
    return matches[0]


def _collides(stage: Usd.Stage, first: str, second: str) -> bool:
    """Return whether either collider's group allows the other's, as PhysX reads the allow-list."""
    first_group, second_group = _group_for(stage, first), _group_for(stage, second)
    return second_group.GetPath() in first_group.GetFilteredGroupsRel().GetTargets() or (
        first_group.GetPath() in second_group.GetFilteredGroupsRel().GetTargets()
    )


def _two_env_stage() -> tuple[Usd.Stage, ClonePlan]:
    stage = _stage()
    for env_id in (0, 1):
        for asset in ("Robot", "Object", "Support"):
            _collider(stage, f"/World/cells/cell_{env_id}/{asset}/shape")
    _collider(stage, "/World/Ground/shape")
    return stage, make_clone_plan(
        (
            AssetBaseCfg(prim_path="/World/cells/cell_.*/Robot"),
            AssetBaseCfg(prim_path="/World/cells/cell_.*/Object"),
            AssetBaseCfg(prim_path="/World/cells/cell_.*/Support"),
            AssetBaseCfg(prim_path="/World/Ground"),
        ),
        ((0, 1, 2),),
        2,
        shared_assets=(3,),
        env_template="/World/cells/cell_{}",
    )


def test_only_scene_or_authored_groups_require_usd_destination_colliders() -> None:
    stage, plan = _two_env_stage()
    assert not requires_collider_groups(stage, plan, None)
    policy = compile_collision_filter({"robot": CollisionGroupCfg(prim_path_exprs=(".*",))}, plan.env_template)
    assert requires_collider_groups(stage, plan, policy)
    UsdPhysics.CollisionGroup.Define(stage, "/World/Authored")
    assert requires_collider_groups(stage, plan, None)
    # A single world needs no isolation, so authored groups keep their meaning without per-collider groups.
    assert not requires_collider_groups(stage, make_clone_plan((), ((),), 1), None)

    assert assets_missing_usd_destinations(stage, plan) == ()
    stage.RemovePrim("/World/cells/cell_1/Object")
    assert assets_missing_usd_destinations(stage, plan) == (1,)


def test_isolation_only_reuses_compact_environment_groups() -> None:
    stage, plan = _two_env_stage()
    _apply(stage, plan)

    assert not stage.GetPrimAtPath(GENERATED_COLLISION_ROOT).IsValid()
    assert stage.GetPrimAtPath("/physicsScene").GetAttribute(_INVERT).Get()
    # Each world names the shared group, so the shared group's relationship does not grow with worlds.
    shared = UsdPhysics.CollisionGroup.Get(stage, "/World/collisions/global_group").GetPath()
    assert UsdPhysics.CollisionGroup.Get(stage, shared).GetFilteredGroupsRel().GetTargets() == [shared]
    for index, env_id in enumerate((0, 1)):
        group = UsdPhysics.CollisionGroup.Get(stage, f"/World/collisions/group{index}")
        assert group.GetCollidersCollectionAPI().GetExpansionRuleAttr().Get() == "expandPrims"
        includes = group.GetCollidersCollectionAPI().GetIncludesRel().GetTargets()
        assert includes == [Sdf.Path(f"/World/cells/cell_{env_id}")]
        assert group.GetFilteredGroupsRel().GetTargets() == [group.GetPath(), shared]


def test_compiles_scene_and_authored_groups_with_environment_isolation() -> None:
    stage, plan = _two_env_stage()
    objects = UsdPhysics.CollisionGroup.Define(stage, "/World/AuthoredObjects")
    objects.GetCollidersCollectionAPI().CreateIncludesRel().SetTargets(
        ["/World/cells/cell_0/Object/shape", "/World/cells/cell_1/Object/shape"]
    )
    ground = UsdPhysics.CollisionGroup.Define(stage, "/World/AuthoredGround")
    ground.GetCollidersCollectionAPI().CreateIncludesRel().SetTargets(["/World/Ground/shape"])
    objects.CreateFilteredGroupsRel().SetTargets([ground.GetPath()])
    filtered_pairs = UsdPhysics.FilteredPairsAPI.Apply(stage.GetPrimAtPath("/World/cells/cell_0/Robot/shape"))
    filtered_pairs.CreateFilteredPairsRel().SetTargets(["/World/cells/cell_0/Object/shape"])
    # A collider outside the plan, such as a ground spawned before the scene, collides with every world.
    floor = "/World/defaultGroundPlane/shape"
    _collider(stage, floor)
    groups = {
        "robot": CollisionGroupCfg(prim_path_exprs=(r"{ENV_REGEX_NS}/Robot/shape",), filtered_groups=("support",)),
        "object": CollisionGroupCfg(prim_path_exprs=(r"{ENV_REGEX_NS}/Object/shape",)),
        "support": CollisionGroupCfg(prim_path_exprs=(r"{ENV_REGEX_NS}/Support/shape",)),
    }

    _apply(stage, plan, groups)

    robot = "/World/cells/cell_0/Robot/shape"
    obj = "/World/cells/cell_0/Object/shape"
    support = "/World/cells/cell_0/Support/shape"
    assert _collides(stage, robot, obj)
    assert _collides(stage, obj, support)
    assert not _collides(stage, robot, support)
    assert not _collides(stage, obj, "/World/Ground/shape")
    assert not _collides(stage, robot, "/World/cells/cell_1/Robot/shape")
    assert _collides(stage, robot, floor) and _collides(stage, "/World/cells/cell_1/Robot/shape", floor)
    shared = {_group_for(stage, path).GetPath() for path in (floor, "/World/Ground/shape")}
    assert set(_group_for(stage, floor).GetFilteredGroupsRel().GetTargets()) <= shared
    assert filtered_pairs.GetFilteredPairsRel().GetTargets() == [Sdf.Path(obj)]


def test_inverted_groups_select_the_sdf_path_without_disabling_convex_contacts() -> None:
    stage = _stage()
    paths = {
        name: f"/World/envs/env_0/{asset}/mesh/colliders/{kind}"
        for name, asset, kind in (
            ("nut_sdf", "Nut", "sdf"),
            ("nut_convex", "Nut", "convex"),
            ("bolt_sdf", "Bolt", "sdf"),
            ("bolt_convex", "Bolt", "convex"),
        )
    }
    paths["other"] = "/World/envs/env_0/Other/collider"
    for path in paths.values():
        _collider(stage, path)
    groups = {
        "nut_sdf": CollisionGroupCfg(
            prim_path_exprs=(paths["nut_sdf"],),
            filtered_groups=("bolt_sdf",),
            invert_filtered_groups=True,
        ),
        "bolt_sdf": CollisionGroupCfg(
            prim_path_exprs=(paths["bolt_sdf"],),
            filtered_groups=("nut_sdf",),
            invert_filtered_groups=True,
        ),
        "nut_convex": CollisionGroupCfg(prim_path_exprs=(paths["nut_convex"],), filtered_groups=("bolt_convex",)),
        "bolt_convex": CollisionGroupCfg(prim_path_exprs=(paths["bolt_convex"],)),
    }
    plan = make_clone_plan((), ((),), 0)

    _apply(stage, plan, groups)

    assert _collides(stage, paths["nut_sdf"], paths["bolt_sdf"])
    assert not _collides(stage, paths["nut_sdf"], paths["other"])
    assert not _collides(stage, paths["nut_convex"], paths["bolt_convex"])
    assert _collides(stage, paths["nut_convex"], paths["other"])
    assert _collides(stage, paths["bolt_convex"], paths["other"])


def test_authored_groups_follow_merge_groups_and_per_group_inversion() -> None:
    """Merged groups share filters, and an inverted group collides only with the groups it names."""
    stage, plan = _two_env_stage()
    robots = [f"/World/cells/cell_{env_id}/Robot/shape" for env_id in (0, 1)]
    robot_groups = []
    for env_id, robot in enumerate(robots):
        group = UsdPhysics.CollisionGroup.Define(stage, f"/World/RobotGroup{env_id}")
        group.CreateMergeGroupNameAttr("robots")
        group.GetCollidersCollectionAPI().CreateIncludesRel().SetTargets([robot])
        robot_groups.append(group)
    supports = UsdPhysics.CollisionGroup.Define(stage, "/World/Supports")
    supports.GetCollidersCollectionAPI().CreateIncludesRel().SetTargets(
        [f"/World/cells/cell_{env_id}/Support/shape" for env_id in (0, 1)]
    )
    # only the first merged group names the supports; the merge applies it to both robots
    robot_groups[0].CreateFilteredGroupsRel().SetTargets([supports.GetPath()])
    objects = UsdPhysics.CollisionGroup.Define(stage, "/World/Objects")
    objects.GetCollidersCollectionAPI().CreateIncludesRel().SetTargets(["/World/cells/cell_1/Object/shape"])
    objects.CreateInvertFilteredGroupsAttr(True)
    objects.CreateFilteredGroupsRel().SetTargets([supports.GetPath()])

    _apply(stage, plan)

    robot, obj = robots[1], "/World/cells/cell_1/Object/shape"
    support, ground = "/World/cells/cell_1/Support/shape", "/World/Ground/shape"
    assert not _collides(stage, robot, support)
    assert _collides(stage, robot, ground)
    # the inverted object group collides only with the supports: not the robot, nor the ungrouped ground
    assert _collides(stage, obj, support)
    assert not _collides(stage, obj, robot)
    assert not _collides(stage, obj, ground)


def test_deinstances_only_relevant_group_roots_in_the_stage_root_layer() -> None:
    asset_stage = Usd.Stage.CreateInMemory()
    asset = UsdGeom.Xform.Define(asset_stage, "/Asset")
    asset_stage.SetDefaultPrim(asset.GetPrim())
    _collider(asset_stage, "/Asset/shape")
    group = UsdPhysics.CollisionGroup.Define(asset_stage, "/Asset/group")
    group.GetCollidersCollectionAPI().CreateIncludesRel().SetTargets(["/Asset/shape"])
    asset_layer = asset_stage.GetRootLayer()
    asset_before = asset_layer.ExportToString()

    plain_stage = Usd.Stage.CreateInMemory()
    plain = UsdGeom.Xform.Define(plain_stage, "/Asset")
    plain_stage.SetDefaultPrim(plain.GetPrim())
    _collider(plain_stage, "/Asset/shape")

    stage = _stage()
    relevant = stage.DefinePrim("/World/Relevant", "Xform")
    relevant.GetReferences().AddReference(asset_layer.identifier, "/Asset")
    relevant.SetInstanceable(True)
    unrelated = stage.DefinePrim("/World/Unrelated", "Xform")
    unrelated.GetReferences().AddReference(plain_stage.GetRootLayer().identifier, "/Asset")
    unrelated.SetInstanceable(True)
    assert stage.GetPrimAtPath("/World/Relevant/group").IsInstanceProxy()

    plan = make_clone_plan((), ((),), 0)
    groups = {"selected": CollisionGroupCfg(prim_path_exprs=(r"/World/Relevant/shape",))}
    _apply(stage, plan, groups)

    assert asset_layer.ExportToString() == asset_before
    assert not stage.GetPrimAtPath("/World/Relevant").IsInstance()
    assert stage.GetPrimAtPath("/World/Unrelated").IsInstance()
    composed_group = UsdPhysics.CollisionGroup.Get(stage, "/World/Relevant/group")
    membership = composed_group.GetCollidersCollectionAPI().ComputeMembershipQuery()
    assert not membership.IsPathIncluded("/World/Relevant/shape")
