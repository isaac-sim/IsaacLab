# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Clone topology, scene collision policy, and USD compilation contracts."""

from types import SimpleNamespace
from unittest import mock
from unittest.mock import patch

import isaaclab_ov.physics.collision_filter as physx_collision_filter
import numpy as np
import pytest
from isaaclab_ov.physics.collision_filter import GENERATED_COLLISION_ROOT, apply_collision_filter

from pxr import Sdf, Usd, UsdGeom, UsdPhysics

import isaaclab.sim as sim_utils
from isaaclab import cloner
from isaaclab.assets import AssetBaseCfg
from isaaclab.cloner import (
    CloneCfg,
    ClonePlan,
    UsdReplicateContext,
    filter_collisions,
    grid_transforms,
    make_clone_plan,
    usd_replicate,
)
from isaaclab.physics import PhysicsCfg, collision_filter
from isaaclab.physics.collision_filter import collision_memberships, compile_collision_filter, filters_collision
from isaaclab.scene import CollisionGroupCfg, InteractiveSceneCfg
from isaaclab.sim import SimulationCfg, SimulationContext, SpawnerCfg, build_simulation_context
from isaaclab.sim.utils import queries
from isaaclab.test.utils import resolve_test_sim_device
from isaaclab.utils import validate

pytest.importorskip("ovphysx")
from isaaclab_ov.physics import OvPhysxCfg, OvPhysxManager  # noqa: E402

pytestmark = [pytest.mark.integration, pytest.mark.ov]


@pytest.fixture
def sim():
    """Provide a fresh simulation context for each test.

    The cloner utilities author USD and plan bookkeeping only, with no device branch, so one device suffices.
    """
    sim_cfg = SimulationCfg(dt=0.01, physics=OvPhysxCfg())
    with build_simulation_context(sim_cfg=sim_cfg, device=resolve_test_sim_device(), add_lighting=False) as sim:
        yield sim


def test_usd_replicate_with_positions_and_mask(sim):
    """Replicate sources only to the envs selected by the mask."""
    # Prepare sources under /World/template
    sim_utils.create_prim("/World/template", "Xform")
    sim_utils.create_prim("/World/template/A", "Xform")
    sim_utils.create_prim("/World/template/B", "Xform")

    # Prepare destination env namespaces
    num_envs = 3
    env_ids = np.arange(num_envs, dtype=np.int64)
    sim_utils.create_prim("/World/envs", "Xform")
    for i in range(num_envs):
        sim_utils.create_prim(f"/World/envs/env_{i}", "Xform")

    # Map A -> env 0 and 2; B -> env 1 only
    mask = np.zeros((2, num_envs), dtype=np.bool_)
    mask[0, [0, 2]] = True
    mask[1, [1]] = True

    usd_replicate(
        sim_utils.get_current_stage(),
        sources=["/World/template/A", "/World/template/B"],
        destinations=["/World/envs/env_{}/Object/A", "/World/envs/env_{}/Object/B"],
        env_ids=env_ids,
        mask=mask,
    )

    # Validate replication follows the mask
    stage = sim_utils.get_current_stage()
    assert stage.GetPrimAtPath("/World/envs/env_0/Object/A").IsValid()
    assert not stage.GetPrimAtPath("/World/envs/env_0/Object/B").IsValid()
    assert stage.GetPrimAtPath("/World/envs/env_1/Object/B").IsValid()
    assert not stage.GetPrimAtPath("/World/envs/env_1/Object/A").IsValid()
    assert stage.GetPrimAtPath("/World/envs/env_2/Object/A").IsValid()


def test_usd_replicate_context_consumes_plan(sim):
    """UsdReplicateContext consumes the same plan used by every clone backend."""
    sim_utils.create_prim("/World/template/A", "Cube")
    sim_utils.create_prim("/World/envs", "Xform")

    stage = sim_utils.get_current_stage()
    asset = AssetBaseCfg(prim_path="/World/envs/env_[^/]+", spawn=SpawnerCfg(spawn_path="/World/template/A"))
    positions = np.asarray([[1, 2, 3], [4, 5, 6]], dtype=np.float32)
    plan = make_clone_plan((asset,), ((), (0,)), 2, positions=positions)
    UsdReplicateContext(sim).replicate(plan, (0,))

    assert not stage.GetPrimAtPath("/World/envs/env_0").IsA(UsdGeom.Cube)
    prim = stage.GetPrimAtPath("/World/envs/env_1")
    assert prim.IsValid() and prim.IsA(UsdGeom.Cube)
    assert tuple(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(0).ExtractTranslation()) == (4.0, 5.0, 6.0)


def test_usd_replicate_nested_asset_preserves_local_offset_with_positions(sim):
    """Grid positions are authored on env roots but not on nested replicated assets."""
    camera_offset = (0.57, -0.8, 0.5)
    num_envs = 2
    env_ids = np.arange(num_envs, dtype=np.int64)
    positions, _ = grid_transforms(num_envs, 3.0)

    sim_utils.create_prim("/World/envs", "Xform")
    sim_utils.create_prim("/World/envs/env_0", "Xform")
    sim_utils.create_prim("/World/envs/env_0/Camera", "Camera", translation=camera_offset)

    stage = sim_utils.get_current_stage()
    with patch.object(Sdf, "CopySpec", wraps=Sdf.CopySpec) as copy:
        for suffix in ("", "/Camera"):
            sources, destinations = ["/World/envs/env_0" + suffix], ["/World/envs/env_{}" + suffix]
            usd_replicate(stage, sources, destinations, env_ids, positions=positions)
    assert all(call.args[1] != call.args[3] for call in copy.call_args_list), "CopySpec must never copy onto itself"
    assert any(str(call.args[3]) == "/World/envs/env_1" for call in copy.call_args_list)

    for env_idx in range(num_envs):
        env_prim = stage.GetPrimAtPath(f"/World/envs/env_{env_idx}")
        assert env_prim.IsValid()
        env_translate = env_prim.GetAttribute("xformOp:translate").Get()
        assert env_translate is not None
        expected_env_pos = positions[env_idx].tolist()
        assert (env_translate[0], env_translate[1], env_translate[2]) == pytest.approx(expected_env_pos)

        camera_prim = stage.GetPrimAtPath(f"/World/envs/env_{env_idx}/Camera")
        assert camera_prim.IsValid()
        camera_translate = camera_prim.GetAttribute("xformOp:translate").Get()
        assert camera_translate is not None
        assert (camera_translate[0], camera_translate[1], camera_translate[2]) == pytest.approx(camera_offset)


def test_disabled_fabric_change_notifies_noops_when_usdrt_unavailable(monkeypatch):
    """Fabric notice suspension no-ops when Carbonite bindings exist but ``usdrt`` does not."""
    import builtins

    from isaaclab.cloner import fabric_notices

    class _FakeBindings:
        def validate_with(self, fabric_id: int) -> bool:
            raise AssertionError("missing usdrt should prevent fabric-id lookup")

    monkeypatch.setattr(fabric_notices, "get_bindings", lambda: _FakeBindings())

    real_import = builtins.__import__

    def _import_without_usdrt(name, *args, **kwargs):
        if name == "usdrt":
            raise ModuleNotFoundError("No module named 'usdrt'", name="usdrt")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _import_without_usdrt)

    with fabric_notices.disabled_fabric_change_notifies(Usd.Stage.CreateInMemory()):
        pass


def test_usd_replicate_depth_order_parent_child(sim):
    """Replicate parent and child when provided out of order; parent should exist before child."""
    # Prepare sources
    sim_utils.create_prim("/World/template", "Xform")
    sim_utils.create_prim("/World/template/Parent", "Xform")
    sim_utils.create_prim("/World/template/Parent/Child", "Xform")

    # Destinations (single env)
    env_ids = np.asarray([0, 1], dtype=np.int64)
    sim_utils.create_prim("/World/envs", "Xform")
    sim_utils.create_prim("/World/envs/env_0", "Xform")
    sim_utils.create_prim("/World/envs/env_1", "Xform")

    # Provide child first, then parent; depth sort should handle this
    usd_replicate(
        sim_utils.get_current_stage(),
        sources=["/World/template/Parent/Child", "/World/template/Parent"],
        destinations=["/World/envs/env_{}/Parent/Child", "/World/envs/env_{}/Parent"],
        env_ids=env_ids,
    )

    stage = sim_utils.get_current_stage()
    for i in range(2):
        assert stage.GetPrimAtPath(f"/World/envs/env_{i}/Parent").IsValid()
        assert stage.GetPrimAtPath(f"/World/envs/env_{i}/Parent/Child").IsValid()


@pytest.mark.parametrize(
    "parent_paths, spawn_pattern, expected_child_paths, bad_path, match_expr",
    [
        (
            ["/World/rig_0_alpha", "/World/rig_0_beta", "/World/rig_0_gamma"],
            "/World/rig_0_[^/]*/Sensor",
            ["/World/rig_0_alpha/Sensor", "/World/rig_0_beta/Sensor", "/World/rig_0_gamma/Sensor"],
            "/World/rig_00/Sensor",
            "/World/rig_0_[^/]*",
        ),
        (
            [
                "/World/group_a/slot_0",
                "/World/group_a/slot_1",
                "/World/group_b/slot_0",
                "/World/group_b/slot_1",
            ],
            "/World/group_[^/]*/slot_[^/]*/Sensor",
            [
                "/World/group_a/slot_0/Sensor",
                "/World/group_a/slot_1/Sensor",
                "/World/group_b/slot_0/Sensor",
                "/World/group_b/slot_1/Sensor",
            ],
            "/World/group_0/slot_0/Sensor",
            "/World/group_[^/]*/slot_[^/]*",
        ),
        (
            ["/World/template/Object"],
            "/World/template/Object/proto_.*",
            ["/World/template/Object/proto_0"],
            "/World/template/Object0/proto_0",
            "/World/template/Object",
        ),
    ],
)
def test_clone_decorator_wildcard_patterns(
    sim, parent_paths, spawn_pattern, expected_child_paths, bad_path, match_expr
):
    """The @clone decorator handles two distinct wildcard patterns correctly."""
    for path in parent_paths:
        sim_utils.create_prim(path, "Xform")

    cfg = sim_utils.ConeCfg(radius=0.1, height=0.2)
    cfg.func(spawn_pattern, cfg)

    stage = sim_utils.get_current_stage()

    for child_path in expected_child_paths:
        assert stage.GetPrimAtPath(child_path).IsValid(), (
            f"Prim was not spawned at '{child_path}'. The @clone decorator may have used the wrong spawn path."
        )

    assert not stage.GetPrimAtPath(bad_path).IsValid(), (
        f"Spurious prim found at '{bad_path}'. "
        "The @clone decorator incorrectly derived the spawn path by replacing '.*' with '0'."
    )

    all_matching = sim_utils.find_matching_prims(match_expr)
    assert len(all_matching) == len(parent_paths), (
        f"Expected {len(parent_paths)} matching prims, got {len(all_matching)}. "
        "Spurious parent prims were likely created by the @clone decorator."
    )


@pytest.mark.parametrize("with_clone_plan", [True, False])
def test_resolve_matching_prims_from_source(sim, with_clone_plan):
    """Discovery returns unique source prims, preserving order and multi-instance expressions."""
    env_template = "/Lab/Cells/Cell{}" if with_clone_plan else "/World/envs/env_{}"
    stage = sim_utils.get_current_stage()
    for path in (
        env_template.format(0) + "/Robot/foo",
        env_template.format(0) + "/Robot/foo/bar",
        env_template.format(0) + "/Robot/other",
        env_template.format(0) + "/Robot/other/bar",
        env_template.format(1) + "/Robot/clone_only",
    ):
        stage.DefinePrim(path, "Xform")
    if with_clone_plan:
        assets = (AssetBaseCfg(prim_path=env_template.format("[^/]+") + "/Robot"),)
        cloner.clone_plan_from_env_0(cloner.CloneCfg(clone_template=env_template), assets, 2, 0.0)

    matches = queries.resolve_matching_prims_from_source(env_template.format("[^/]+") + r"/Robot/[^A]+")

    # the clone-only prim under env_1 would match the expression if cloned destinations were traversed
    assert [prim.GetPath().pathString for prim, _ in matches] == [
        env_template.format(0) + "/Robot/foo",
        env_template.format(0) + "/Robot/foo/bar",
        env_template.format(0) + "/Robot/other",
        env_template.format(0) + "/Robot/other/bar",
    ]
    assert [path_expr for _, path_expr in matches] == [
        env_template.format("[^/]+") + "/Robot/foo",
        env_template.format("[^/]+") + "/Robot/foo/bar",
        env_template.format("[^/]+") + "/Robot/other",
        env_template.format("[^/]+") + "/Robot/other/bar",
    ]

    # Each bar is reachable through two matching roots; distinct paths with the same name remain distinct.
    matches = queries.resolve_matching_prims_from_source(
        env_template.format("[^/]+") + r"/Robot/.*",
        predicate=lambda prim: prim.GetName() == "bar",
        expected_num_matches=2,
    )
    assert [prim.GetPath().pathString for prim, _ in matches] == [
        env_template.format(0) + "/Robot/foo/bar",
        env_template.format(0) + "/Robot/other/bar",
    ]
    assert [path_expr for _, path_expr in matches] == [
        env_template.format("[^/]+") + "/Robot/foo/bar",
        env_template.format("[^/]+") + "/Robot/other/bar",
    ]

    # Literal environment selectors must not broaden to every planned environment.
    matches = queries.resolve_matching_prims_from_source(env_template.format(0) + "/Robot/foo")
    assert [expr for _, expr in matches] == [env_template.format(0) + "/Robot/foo"]


def test_collision_policy_has_one_configuration_owner():
    assert not hasattr(collision_filter, "CompiledCollisionFilter")
    assert not hasattr(collision_filter, "_CompiledGroup")
    assert compile_collision_filter.__module__ == "isaaclab.physics.collision_filter"
    assert apply_collision_filter.__module__ == "isaaclab_ov.physics.collision_filter"
    assert "collision_filter" in InteractiveSceneCfg.__dataclass_fields__
    assert "collision_filter" not in PhysicsCfg.__dataclass_fields__
    assert "collision_filter" not in ClonePlan.__dataclass_fields__
    assert "isolate_environments" not in CloneCfg.__dataclass_fields__
    assert "isolate_environments" not in ClonePlan.__dataclass_fields__
    assert "filter_collisions" not in InteractiveSceneCfg.__dataclass_fields__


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
    validate(InteractiveSceneCfg(num_envs=1, env_spacing=1.0, collision_filter=groups))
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


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"prim_path_exprs": r"/World/Robot/.*"}, "prim_path_exprs must be a list or tuple"),
        ({"prim_path_exprs": (1,)}, "prim_path_exprs must contain only strings"),
        (
            {"prim_path_exprs": (r"/World/Robot/.*",), "filtered_groups": "objects"},
            "filtered_groups must be a list or tuple",
        ),
        (
            {"prim_path_exprs": (r"/World/Robot/.*",), "filtered_groups": (1,)},
            "filtered_groups must contain only strings",
        ),
        (
            {"prim_path_exprs": (r"/World/Robot/.*",), "invert_filtered_groups": 1},
            "invert_filtered_groups must be a bool",
        ),
    ],
)
def test_collision_group_rejects_ambiguous_container_and_member_types(kwargs, message):
    with pytest.raises(TypeError, match=message):
        validate(CollisionGroupCfg(**kwargs))


def test_collision_group_accepts_hydra_list_containers():
    validate(CollisionGroupCfg(prim_path_exprs=[r"/World/Robot/.*"], filtered_groups=[]))


@pytest.mark.parametrize(
    ("groups", "message"),
    [
        ({"robot": CollisionGroupCfg(prim_path_exprs=("(",))}, "Invalid collision-group prim-path regex"),
        (
            {"robot": CollisionGroupCfg(prim_path_exprs=(r"/World/Robot/.*",), filtered_groups=("missing_support",))},
            "unknown groups: missing_support",
        ),
    ],
)
def test_scene_cfg_rejects_invalid_group_policy(groups, message):
    with pytest.raises(ValueError, match=message):
        validate(InteractiveSceneCfg(num_envs=1, env_spacing=1.0, collision_filter=groups))


def _collider(stage: Usd.Stage, path: str) -> None:
    UsdGeom.Cube.Define(stage, path)
    UsdPhysics.CollisionAPI.Apply(stage.GetPrimAtPath(path))


def _stage(root_path: str = "/World") -> Usd.Stage:
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.Xform.Define(stage, root_path)
    UsdPhysics.Scene.Define(stage, "/physicsScene")
    return stage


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
    return _group_for(stage, second).GetPath() in _group_for(stage, first).GetFilteredGroupsRel().GetTargets()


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


def test_isolation_only_reuses_compact_environment_groups() -> None:
    stage, plan = _two_env_stage()
    apply_collision_filter(stage, "/physicsScene", plan, None)

    assert not stage.GetPrimAtPath(GENERATED_COLLISION_ROOT).IsValid()
    assert stage.GetPrimAtPath("/physicsScene").GetAttribute("physxScene:invertCollisionGroupFilter").Get()
    for index, env_id in enumerate((0, 1)):
        group = UsdPhysics.CollisionGroup.Get(stage, f"/World/collisions/group{index}")
        assert group.GetCollidersCollectionAPI().GetExpansionRuleAttr().Get() == "expandPrims"
        includes = group.GetCollidersCollectionAPI().GetIncludesRel().GetTargets()
        assert includes == [Sdf.Path(f"/World/cells/cell_{env_id}")]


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
    groups = {
        "robot": CollisionGroupCfg(prim_path_exprs=(r"{ENV_REGEX_NS}/Robot/shape",), filtered_groups=("support",)),
        "object": CollisionGroupCfg(prim_path_exprs=(r"{ENV_REGEX_NS}/Object/shape",)),
        "support": CollisionGroupCfg(prim_path_exprs=(r"{ENV_REGEX_NS}/Support/shape",)),
    }

    apply_collision_filter(stage, "/physicsScene", plan, groups)

    robot = "/World/cells/cell_0/Robot/shape"
    obj = "/World/cells/cell_0/Object/shape"
    support = "/World/cells/cell_0/Support/shape"
    assert _collides(stage, robot, obj)
    assert _collides(stage, obj, support)
    assert not _collides(stage, robot, support)
    assert not _collides(stage, obj, "/World/Ground/shape")
    assert not _collides(stage, robot, "/World/cells/cell_1/Robot/shape")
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

    apply_collision_filter(stage, "/physicsScene", plan, groups)

    assert _collides(stage, paths["nut_sdf"], paths["bolt_sdf"])
    assert not _collides(stage, paths["nut_sdf"], paths["other"])
    assert not _collides(stage, paths["nut_convex"], paths["bolt_convex"])
    assert _collides(stage, paths["nut_convex"], paths["other"])
    assert _collides(stage, paths["bolt_convex"], paths["other"])


def test_missing_usd_destination_collider_fails_before_semantic_compilation() -> None:
    stage = _stage("/World/envs/env_1")
    _collider(stage, "/World/envs/env_0/Robot/shape")
    plan = make_clone_plan((AssetBaseCfg(prim_path="/World/envs/env_.*/Robot"),), ((0,),), 2)
    groups = {"robot": CollisionGroupCfg(prim_path_exprs=(r"{ENV_REGEX_NS}/Robot/shape",))}

    with pytest.raises(RuntimeError, match="USD destination collider topology"):
        apply_collision_filter(stage, "/physicsScene", plan, groups)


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
    # Authored groups inside instances require full-stage loading even without scene group declarations.
    manager = OvPhysxManager(OvPhysxCfg())
    manager._sim = SimpleNamespace(stage=stage, cfg=SimpleNamespace(physics_prim_path="/physicsScene"))
    manager.apply_collision_filter(plan)
    assert manager._requires_full_stage

    groups = {"selected": CollisionGroupCfg(prim_path_exprs=(r"/World/Relevant/shape",))}
    apply_collision_filter(stage, "/physicsScene", plan, groups)

    assert asset_layer.ExportToString() == asset_before
    assert not stage.GetPrimAtPath("/World/Relevant").IsInstance()
    assert stage.GetPrimAtPath("/World/Unrelated").IsInstance()
    composed_group = UsdPhysics.CollisionGroup.Get(stage, "/World/Relevant/group")
    membership = composed_group.GetCollidersCollectionAPI().ComputeMembershipQuery()
    assert not membership.IsPathIncluded("/World/Relevant/shape")


def test_filter_collisions_compatibility_facade(monkeypatch) -> None:
    stage = object()
    manager = SimpleNamespace(collision_filter_applied=False)
    monkeypatch.setattr(SimulationContext, "instance", lambda: SimpleNamespace(backend_manager=manager))
    with mock.patch.object(physx_collision_filter, "author_environment_isolation") as author:
        with pytest.warns(DeprecationWarning, match=r"cloner\.filter_collisions\(\) is deprecated"):
            filter_collisions(stage, "/physicsScene", "/Filters", ("/env_0", "/env_1"), ("/Ground",))
        author.assert_called_once_with(stage, "/physicsScene", "/Filters", ["/env_0", "/env_1"], ["/Ground"])

        author.reset_mock()
        manager.collision_filter_applied = True
        with pytest.raises(RuntimeError, match=r"cannot run after PhysicsManager\.apply_collision_filter"):
            filter_collisions(object(), "/physicsScene", "/Filters", ("/env_0",))
        author.assert_not_called()


@pytest.mark.parametrize(
    "source, suffix, expected",
    [
        ("Robot/(Geometry/.*/)?Mount", "", ["Robot/Mount", "Robot/Geometry/link/Mount"]),
        ("Robot/(foo|other)", "/bar", ["Robot/foo/bar", "Robot/other/bar"]),
        ("Robot/foo.bar", "", ["Robot/foo/bar", "Robot/foo_bar"]),
        (r"Robot/(foo|other)", r"/\1", ["Robot/foo/foo", "Robot/other/other"]),
        ("Robot/[^A]+", "/bar", ["Robot/foo/bar", "Robot/other/bar"]),
    ],
)
def test_regex_clone_sources_preserve_all_matches_and_occurrences(sim, source, suffix, expected):
    """Regex source declarations preserve Python matching and concrete names in each clone occurrence."""
    stage = sim.stage
    for path in (
        "Robot/Mount",
        "Robot/Geometry/link/Mount",
        "Robot/foo/bar",
        "Robot/other/bar",
        "Robot/foo/foo",
        "Robot/other/other",
        "Robot/foo_bar",
        "Robot/ignored",
    ):
        stage.DefinePrim("/World/envs/env_0/" + path, "Xform")
    stage.DefinePrim("/World/envs/env_1/Robot/Geometry/clone_only/Mount", "Xform")
    expression = "/World/envs/env_[^/]+/" + source
    plan = make_clone_plan((AssetBaseCfg(prim_path=expression),), ((0, 0),), 2)
    sim.set_clone_plan(plan)
    matches = queries.resolve_matching_prims_from_source(expression + "_1" + suffix)
    assert [prim.GetPath().pathString for prim, _ in matches] == ["/World/envs/env_0/" + path for path in expected]
    assert [destination for _, destination in matches] == [
        "/World/envs/env_[^/]+/" + (path.rsplit("/", 1)[0] + "_1/" + path.rsplit("/", 1)[1] if suffix else path + "_1")
        for path in expected
    ]


def test_usd_replicate_regex_sources_without_a_declared_parent(sim):
    """Explicit USD routing resolves every camera source, even when no owning robot is cloned."""
    for path in ("Mount", "Geometry/link/Mount"):
        sim.stage.DefinePrim("/World/envs/env_0/Robot/" + path, "Camera")
    asset = AssetBaseCfg(prim_path="/World/envs/env_[^/]+/Robot/(Geometry/.*/)?Mount")
    plan = make_clone_plan((asset,), ((0, 0),), 2)
    UsdReplicateContext(sim).replicate(plan, (0,))
    for world in range(2):
        for path in ("Mount", "Geometry/link/Mount"):
            for occurrence in ("", "_1"):
                assert sim.stage.GetPrimAtPath(f"/World/envs/env_{world}/Robot/{path}{occurrence}").IsA(UsdGeom.Camera)
