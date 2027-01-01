# Copyright (c) 2022-2027, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Clone lifecycle routing, authoring, and dispatch without a simulator runtime."""

import inspect
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from pxr import Usd, UsdGeom

import isaaclab.cloner.replicate_session as replicate_session
from isaaclab.assets import AssetBaseCfg, RigidObjectCfg
from isaaclab.cloner import (
    CloneCfg,
    ReplicateContext,
    ReplicateSession,
    UsdReplicateContext,
    clone_plan_from_env_0,
    grid_transforms,
)
from isaaclab.cloner import path as cloner_path
from isaaclab.renderers import RenderContext, RendererCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.scene_data import SceneDataProvider
from isaaclab.sensors import CameraCfg, RayCasterCfg, SensorBaseCfg
from isaaclab.sim import CuboidCfg, MultiAssetSpawnerCfg, PinholeCameraCfg, SimulationContext, SphereCfg
from isaaclab.sim.spawners.wrappers import spawn_multi_asset, spawn_multi_usd_file
from isaaclab.sim.utils.stage import use_stage


class _Context(ReplicateContext):
    def replicate(self, plan, asset_prototype_ids):
        self._sim.calls.append((type(self), plan, asset_prototype_ids))


class _RenderContext(_Context):
    pass


@pytest.fixture
def simulation(monkeypatch):
    registry = []
    sim = SimpleNamespace(
        backend_manager=SimpleNamespace(clone_context_type=_Context, apply_collision_filter=lambda plan, groups: None),
        cfg=SimpleNamespace(physics=SimpleNamespace(mesh_variant_source_root=None)),
        clone_contexts={},
        _backend_registry=registry,
        _render_context=RenderContext(registry),
        stage=Usd.Stage.CreateInMemory(),
        plan=None,
        calls=[],
    )
    sim.render_context = sim._render_context
    sim.get_or_create_backend = lambda cfg: SimulationContext.get_or_create_backend(sim, cfg)
    sim.clone_contexts[_Context] = _Context(sim)
    sim.get_clone_plan = lambda: sim.plan
    sim.set_clone_plan = lambda plan: setattr(sim, "plan", plan)
    monkeypatch.setattr(SimulationContext, "from_stage", lambda stage=None: sim)
    return sim


def test_legacy_replicate_physics_warns_without_disabling_replication(simulation):
    """All old cloner entry points accept False, while physics still receives the clone plan."""
    assert "clone_in_fabric" not in InteractiveSceneCfg.__dataclass_fields__
    assert "clone_in_fabric" not in inspect.signature(spawn_multi_asset).parameters
    assert "clone_in_fabric" not in inspect.signature(spawn_multi_usd_file).parameters
    with pytest.warns(DeprecationWarning, match="InteractiveSceneCfg.replicate_physics.*ignored"):
        InteractiveSceneCfg(num_envs=2, env_spacing=1.0, replicate_physics=False)
    with pytest.warns(DeprecationWarning, match="CloneCfg.replicate_physics.*ignored"):
        CloneCfg(replicate_physics=False)
    cfg = AssetBaseCfg(prim_path="{ENV_REGEX_NS}/Object", spawn=CuboidCfg(size=(1, 1, 1)))
    with pytest.warns(DeprecationWarning, match="replicate_physics.*ignored"):
        session = ReplicateSession((cfg,), 2, 1.0, replicate_physics=False)
    with session:
        pass
    assert (_Context, session.plan, (0,)) in simulation.calls
    simulation.calls.clear()
    with pytest.warns(DeprecationWarning, match="replicate_physics.*ignored"):
        replicate_session.replicate(session.plan, replicate_physics=False)
    assert (_Context, session.plan, (0,)) in simulation.calls


@pytest.mark.parametrize("override", [None, (), (_RenderContext,)])
def test_asset_routing_preserves_explicit_overrides(simulation, override):
    """Rendering requirements augment asset policy; physics replication is always active."""
    simulation.render_context.clone_contexts.add(_RenderContext)
    cfg = AssetBaseCfg(prim_path="{ENV_REGEX_NS}/Robot", spawn=CuboidCfg(size=(1, 1, 1)), cloning_contexts=override)
    cfg.spawn.spawn_path = "/Previous/Robot"
    with ReplicateSession((cfg,), 2, 1.0) as session:
        assert simulation.plan is session.plan
        assert cfg.spawn.spawn_path == "/World/envs/env_0/Robot"
        assert not simulation.calls
    expected = {_RenderContext}
    if override is None:
        expected.add(_Context)
    assert {context for context, _, _ in simulation.calls} == expected
    assert all(plan is session.plan and ids == (0,) for _, plan, ids in simulation.calls)


@pytest.mark.parametrize("shared, opt_out", [(False, False), (True, False), (True, True)])
def test_empty_and_shared_only_worlds(simulation, shared, opt_out):
    """Empty worlds work, and shared assets honor explicit physics routing."""
    simulation.render_context.clone_contexts.add(_RenderContext)
    if opt_out:
        simulation.render_context.clone_contexts.add(_Context)
    assets = (AssetBaseCfg(prim_path="/World/Ground", cloning_contexts=() if opt_out else None),) if shared else ()
    with ReplicateSession(assets, 3, 2.0) as session:
        templates, starts = cloner_path.get_world_prototype_asset_templates(session.plan)
        assert templates[: starts[1]] == (("/World/Ground",) if shared else ())
        np.testing.assert_array_equal(session.plan.topology.world_prototype_layout, [0, 0, 0])
        np.testing.assert_array_equal(session.plan.topology.world_prototype_starts, [0, int(shared), int(shared)])
    assert {context for context, _, _ in simulation.calls} == (
        {_Context, _RenderContext} if shared else {_RenderContext}
    )
    if opt_out:
        assert (_Context, session.plan, ()) in simulation.calls


@pytest.mark.parametrize("from_env_0", [False, True])
def test_camera_registers_before_cloning_and_shares_the_plan(simulation, from_env_0):
    """Camera requirements enter both workflows; an attached ray caster does not own a clone source."""
    constructed = []
    sim = Mock(get_clone_plan=simulation.get_clone_plan)
    provider = SceneDataProvider(SimpleNamespace(), sim)
    assert provider.num_envs == 0

    def factory(cfg, *, sim):
        constructed.append(cfg)
        return object()

    renderer_cfg = RendererCfg(class_type=factory, renderer_type="test", cloning_contexts=(_RenderContext,))
    camera = CameraCfg(prim_path="{ENV_REGEX_NS}/Camera", spawn=PinholeCameraCfg(), renderer_cfg=renderer_cfg)
    ground = AssetBaseCfg(prim_path="/Lab/Ground", spawn=CuboidCfg(size=(1, 1, 1)))
    prop = AssetBaseCfg(prim_path="{ENV_REGEX_NS}/Prop", spawn=MultiAssetSpawnerCfg(assets_cfg=[SphereCfg(radius=1)]))
    assets = camera, ground, prop, AssetBaseCfg(prim_path="/Lab/Ground/Material")
    assets += SensorBaseCfg(prim_path="/Lab/Ground/Frame"), SensorBaseCfg(prim_path=camera.prim_path)
    assets += (
        AssetBaseCfg(prim_path="{ENV_REGEX_NS}/Prop/body"),
        RayCasterCfg(prim_path="{ENV_REGEX_NS}/Prop", mesh_prim_paths=["/Lab/Ground"]),
    )
    if from_env_0:
        plan = clone_plan_from_env_0(CloneCfg(clone_template="/Lab/Cell{}"), assets, 3, 2.0)
        replicate_session.replicate(plan)
    else:
        with ReplicateSession(assets, 3, 2.0, env_template="/Lab/Cell{}") as session:
            plan = session.plan
    assert constructed == [camera.renderer_cfg]
    simulation.get_or_create_backend(camera.renderer_cfg)
    assert len(constructed) == 1
    assert plan.asset_cfgs == assets
    assert camera.prim_path == "/Lab/Cell[^/]+/Camera"
    assert camera.spawn.spawn_path == "/Lab/Cell0/Camera"
    assert plan.env_template == "/Lab/Cell{}"
    # USD holds only the authored prototype; scene consumers need the complete planned count.
    assert provider.num_envs == 3
    assert ground.spawn.spawn_path == "/Lab/Ground"
    assert prop.spawn.spawn_path is None and prop.spawn.spawn_paths == ["/Lab/Cell0/Prop"]
    templates, starts = cloner_path.get_world_prototype_asset_templates(plan)
    shared = templates[: starts[1]]
    roots = [path for path, parent in zip(shared, cloner_path.get_parent_indices(shared)) if parent == -1]
    assert roots == ["/Lab/Ground"]
    np.testing.assert_array_equal(plan.topology.world_prototypes, [1, 0, 2])
    np.testing.assert_array_equal(plan.topology.world_prototype_layout, [0, 0, 0])
    assert {context for context, _, _ in simulation.calls} == {_Context, _RenderContext}
    assert all(received is plan for _, received, _ in simulation.calls)


def test_dispatch_order_and_usd_scope(simulation):
    """Nested camera declarations retain their membership while USD copies their owning subtree."""

    class Late(_Context):
        replicate_priority = 1

    class Early(_Context):
        replicate_priority = -1

    contexts = UsdReplicateContext, Late, Early
    cfg = AssetBaseCfg(prim_path="{ENV_REGEX_NS}/Robot", spawn=CuboidCfg(size=(1, 1, 1)), cloning_contexts=contexts)
    camera = CameraCfg(
        prim_path="{ENV_REGEX_NS}/Robot/(Geometry/.*/)?Mount/Camera",
        spawn=PinholeCameraCfg(),
        renderer_cfg=RendererCfg(class_type=lambda cfg, sim: object(), renderer_type="test"),
    )
    with ReplicateSession((cfg, camera), 2, 1.0) as session:
        UsdGeom.Xform.Define(simulation.stage, f"{cfg.spawn.spawn_path}/Geometry/link/Mount")
        with use_stage(simulation.stage):
            camera.spawn.func(camera.prim_path, camera.spawn)
        UsdGeom.Camera.Define(simulation.stage, "/World/envs/env_0/UndeclaredCamera")
    np.testing.assert_array_equal(session.plan.topology.world_prototypes, [0, 1])
    assert simulation.calls == [(Early, session.plan, (0,)), (Late, session.plan, (0,))]
    assert simulation.stage.GetPrimAtPath("/World/envs/env_1/Robot/Geometry/link/Mount/Camera").IsA(UsdGeom.Camera)
    assert not simulation.stage.GetPrimAtPath("/World/envs/env_1/UndeclaredCamera")
    np.testing.assert_array_equal(session.plan.positions, grid_transforms(2, 1.0)[0])
    for world_id, position in enumerate(session.plan.positions):
        prim = simulation.stage.GetPrimAtPath(f"/World/envs/env_{world_id}")
        np.testing.assert_array_equal(
            UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(0).ExtractTranslation(), position
        )
    cfg.cloning_contexts = (object,)
    with pytest.raises(TypeError, match="ReplicateContext subclasses"):
        replicate_session.replicate(session.plan)


def test_shared_context_replaces_native_routes_with_their_union(simulation, monkeypatch):
    """A shared representation clones disjoint physics/render assets once and removes native dispatch."""

    class Shared(_Context):
        def __init__(self, sim):
            assert not sim.calls
            assert _Context not in sim.clone_contexts
            super().__init__(sim)

    def prepare(sim, routing):
        routing[Shared] = routing.pop(_Context) | routing.pop(_RenderContext)
        sim.clone_contexts.pop(_Context)

    monkeypatch.setattr(_RenderContext, "prepare", staticmethod(prepare))
    simulation.render_context.clone_contexts.add(_RenderContext)
    assets = (
        AssetBaseCfg(prim_path="{ENV_REGEX_NS}/Body", cloning_contexts=(_Context,)),
        AssetBaseCfg(prim_path="{ENV_REGEX_NS}/Visual", cloning_contexts=(_RenderContext,)),
    )
    with ReplicateSession(assets, 2, 1.0) as session:
        pass
    assert simulation.calls == [(Shared, session.plan, (0, 1))]
    assert set(simulation.clone_contexts) == {Shared}


def test_grid_transforms_centers_a_float32_grid():
    positions, orientations = grid_transforms(3, np.float64(2.0))
    assert positions.dtype == orientations.dtype == np.float32
    np.testing.assert_array_equal(positions, [[1, -1, 0], [1, 1, 0], [-1, -1, 0]])
    np.testing.assert_array_equal(orientations, [[0, 0, 0, 1]] * 3)


@pytest.mark.parametrize("unused_variant", [False, True])
@pytest.mark.parametrize("static", [True, False])
def test_multi_spawner_creates_concrete_asset_prototypes(simulation, unused_variant, static):
    """Homogeneous planning rejects variants atomically; a session authors each alternative once."""
    shapes = [CuboidCfg(size=(1, 1, 1)), SphereCfg(radius=1)]
    object_cfg = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Object",
        spawn=MultiAssetSpawnerCfg(assets_cfg=shapes, static=static),
    )
    robot = AssetBaseCfg(prim_path="{ENV_REGEX_NS}/Robot", spawn=CuboidCfg(size=(1, 1, 1)))
    with pytest.raises(ValueError, match="single-variant"):
        clone_plan_from_env_0(CloneCfg(), (robot, object_cfg), 2, 1.0)
    assert robot.prim_path == "{ENV_REGEX_NS}/Robot" and robot.spawn.spawn_path is None
    assert object_cfg.prim_path == "{ENV_REGEX_NS}/Object" and object_cfg.spawn.spawn_paths is None
    assert simulation.plan is None

    ground = AssetBaseCfg(prim_path="/World/Ground")
    worlds = ((0,),) if unused_variant else None
    if not static:
        simulation.cfg.physics.mesh_variant_source_root = "/World/IsaacLabPrototypes"
        simulation.render_context.clone_contexts.add(UsdReplicateContext)
    with ReplicateSession((object_cfg, ground), 4, 2.0, world_prototypes=worlds) as session:
        plan = session.plan
        assert len(plan.asset_cfgs) == 3
        for cfg, shape in zip(plan.asset_cfgs[:2], object_cfg.spawn.assets_cfg, strict=True):
            assert cfg.spawn.assets_cfg[0] is shape
        expected_sources = (
            ["/World/envs/env_0/Object", None if unused_variant else "/World/envs/env_2/Object"]
            if static
            else ["/World/IsaacLabPrototypes/asset_0", "/World/IsaacLabPrototypes/asset_1"]
        )
        assert object_cfg.spawn.spawn_paths == expected_sources
        assert cloner_path.get_asset_prototype_paths(plan)[:2] == tuple(
            expected_sources if not unused_variant else [expected_sources[0], None]
        )
        np.testing.assert_array_equal(plan.topology.world_prototypes, [2, 0] if unused_variant else [2, 0, 1])
        np.testing.assert_array_equal(
            plan.topology.world_prototype_layout, [0, 0, 0, 0] if unused_variant else [0, 0, 1, 1]
        )
        if not static:
            with use_stage(simulation.stage):
                object_cfg.spawn.func(object_cfg.prim_path, object_cfg.spawn)
            assert all(simulation.stage.GetPrimAtPath(path) for path in expected_sources)
    if not static:
        root = simulation.stage.GetPrimAtPath("/World/IsaacLabPrototypes")
        assert UsdGeom.Imageable(root).ComputeVisibility() == UsdGeom.Tokens.invisible
        for env in range(4):
            path = f"/World/envs/env_{env}/Object"
            prim = simulation.stage.GetPrimAtPath(path)
            assert prim
            assert UsdGeom.Imageable(prim).ComputeVisibility() == UsdGeom.Tokens.inherited
    if unused_variant:
        assert all(1 not in ids for _, _, ids in simulation.calls)


@pytest.mark.parametrize("env_template", ["/World/envs/env_{}", "/World/envs/env_{}_robot/Scene"])
def test_usd_replicate_orders_environments_by_index(simulation, env_template):
    """Simulation views follow stage child order, which must match environment indices."""
    for name in ("aux_a", "aux_b"):
        UsdGeom.Xform.Define(simulation.stage, f"/World/envs/{name}")
    parent = simulation.stage.GetPrimAtPath("/World/envs")
    parent.SetChildrenReorder(
        ["aux_b", env_template.format(6).split("/")[3], "aux_a", env_template.format(0).split("/")[3]]
    )
    object_cfg = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Object",
        spawn=MultiAssetSpawnerCfg(assets_cfg=[CuboidCfg(size=(1, 1, 1)), SphereCfg(radius=1)]),
        cloning_contexts=(_Context, UsdReplicateContext),
    )
    with ReplicateSession(
        (object_cfg,), 12, 2.0, env_template=env_template, clone_strategy=lambda weights, n: np.repeat([0, 1], 6)
    ):
        with use_stage(simulation.stage):
            object_cfg.spawn.func(object_cfg.prim_path, object_cfg.spawn)
    children = [child.GetName() for child in parent.GetChildren()]
    assert [name for name in children if name.startswith("aux_")] == ["aux_b", "aux_a"]
    assert [name for name in children if name.startswith("env_")] == [
        env_template.format(i).split("/")[3] for i in range(12)
    ]
    assert all(simulation.stage.GetPrimAtPath(env_template.format(i) + "/Object") for i in range(12))


def test_replicate_session_clears_plan_when_asset_init_fails(simulation):
    """Failed construction releases the plan without dispatching any clone backend."""
    with pytest.raises(RuntimeError, match="asset boom"):
        with ReplicateSession((), 2, 1.0) as session:
            assert simulation.plan is session.plan
            raise RuntimeError("asset boom")
    assert simulation.plan is None and not simulation.calls
