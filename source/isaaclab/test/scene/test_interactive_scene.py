# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from isaaclab.test.utils import launch_test_simulation

launch_test_simulation()

import dataclasses
from dataclasses import MISSING
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from isaaclab_isaacsim.sim.schemas import PhysxRigidBodyCfg

import isaaclab.sim as sim_utils
from isaaclab import cloner
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg, Asset, AssetBaseCfg, RigidObjectCfg, RigidObjectCollectionCfg
from isaaclab.cloner import CloneCfg
from isaaclab.markers import SPHERE_MARKER_CFG, VisualizationMarkers
from isaaclab.scene import CollisionGroupCfg, InteractiveScene, InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.sim import SimulationCfg, build_simulation_context
from isaaclab.utils import configclass, instantiate, replace, validate
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR

pytestmark = pytest.mark.integration


@configclass
class MySceneCfg(InteractiveSceneCfg):
    """Example scene configuration."""

    # articulation
    robot = ArticulationCfg(
        prim_path="{ENV_REGEX_NS}/Robot",
        spawn=sim_utils.UsdFileCfg(
            usd_path=f"{ISAAC_NUCLEUS_DIR}/Robots/IsaacSim/SimpleArticulation/revolute_articulation.usd",
        ),
        actuators={
            "joint": ImplicitActuatorCfg(joint_names_expr=[".*"], stiffness=100.0, damping=1.0),
        },
    )
    # rigid object
    rigid_obj = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/RigidObj",
        spawn=sim_utils.CuboidCfg(
            size=(0.5, 0.5, 0.5),
            rigid_props=PhysxRigidBodyCfg(disable_gravity=False),
            collision_props=sim_utils.UsdPhysicsCollisionCfg(collision_enabled=True),
        ),
    )


@configclass
class StaticSceneCfg(InteractiveSceneCfg):
    """Scene with one authoring-only asset."""

    light = AssetBaseCfg(prim_path="/World/Light", spawn=sim_utils.DistantLightCfg())


@configclass
class DeferredMarkerAssetCfg(AssetBaseCfg):
    """Authoring-only asset whose optional visualization starts disabled."""

    visualizer_cfg = replace(SPHERE_MARKER_CFG, prim_path="/Visuals/Deferred")


@configclass
class MarkerSceneCfg(InteractiveSceneCfg):
    """Scene with one global visualization marker and one marker whose debug owner starts disabled."""

    goal = replace(SPHERE_MARKER_CFG, prim_path="/Visuals/Goal")
    prop = DeferredMarkerAssetCfg(prim_path="/World/Prop", spawn=sim_utils.DistantLightCfg(), debug_vis=False)


@pytest.fixture
def setup_scene(request):
    """Create simulation context with the specified device."""
    device = request.getfixturevalue("device")
    with build_simulation_context(device=device, auto_add_lighting=True, add_ground_plane=True) as sim:
        sim._app_control_on_stop_handle = None

        def make_scene(num_envs: int, env_spacing: float = 1.0):
            scene_cfg = MySceneCfg(num_envs=num_envs, env_spacing=env_spacing)
            return scene_cfg

        yield make_scene, sim
    # Note: cleanup is handled by build_simulation_context's finally block


@pytest.mark.parametrize("device", ["cuda:0"])
def test_relative_flag(device, setup_scene):
    make_scene, sim = setup_scene
    scene_cfg = make_scene(num_envs=4)
    scene = InteractiveScene(scene_cfg)
    sim.reset()

    # test relative == False produces different result than relative == True
    assert_state_different(scene.get_state(is_relative=False), scene.get_state(is_relative=True))

    # test is relative == False
    prev_state = scene.get_state(is_relative=False)
    joint_pos = torch.rand_like(scene["robot"].data.joint_pos.torch)
    joint_vel = torch.rand_like(scene["robot"].data.joint_pos.torch)
    scene["robot"].write_joint_position_to_sim_index(position=joint_pos)
    scene["robot"].write_joint_velocity_to_sim_index(velocity=joint_vel)
    next_state = scene.get_state(is_relative=False)
    assert_state_different(prev_state, next_state)
    scene.reset_to(prev_state, is_relative=False)
    assert_state_equal(prev_state, scene.get_state(is_relative=False))

    # test is relative == True
    prev_state = scene.get_state(is_relative=True)
    joint_pos = torch.rand_like(scene["robot"].data.joint_pos.torch)
    joint_vel = torch.rand_like(scene["robot"].data.joint_pos.torch)
    scene["robot"].write_joint_position_to_sim_index(position=joint_pos)
    scene["robot"].write_joint_velocity_to_sim_index(velocity=joint_vel)
    next_state = scene.get_state(is_relative=True)
    assert_state_different(prev_state, next_state)
    scene.reset_to(prev_state, is_relative=True)
    assert_state_equal(prev_state, scene.get_state(is_relative=True))

    # test env_ids = None and env_ids = int32 torch tensor
    prev_state = scene.get_state()
    for env_ids in (None, torch.arange(scene.num_envs, device=scene.device, dtype=torch.int32)):
        joint_pos = torch.rand_like(scene["robot"].data.joint_pos.torch)
        joint_vel = torch.rand_like(scene["robot"].data.joint_pos.torch)
        scene["robot"].write_joint_position_to_sim_index(position=joint_pos)
        scene["robot"].write_joint_velocity_to_sim_index(velocity=joint_vel)
        scene.reset_to(prev_state, env_ids=env_ids)
        assert_state_equal(prev_state, scene.get_state())


def test_relative_deformable_state():
    env_origins = torch.arange(12, dtype=torch.float32).reshape(4, 3)
    nodal_position = torch.arange(60, dtype=torch.float32).reshape(4, 5, 3)
    nodal_velocity = torch.zeros_like(nodal_position)
    written_state = {}
    deformable = SimpleNamespace(
        data=SimpleNamespace(
            nodal_pos_w=SimpleNamespace(torch=nodal_position),
            nodal_vel_w=SimpleNamespace(torch=nodal_velocity),
        ),
        write_nodal_pos_to_sim=lambda value, env_ids: written_state.update(position=value, env_ids=env_ids),
        write_nodal_velocity_to_sim=lambda value, env_ids: written_state.update(velocity=value),
    )
    scene = SimpleNamespace(
        device="cpu",
        env_origins=env_origins,
        _articulations={},
        _cable_objects={},
        _deformable_objects={"object": deformable},
        _rigid_objects={},
        _surface_grippers={},
        _rigid_object_collections={},
        write_data_to_sim=lambda: None,
    )

    state = InteractiveScene.get_state(scene, is_relative=True)

    torch.testing.assert_close(
        state["deformable_object"]["object"]["nodal_position"], nodal_position - env_origins[:, None, :]
    )

    env_ids = torch.tensor([3, 1])
    reset_nodal_position = torch.arange(30, dtype=torch.float32).reshape(2, 5, 3)
    reset_nodal_velocity = torch.ones_like(reset_nodal_position)
    reset_state = {
        "deformable_object": {
            "object": {
                "nodal_position": reset_nodal_position,
                "nodal_velocity": reset_nodal_velocity,
            },
        }
    }

    InteractiveScene.reset_to(scene, reset_state, env_ids=env_ids, is_relative=True)

    torch.testing.assert_close(written_state["position"], reset_nodal_position + env_origins[env_ids, None, :])
    torch.testing.assert_close(written_state["velocity"], reset_nodal_velocity)
    torch.testing.assert_close(written_state["env_ids"], env_ids)


def test_scene_publishes_plan_before_replicate(monkeypatch: pytest.MonkeyPatch):
    """A cfg-driven scene publishes the exact plan it forwards to replication."""
    import isaaclab.cloner.replicate_session as replicate_session_module

    captured: list = []

    def fake_replicate(plan, **_):
        sim = sim_utils.SimulationContext.instance()
        captured.append((plan, sim.get_clone_plan()))
        root = sim.stage.GetPrimAtPath(plan.env_template.format(0))
        assert not root.GetAttribute("xformOpOrder")
        assert all(not sim.stage.GetPrimAtPath(plan.env_template.format(i)) for i in range(1, 4))

    monkeypatch.setattr(replicate_session_module, "replicate", fake_replicate)

    with build_simulation_context(device="cpu", auto_add_lighting=False, add_ground_plane=False) as sim:
        sim._app_control_on_stop_handle = None
        InteractiveScene(MySceneCfg(num_envs=4, env_spacing=1.0))

    assert len(captured) == 1
    plan, published = captured[0]
    assert published is plan
    sources = cloner.path.get_asset_prototype_paths(plan)
    templates, starts, worlds, world_starts = cloner.path.get_world_prototype_asset_templates(
        plan, include_world_indices=True
    )
    assert tuple(sources[index] for index in plan.topology.world_prototypes[starts[1] :]) == (
        "/World/envs/env_0/Robot",
        "/World/envs/env_0/RigidObj",
    )
    assert templates[starts[1] :] == ("/World/envs/env_{}/Robot", "/World/envs/env_{}/RigidObj")
    np.testing.assert_array_equal(worlds[world_starts[1] : world_starts[2]], np.arange(4))


def test_scene_constructs_authoring_only_assets():
    """Bare AssetBaseCfg entries follow the same class_type construction contract as runtime assets."""
    with build_simulation_context(device="cpu", auto_add_lighting=False, add_ground_plane=False):
        scene = InteractiveScene(StaticSceneCfg(num_envs=1, env_spacing=1.0))

        assert isinstance(scene["light"], Asset)
        assert scene["light"].cfg.prim_path == "/World/Light"
        assert scene["light"].prim == scene.stage.GetPrimAtPath("/World/Light")


def test_scene_constructs_plan_owned_markers():
    """Scene markers are constructed while their global root belongs to the clone plan.

    A marker declared on a disabled debug owner still belongs to the immutable plan.
    """
    with build_simulation_context(device="cpu", auto_add_lighting=False, add_ground_plane=False) as sim:
        scene = InteractiveScene(MarkerSceneCfg(num_envs=1, env_spacing=1.0))

        assert isinstance(scene["goal"], VisualizationMarkers)
        plan = sim.get_clone_plan()
        shared = plan.topology.world_prototypes[: plan.topology.world_prototype_starts[1]]
        assert tuple(plan.asset_cfgs[index].prim_path for index in shared) == (
            "/Visuals/Goal",
            "/World/Prop",
            "/Visuals/Deferred",
        )
        np.testing.assert_array_equal(cloner.path.get_world_prototypes(plan, "/Visuals/Goal"), [-1])


def test_empty_scene_leaves_clone_lifecycle_to_caller():
    """An empty scene authors one prototype and leaves its replication to the direct task."""
    with build_simulation_context(device="cpu", auto_add_lighting=False, add_ground_plane=False) as sim:
        sim._app_control_on_stop_handle = None
        scene = InteractiveScene(InteractiveSceneCfg(num_envs=4, env_spacing=1.0))

        assert sim.get_clone_plan() is None
        env_template = scene.cfg.clone_cfg.clone_template
        grid_positions = cloner.grid_transforms(4, 1.0)[0]
        torch.testing.assert_close(scene.env_origins, torch.from_numpy(grid_positions))
        env_0 = scene.stage.GetPrimAtPath(env_template.format(0))
        assert env_0 and not env_0.GetAttribute("xformOpOrder").Get()
        assert all(not scene.stage.GetPrimAtPath(env_template.format(i)).IsValid() for i in range(1, 4))

        # Direct tasks place the prototype before spawning assets with world-space joint anchors.
        positions = grid_positions + np.asarray((0.25, 0.5, 0.75), dtype=np.float32)
        assert sim_utils.standardize_xform_ops(env_0, translation=tuple(map(float, positions[0])))
        np.testing.assert_allclose(sim_utils.resolve_prim_pose(env_0)[0], positions[0])

        cube_cfg = RigidObjectCfg(
            prim_path=f"{env_template.format('[^/]+')}/Cube",
            spawn=sim_utils.CuboidCfg(size=(0.1, 0.1, 0.1)),
            cloning_contexts=(cloner.UsdReplicateContext,),
        )
        plan = cloner.clone_plan_from_env_0(scene.cfg.clone_cfg, (cube_cfg,), 4, 1.0, positions=positions)
        instantiate(cube_cfg)
        cloner.replicate(plan)

        assert sim.get_clone_plan() is plan
        assert all(scene.stage.GetPrimAtPath(f"{env_template.format(i)}/Cube").IsValid() for i in range(4))
        torch.testing.assert_close(scene.env_origins, torch.from_numpy(positions))
        for env_id, position in enumerate(positions):
            np.testing.assert_allclose(
                sim_utils.resolve_prim_pose(scene.stage.GetPrimAtPath(env_template.format(env_id)))[0], position
            )


@pytest.mark.parametrize("device", ["cuda:0"])
def test_scene_registers_physx_replicator(device, setup_scene, monkeypatch):
    """Scenes always register the PhysX replicator, and all environments simulate correctly."""
    physx_replicate_module = pytest.importorskip("isaaclab_isaacsim.cloner.replicate")

    register_calls: list = []
    real_get_iface = physx_replicate_module.get_physx_replicator_interface

    class SpyInterface:
        def __init__(self, real):
            self._real = real

        def register_replicator(self, *args, **kwargs):
            register_calls.append(args)
            return self._real.register_replicator(*args, **kwargs)

        def __getattr__(self, name):
            return getattr(self._real, name)

    monkeypatch.setattr(
        physx_replicate_module, "get_physx_replicator_interface", lambda: SpyInterface(real_get_iface())
    )

    make_scene, sim = setup_scene
    scene_cfg = make_scene(num_envs=3)
    scene = InteractiveScene(scene_cfg)
    if not scene.physics_backend.startswith("physx"):
        pytest.skip("PhysX replicator registration is only meaningful on a PhysX backend.")
    sim.reset()

    assert len(register_calls) > 0
    # all environments exist and simulate
    assert scene["rigid_obj"].data.root_pos_w.torch.shape[0] == 3
    assert scene["robot"].data.joint_pos.torch.shape[0] == 3
    for _ in range(2):
        sim.step()
        scene.update(sim.get_physics_dt())
    assert torch.isfinite(scene["rigid_obj"].data.root_pos_w.torch).all()
    assert torch.isfinite(scene["robot"].data.joint_pos.torch).all()


def test_collect_asset_cfgs_preserves_declarations_and_resolves_namespaces():
    """Collections, shared assets, and non-spawning sensors feed one plan without parallel manifests."""
    scene = object.__new__(InteractiveScene)
    cube_cfg = RigidObjectCfg(prim_path="{ENV_REGEX_NS}/Cube", spawn=sim_utils.CuboidCfg(size=(0.1, 0.1, 0.1)))
    variants = [sim_utils.ConeCfg(radius=0.1, height=0.2), sim_utils.SphereCfg(radius=0.1)]
    shape_cfg = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Shape", spawn=sim_utils.MultiAssetSpawnerCfg(assets_cfg=variants)
    )
    scene.cfg = SimpleNamespace(
        num_envs=2,
        objects=RigidObjectCollectionCfg(rigid_objects={"cube": cube_cfg, "shape": shape_cfg}),
        ground=AssetBaseCfg(prim_path="/World/Ground", spawn=sim_utils.GroundPlaneCfg()),
        sensor=ContactSensorCfg(prim_path="{ENV_REGEX_NS}/Cube"),
    )
    scene.cloner_cfg = CloneCfg()
    scene._env_fmt = scene.cloner_cfg.clone_template

    cfgs, world_prototypes, weights = scene._collect_asset_cfgs()
    sensor = scene.cfg.sensor
    cube_cfg, shape_cfg = scene.cfg.objects.rigid_objects.values()
    markers = (sensor.visualizer_cfg, sensor.normal_force_visualizer_cfg, sensor.friction_force_visualizer_cfg)
    assert cfgs == [cube_cfg, shape_cfg, scene.cfg.ground, *markers, sensor]
    assert cube_cfg.prim_path == "/World/envs/env_[^/]+/Cube"
    assert shape_cfg.prim_path == "/World/envs/env_[^/]+/Shape"
    assert world_prototypes is weights is None

    scene.cloner_cfg.clone_combinations = [cloner.InclusionSet(assets=["objects"])]
    _, world_prototypes, weights = scene._collect_asset_cfgs()
    assert world_prototypes == ((0, 1), (0, 2))
    np.testing.assert_array_equal(weights, [0.5, 0.5])


def assert_state_equal(s1: dict, s2: dict, path=""):
    """
    Recursively assert that s1 and s2 have the same nested keys
    and that every tensor leaf is exactly equal.
    """
    assert set(s1.keys()) == set(s2.keys()), f"Key mismatch at {path}: {s1.keys()} vs {s2.keys()}"
    for k in s1:
        v1, v2 = s1[k], s2[k]
        subpath = f"{path}.{k}" if path else k
        if isinstance(v1, dict):
            assert isinstance(v2, dict), f"Type mismatch at {subpath}"
            assert_state_equal(v1, v2, path=subpath)
        else:
            # leaf: should be a torch.Tensor
            assert isinstance(v1, torch.Tensor) and isinstance(v2, torch.Tensor), f"Expected tensors at {subpath}"
            if not torch.equal(v1, v2):
                diff = (v1 - v2).abs().max()
                pytest.fail(f"Tensor mismatch at {subpath}, max abs diff = {diff}")


def assert_state_different(s1: dict, s2: dict, path=""):
    """
    Recursively scan s1 and s2 (which must have identical keys) and
    succeed as soon as you find one tensor leaf that differs.
    If you reach the end with everything equal, fail the test.
    """
    assert set(s1.keys()) == set(s2.keys()), f"Key mismatch at {path}: {s1.keys()} vs {s2.keys()}"
    for k in s1:
        v1, v2 = s1[k], s2[k]
        subpath = f"{path}.{k}" if path else k
        if isinstance(v1, dict):
            # recurse; if any nested call returns (i.e. finds a diff), we propagate success
            try:
                assert_state_different(v1, v2, path=subpath)
                return
            except AssertionError:
                continue
        else:
            assert isinstance(v1, torch.Tensor) and isinstance(v2, torch.Tensor), f"Expected tensors at {subpath}"
            if not torch.equal(v1, v2):
                return  # found a difference → success
    pytest.fail(f"No differing tensor found in nested state at {path}")


def _write_two_collider_body(path) -> str:
    """Write a rigid body with a lower ``foot`` and an upper ``body`` collider, each a 0.2 m cube."""
    from pxr import Usd, UsdGeom, UsdPhysics

    stage = Usd.Stage.CreateNew(str(path))
    root = UsdGeom.Xform.Define(stage, "/Tool").GetPrim()
    stage.SetDefaultPrim(root)
    UsdPhysics.RigidBodyAPI.Apply(root)
    UsdPhysics.MassAPI.Apply(root).CreateMassAttr(1.0)
    for name, height in (("foot", -0.2), ("body", 0.0)):
        cube = UsdGeom.Cube.Define(stage, f"/Tool/{name}")
        cube.CreateSizeAttr(0.2)
        cube.AddTranslateOp().Set((0.0, 0.0, height))
        UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
    stage.Save()
    return str(path)


def _falling_cube(name: str, x: float, z: float) -> RigidObjectCfg:
    return RigidObjectCfg(
        prim_path=f"{{ENV_REGEX_NS}}/{name}",
        spawn=sim_utils.CuboidCfg(
            size=(0.2, 0.2, 0.2),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(),
            mass_props=sim_utils.MassPropertiesCfg(mass=1.0),
            collision_props=sim_utils.CollisionPropertiesCfg(),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(x, 0.0, z)),
    )


@configclass
class CollisionFilterSceneCfg(InteractiveSceneCfg):
    """A static support (top at z=0.1) under a stack of two cubes, a lone cube, and a two-collider body."""

    support = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Support",
        spawn=sim_utils.CuboidCfg(size=(2.0, 1.0, 0.2), collision_props=sim_utils.CollisionPropertiesCfg()),
    )
    lower = _falling_cube("Lower", -0.6, 0.4)
    upper = _falling_cube("Upper", -0.6, 0.7)
    sinker = _falling_cube("Sinker", 0.0, 0.4)
    tool = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Tool",
        spawn=sim_utils.UsdFileCfg(usd_path=MISSING),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.6, 0.0, 0.7)),
    )


@pytest.mark.parametrize("physics", [pytest.param("ovphysx", marks=pytest.mark.ov), "newton"])
def test_collision_filter_changes_contacts(tmp_path, physics):
    """Scene collision groups remove exactly the filtered contacts on each physics backend."""
    if physics == "newton":
        physics_cfg = pytest.importorskip("isaaclab_newton.physics").NewtonCfg()
    else:
        pytest.importorskip("ovphysx")
        physics_cfg = pytest.importorskip("isaaclab_ov.physics").OvPhysxCfg()
    # Selectors are environment-independent, as Newton's default MuJoCo contacts require.
    groups = {
        # the stack filters itself: the upper cube falls into the lower one
        "stack": CollisionGroupCfg(prim_path_exprs=(r"{ENV_REGEX_NS}/(Lower|Upper)/.*",), filtered_groups=("stack",)),
        # a group filters another mesh: the lone cube falls through the support
        "sinker": CollisionGroupCfg(prim_path_exprs=(r"{ENV_REGEX_NS}/Sinker/.*",), filtered_groups=("support",)),
        # one collider of a body filters the support: the body rests on its other collider
        "foot": CollisionGroupCfg(prim_path_exprs=(r"{ENV_REGEX_NS}/Tool/foot",), filtered_groups=("support",)),
        "support": CollisionGroupCfg(prim_path_exprs=(r"{ENV_REGEX_NS}/Support/.*",)),
    }
    sim_cfg = SimulationCfg(physics=physics_cfg, device="cuda:0", dt=1.0 / 120.0)
    with build_simulation_context(device="cuda:0", sim_cfg=sim_cfg, add_ground_plane=False) as sim:
        sim._app_control_on_stop_handle = None
        cfg = CollisionFilterSceneCfg(num_envs=2, env_spacing=3.0, collision_filter=groups)
        cfg.tool.spawn.usd_path = _write_two_collider_body(tmp_path / "tool.usda")
        scene = InteractiveScene(cfg)
        sim.reset()
        for _ in range(120):
            sim.step()
            scene.update(sim.get_physics_dt())
        lower, upper, sinker, tool = (
            scene[name].data.root_pos_w.torch[:, 2] for name in ("lower", "upper", "sinker", "tool")
        )

    # unfiltered contacts with the support hold the stack and the body's upper collider
    for height in (lower, upper, tool):
        torch.testing.assert_close(height, torch.full_like(height, 0.2), atol=0.03, rtol=0.0)
    assert (sinker < -0.5).all()


def test_deprecated_collision_settings_warn_and_keep_field_positions():
    """Removed collision switches stay accepted, warn, and keep positional construction of asset configs."""
    with pytest.warns(FutureWarning, match="filter_collisions is deprecated"):
        validate(InteractiveSceneCfg(num_envs=1, env_spacing=1.0, filter_collisions=True))
    with pytest.warns(FutureWarning, match="collision_group is deprecated"):
        validate(AssetBaseCfg(prim_path="/World/Asset", collision_group=-1))
    with pytest.warns(DeprecationWarning, match="filter_collisions\\(\\) is deprecated"):
        cloner.filter_collisions(None, "/physicsScene", "/World/collisions", [])
    names = [field.name for field in dataclasses.fields(AssetBaseCfg)]
    assert names[names.index("init_state") + 1] == "collision_group"
