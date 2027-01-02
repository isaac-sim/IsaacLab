# Copyright (c) 2022-2027, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for Newton replication builder ownership."""

import importlib
from types import SimpleNamespace
from unittest import mock

import newton
import numpy as np
import pytest
import warp as wp
from isaaclab_newton.cloner import copy_newton_clone_source, newton_builder_world_hook
from isaaclab_newton.cloner.newton_clone_utils import replicate_builder_mapping
from isaaclab_newton.physics import NewtonCfg, VBDSolverCfg
from isaaclab_newton.physics.collision_filter import NewtonCollisionFilter, collider_shape_map
from isaaclab_newton.physics.newton_builder import inject_terrain_heightfields

from pxr import Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade

from isaaclab.assets import AssetBaseCfg
from isaaclab.cloner import make_clone_plan
from isaaclab.physics import CollisionGroupCfg
from isaaclab.physics.collision_filter import compile_collision_filter
from isaaclab.sim import SimulationCfg, SimulationContext, SpawnerCfg, build_simulation_context

replicate_module = importlib.import_module("isaaclab_newton.cloner.replicate")


def test_newton_builder_world_hook_owns_one_registration(monkeypatch):
    """The scope rejects duplicates and preserves unrelated hooks during cleanup."""

    def existing(*_args):
        pass

    def temporary(*_args):
        pass

    def added_later(*_args):
        pass

    hooks = [existing]
    monkeypatch.setattr(replicate_module, "_PER_WORLD_BUILDER_HOOKS", hooks)

    with pytest.raises(ValueError, match="stop"):
        with newton_builder_world_hook(temporary):
            assert hooks == [existing, temporary]
            with pytest.raises(RuntimeError, match="already registered"):
                with newton_builder_world_hook(temporary):
                    pass
            assert hooks == [existing, temporary]
            hooks.append(added_later)
            raise ValueError("stop")

    assert hooks == [existing, added_later]

    with pytest.raises(RuntimeError, match="already registered"):
        with newton_builder_world_hook(existing):
            pass
    assert hooks == [existing, added_later]


def test_copy_newton_clone_source_owns_mutable_geometry(monkeypatch):
    """Finalizing a copied prototype must not mutate cloner-retained shape sources."""
    source = newton.ModelBuilder()
    body = source.add_body()
    mesh = newton.Mesh(vertices=[(0, 0, 0), (1, 0, 0), (0, 1, 0)], indices=[0, 1, 2])
    source.add_shape_mesh(body, mesh=mesh)
    sim = SimpleNamespace(backend_manager=SimpleNamespace(get_clone_source_builders=lambda: {"/World/Source": source}))

    copied = copy_newton_clone_source("/World/Source", sim=sim)

    assert copied.shape_source[0] is not source.shape_source[0]


@pytest.mark.parametrize(
    "load_visual_shapes,needs_visualization_step,rgb_array,visual_shapes_required,expected",
    [
        pytest.param(None, False, False, False, False, id="headless"),
        pytest.param(None, True, False, False, True, id="viewer"),
        pytest.param(None, False, True, False, True, id="offscreen"),
        pytest.param(None, False, False, True, True, id="camera"),
        pytest.param(True, False, False, False, True, id="force-visuals"),
        pytest.param(False, True, True, True, False, id="skip-visuals"),
    ],
)
def test_explicit_global_import_uses_global_world(
    monkeypatch, load_visual_shapes, needs_visualization_step, rgb_array, visual_shapes_required, expected
):
    """Global imports honor visual requirements and import shared deformables exactly once."""
    stage = Usd.Stage.CreateInMemory()
    UsdPhysics.Scene.Define(stage, "/physicsScene")
    UsdGeom.Xform.Define(stage, "/World")
    ground = UsdGeom.Cube.Define(stage, "/World/Ground")
    UsdPhysics.CollisionAPI.Apply(ground.GetPrim())
    UsdLux.DistantLight.Define(stage, "/World/Light")
    points = [(0.0, 0.0, 0.0), (0.1, 0.0, 0.0), (0.0, 0.1, 0.0), (0.0, 0.0, 0.1)]
    native_mesh = UsdGeom.TetMesh.Define(stage, "/World/Native/sim")
    native_mesh.CreatePointsAttr(points)
    native_mesh.CreateTetVertexIndicesAttr([(0, 1, 2, 3)])
    root = stage.GetPrimAtPath("/World/Native")
    root.SetMetadata("apiSchemas", Sdf.TokenListOp.CreateExplicit(["OmniPhysicsDeformableBodyAPI"]))
    material = UsdShade.Material.Define(stage, "/World/Native/Material")
    material.GetPrim().CreateAttribute("newton:density", Sdf.ValueTypeNames.Float).Set(1000.0)
    UsdShade.MaterialBindingAPI.Apply(root).Bind(material, materialPurpose="physics")
    global_paths = ("/World/Ground", "/World/Light", "/World/Native")

    imports = []
    add_usd = newton.ModelBuilder.add_usd

    def import_usd(builder, *args, **kwargs):
        imports.append(kwargs)
        return add_usd(builder, *args, **kwargs)

    monkeypatch.setattr(newton.ModelBuilder, "add_usd", import_usd)
    terrain_import = mock.Mock(return_value=[])
    monkeypatch.setattr(replicate_module, "inject_terrain_heightfields", terrain_import)
    manager = SimpleNamespace(
        collision_filter=None,
        inject_sites=mock.Mock(return_value=({}, {})),
        record_clone=mock.Mock(),
        import_exclusions=lambda stage: [],
    )
    sim = SimpleNamespace(
        backend_manager=manager,
        stage=stage,
        device="cpu",
        cfg=SimpleNamespace(
            physics=NewtonCfg(load_visual_shapes=load_visual_shapes), physics_prim_path="/physicsScene", device="cpu"
        ),
        needs_visualization_step=needs_visualization_step,
        can_render_rgb_array=lambda: rgb_array,
        visual_shapes_required=visual_shapes_required,
        _backend_registry=[],
    )
    sim.get_or_create_backend = lambda cfg: SimulationContext.get_or_create_backend(sim, cfg)
    monkeypatch.setattr(SimulationContext, "from_stage", lambda stage=None: sim)
    monkeypatch.setattr(replicate_module, "_PER_WORLD_BUILDER_HOOKS", ())

    env_ids, mapping = np.arange(2, dtype=np.int64), np.empty((0, 2), dtype=np.bool_)
    builder, _ = replicate_module.newton_physics_replicate(sim, (), (), env_ids, mapping, global_paths=global_paths)

    assert [kwargs["root_path"] for kwargs in imports] == ["/physicsScene", *global_paths]
    assert all(kwargs["load_visual_shapes"] is expected for kwargs in imports[1:])
    terrain_import.assert_called_once_with(stage, builder, root_paths=("/physicsScene", *global_paths), device="cpu")
    model = builder.finalize("cpu")
    ground_index = model.shape_label.index("/World/Ground")
    assert model.shape_world.numpy()[ground_index] == -1
    assert model.world_count == 2
    assert model.particle_count == len(points)
    np.testing.assert_array_equal(model.particle_world.numpy(), -1)
    assert "/World/Light" not in model.shape_label  # USD lights are not Newton physics entities.


def test_heightfield_covers_the_entire_quad():
    """Both halves of a sloped USD quad must contribute to the collision surface."""
    stage = Usd.Stage.CreateInMemory()
    mesh = UsdGeom.Mesh.Define(stage, "/Ramp")
    mesh.CreatePointsAttr([(0, 0, 0), (1, 0, 0), (1, 1, 1), (0, 1, 1)])
    mesh.CreateFaceVertexCountsAttr([4])
    mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    mesh.GetPrim().CreateAttribute("newton:heightfield:resolution", Sdf.ValueTypeNames.Float).Set(0.5)

    builder = newton.ModelBuilder()
    inject_terrain_heightfields(stage, builder, root_paths=["/Ramp"])
    np.testing.assert_allclose(builder.shape_source[0].data, [[0.0] * 3, [0.5] * 3, [1.0] * 3], atol=1e-6)


def test_import_skips_registered_exclusions(monkeypatch):
    """Prims an owner registers for exclusion are not imported, and the rest of the robot is."""
    stage = Usd.Stage.CreateInMemory()
    UsdPhysics.Scene.Define(stage, "/physicsScene")
    UsdPhysics.ArticulationRootAPI.Apply(UsdGeom.Xform.Define(stage, "/World/Robot").GetPrim())
    for body in ("head", "pads"):
        UsdPhysics.RigidBodyAPI.Apply(UsdGeom.Cube.Define(stage, f"/World/Robot/{body}").GetPrim())
    for path, joint_type in (
        ("/World/Robot/hinge", UsdPhysics.RevoluteJoint),
        ("/World/Robot/cup_joint", UsdPhysics.Joint),
    ):
        joint = joint_type.Define(stage, path)
        joint.CreateBody0Rel().SetTargets(["/World/Robot/head"])
        joint.CreateBody1Rel().SetTargets(["/World/Robot/pads"])
    UsdPhysics.Joint.Get(stage, "/World/Robot/cup_joint").CreateExcludeFromArticulationAttr(True)
    manager = SimpleNamespace(
        collision_filter=None,
        inject_sites=mock.Mock(return_value=({}, {})),
        record_clone=mock.Mock(),
        import_exclusions=lambda stage: ["/World/Robot/cup_joint"],
    )
    sim = SimpleNamespace(
        backend_manager=manager,
        stage=stage,
        device="cpu",
        cfg=SimpleNamespace(
            physics=NewtonCfg(load_visual_shapes=False), physics_prim_path="/physicsScene", device="cpu"
        ),
        _backend_registry=[],
    )
    sim.get_or_create_backend = lambda cfg: SimulationContext.get_or_create_backend(sim, cfg)
    monkeypatch.setattr(SimulationContext, "from_stage", lambda stage=None: sim)
    monkeypatch.setattr(replicate_module, "_PER_WORLD_BUILDER_HOOKS", ())

    env_ids, mapping = np.arange(1, dtype=np.int64), np.empty((0, 1), dtype=np.bool_)
    builder, _ = replicate_module.newton_physics_replicate(
        sim, (), (), env_ids, mapping, global_paths=("/World/Robot",)
    )

    assert "/World/Robot/hinge" in builder.joint_label
    assert "/World/Robot/cup_joint" not in builder.joint_label


def _author_deformable(stage, path, kind):
    root = UsdGeom.Xform.Define(stage, path).GetPrim()
    root.SetMetadata("apiSchemas", Sdf.TokenListOp.CreateExplicit(["OmniPhysicsDeformableBodyAPI"]))
    points = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)]
    if kind == "volume":
        mesh = UsdGeom.TetMesh.Define(stage, path + "/sim")
        mesh.CreatePointsAttr(points)
        mesh.CreateTetVertexIndicesAttr([(0, 1, 2, 3)])
        visual = UsdGeom.Mesh.Define(stage, path + "/vis")
        visual.CreatePointsAttr([(0.5, 0, 0), (0, 0.5, 0), (0, 0, 0.5)])
        visual.CreateFaceVertexCountsAttr([3])
        visual.CreateFaceVertexIndicesAttr([0, 1, 2])
        schema = "OmniPhysicsVolumeDeformableSimAPI"
    else:
        mesh = UsdGeom.Mesh.Define(stage, path + "/sim")
        mesh.CreatePointsAttr(points[:3])
        mesh.CreateFaceVertexCountsAttr([3])
        mesh.CreateFaceVertexIndicesAttr([0, 1, 2])
        schema = "OmniPhysicsSurfaceDeformableSimAPI"
    mesh.GetPrim().SetMetadata("apiSchemas", Sdf.TokenListOp.CreateExplicit([schema]))
    material = UsdShade.Material.Define(stage, path + "/material")
    for name, value in (("density", 6.0), ("triKe", 123.0), ("kMu", 456.0)):
        material.GetPrim().CreateAttribute("newton:" + name, Sdf.ValueTypeNames.Float).Set(value)
    UsdShade.MaterialBindingAPI.Apply(root).Bind(material, materialPurpose="physics")


@pytest.mark.parametrize("heterogeneous", [False, True], ids=["batched", "heterogeneous"])
def test_imported_deformables_follow_plan_and_publish_geometry(heterogeneous):
    """Import each prototype once and bind native/embedded visuals without inspecting generated clones."""
    sim_cfg = SimulationCfg(device="cpu", physics=NewtonCfg(solver_cfg=VBDSolverCfg(), load_visual_shapes=False))
    with build_simulation_context(sim_cfg=sim_cfg) as sim:
        stage = sim.stage
        UsdGeom.SetStageUpAxis(stage, "Z")
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        UsdPhysics.Scene.Define(stage, "/physicsScene")
        volume_world = int(heterogeneous)
        volume_path = f"/World/env_{volume_world}/Volume"
        cloth_name = "Robot/Cloth"
        _author_deformable(stage, f"/World/env_0/{cloth_name}", "surface")
        _author_deformable(stage, volume_path, "volume")
        _author_deformable(stage, "/Shared/Cloth", "surface")
        positions = np.asarray([[0, 0, 0], [2, 0, 0], [4, 0, 0]], dtype=np.float32)
        if heterogeneous:
            UsdGeom.Xform.Define(stage, "/World/env_1").AddTranslateOp().Set(tuple(positions[1].astype(float)))
        rotations = np.asarray([[0, 0, 0, 1], [0, 0, 0, 1], [0, 0, 2**-0.5, 2**-0.5]], dtype=np.float32)
        assets = (
            AssetBaseCfg(
                prim_path=f"/World/env_[^/]+/{cloth_name}",
                spawn=SpawnerCfg(spawn_path=f"/World/env_0/{cloth_name}"),
            ),
            AssetBaseCfg(prim_path="/World/env_[^/]+/Volume", spawn=SpawnerCfg(spawn_path=volume_path)),
            AssetBaseCfg(prim_path="/Shared/Cloth"),
        )
        assets += (AssetBaseCfg(prim_path="/World/env_[^/]+/Robot", spawn=SpawnerCfg(spawn_path="/World/env_0/Robot")),)
        prototypes = ((3,), (0, 1)) if heterogeneous else ((0, 1, 3),)
        layout = np.array([0, int(heterogeneous), 0])
        placement = dict(env_template="/World/env_{}", positions=positions)
        plan = make_clone_plan(
            assets, prototypes, 3, shared_assets=(2,), clone_strategy=lambda _weights, _count: layout, **placement
        )
        sim.set_clone_plan(plan)
        options = dict(
            plan=plan, asset_prototype_ids=tuple(range(len(assets))), positions=positions, quaternions=rotations
        )
        builder, _, _ = replicate_module._replicate_newton(stage, np.arange(3), sim, **options)
        sim.reset()
        native = sim.backend_manager.backend
        stage.RemovePrim("/World")
        stage.RemovePrim("/Shared")

        expected_counts = [3, 7, 3] if heterogeneous else [7, 7, 7]
        assert builder.particle_count == sum(expected_counts) + 3
        np.testing.assert_array_equal(np.bincount(np.asarray(builder.particle_world) + 1), [3, *expected_counts])
        assert native.deformable_ranges["/Shared/Cloth"] == (0, 3, "surface")
        points = sim.get_scene_data_provider().get_geometry_points()
        expected_paths = {"/Shared/Cloth/sim"}
        local_vertices = np.asarray([(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)], dtype=np.float32)
        for world in range(3):
            kinds = ("Cloth",) if heterogeneous and world != 1 else ("Cloth", "Volume")
            for name in kinds:
                path = f"/World/env_{world}/{cloth_name if name == 'Cloth' else name}"
                start, count, _ = native.deformable_ranges[path]
                xform = wp.transform(positions[world], rotations[world])
                expected = np.asarray([wp.transform_point(xform, wp.vec3(p)) for p in local_vertices[:count]])
                np.testing.assert_allclose(
                    native.state_0.particle_q.numpy()[start : start + count], expected, atol=1e-6
                )
                visual_path = path + ("/sim" if name == "Cloth" else "/vis")
                expected_paths.add(visual_path)
                if name == "Cloth":
                    assert points[visual_path].ptr == native.state_0.particle_q.ptr + start * 12
                    np.testing.assert_allclose(points[visual_path].numpy(), expected, atol=1e-6)
                else:
                    np.testing.assert_allclose(points[visual_path].numpy(), (expected[1:] + expected[0]) / 2, atol=1e-6)
        assert set(points) == expected_paths
        np.testing.assert_allclose(np.asarray(builder.tri_materials)[builder._surface_tri_start, 0], 123.0)
        np.testing.assert_allclose(np.asarray(builder.tet_materials)[:, 0], 456.0)
        for tet, pose in zip(builder.tet_indices, builder.tet_poses, strict=True):
            vertices = np.asarray(builder.particle_q)[tet]
            np.testing.assert_allclose((vertices[1:] - vertices[0]).T @ pose, np.eye(3), atol=1e-6)
        np.testing.assert_allclose(builder.particle_radius, 0.008)


def _builder_with_colliders(*paths: str) -> newton.ModelBuilder:
    builder = newton.ModelBuilder()
    for path in paths:
        body = builder.add_body(label=path.rpartition("/")[0])
        builder.add_shape_box(body, hx=0.1, hy=0.1, hz=0.1, label=path)
    return builder


def _replicate(
    groups: dict[str, CollisionGroupCfg],
    sources: tuple[str, ...],
    mapping: np.ndarray,
    source_builders: dict[str, newton.ModelBuilder],
    builder: newton.ModelBuilder | None = None,
    uniform_worlds: bool = False,
    particles: dict[str, tuple[int, int]] | None = None,
) -> tuple[newton.ModelBuilder, dict[tuple[int, int], int]]:
    builder = newton.ModelBuilder() if builder is None else builder
    num_worlds = mapping.shape[1]
    worlds = tuple(tuple(np.flatnonzero(mapping[:, i])) for i in range(num_worlds))
    plan = make_clone_plan(
        tuple(
            SimpleNamespace(prim_path=source.replace("env_0", "env_.*"), spawn=SimpleNamespace(spawn_path=source))
            for source in sources
        ),
        worlds,
        num_worlds,
    )
    source_shapes = {
        source: collider_shape_map(
            source_builder,
            {
                path: index
                for index, path in enumerate(source_builder.shape_label)
                if isinstance(path, str) and path.startswith("/") and "_convex_" not in path
            },
        )
        for source, source_builder in source_builders.items()
    }
    collision_filter = NewtonCollisionFilter(
        compile_collision_filter(groups, plan.env_template),
        plan,
        builder,
        source_builders,
        source_shapes,
        uniform_worlds=uniform_worlds,
    )
    offsets, particle_ranges = {}, {}

    def record(source, destination, shape_offset, particle_offset):
        collision_filter.record_copy(source, destination, shape_offset)
        for path, (start, count) in (particles or {}).items():
            particle_ranges[path.replace(source, destination)] = (particle_offset + start, count)
        world = int(destination.split("env_")[1].split("/")[0])
        offsets[sources.index(source), world] = shape_offset

    replicate_builder_mapping(
        builder,
        plan,
        np.zeros((num_worlds, 3), dtype=np.float32),
        np.tile(np.asarray((0.0, 0.0, 0.0, 1.0), dtype=np.float32), (num_worlds, 1)),
        source_builders,
        source_inverse={source: np.array((0, 0, 0, 0, 0, 0, 1), dtype=np.float32) for source in sources},
        env_ids=np.arange(num_worlds),
        source_builder_added=record,
    )
    collision_filter.apply_to_replicated_builder(builder, particle_ranges)
    return builder, offsets


def _denied_labels(builder: newton.ModelBuilder) -> set[frozenset[str]]:
    return {
        frozenset((builder.shape_label[first], builder.shape_label[second]))
        for first, second in builder.shape_collision_filter_pairs
    }


def test_three_groups_filter_only_robot_support_per_environment():
    sources = tuple(f"/World/envs/env_0/{name}" for name in ("Robot", "Object", "Support"))
    source_builders = {source: _builder_with_colliders(f"{source}/collider") for source in sources}
    mapping = np.ones((3, 2), dtype=np.bool_)
    groups = {
        "robot": CollisionGroupCfg(prim_path_exprs=(r"{ENV_REGEX_NS}/Robot/collider",), filtered_groups=("supports",)),
        "objects": CollisionGroupCfg(prim_path_exprs=(r"{ENV_REGEX_NS}/Object/collider",)),
        "supports": CollisionGroupCfg(prim_path_exprs=(r"{ENV_REGEX_NS}/Support/collider",)),
    }
    builder, _ = _replicate(groups, sources, mapping, source_builders)

    assert _denied_labels(builder) == {
        frozenset((f"/World/envs/env_{env}/Robot/collider", f"/World/envs/env_{env}/Support/collider"))
        for env in range(2)
    }

    # MuJoCo contacts apply the first world's filters to every world, so selectors must not depend on the world.
    groups["robot"] = CollisionGroupCfg(
        prim_path_exprs=(r"/World/envs/env_1/Robot/collider",), filtered_groups=("supports",)
    )
    source_builders = {source: _builder_with_colliders(f"{source}/collider") for source in sources}
    with pytest.raises(ValueError, match="differently across worlds"):
        _replicate(groups, sources, mapping, source_builders, uniform_worlds=True)


def test_generated_collider_shapes_use_compact_homogeneous_filtering():
    source = "/World/envs/env_0"
    source_builder = _builder_with_colliders(f"{source}/Robot/collider", f"{source}/Support/collider")
    robot_primary, support = 0, 1
    robot_part = source_builder.add_shape_box(
        source_builder.shape_body[robot_primary],
        hx=0.1,
        hy=0.1,
        hz=0.1,
        label=f"{source}/Robot/collider_convex_1",
    )
    source_shapes = {
        source: collider_shape_map(
            source_builder,
            {f"{source}/Robot/collider": robot_primary, f"{source}/Support/collider": support},
        )
    }
    groups = {
        "robot": CollisionGroupCfg(prim_path_exprs=(r"{ENV_REGEX_NS}/Robot/collider",), filtered_groups=("support",)),
        "support": CollisionGroupCfg(prim_path_exprs=(r"{ENV_REGEX_NS}/Support/collider",)),
    }
    num_worlds = 1024
    mapping = np.ones((1, num_worlds), dtype=np.bool_)
    builder, _ = _replicate(groups, (source,), mapping, {source: source_builder})
    assert source_shapes[source][f"{source}/Robot/collider"] == (robot_primary, robot_part)
    local_pairs = set(source_builder.shape_collision_filter_pairs)
    assert {(min(shape, support), max(shape, support)) for shape in (robot_primary, robot_part)} <= local_pairs
    assert len(builder.shape_collision_filter_pairs) == num_worlds * len(local_pairs)


def test_inverted_group_filters_unmatched_local_and_global_shapes():
    source = "/World/envs/env_0/Tool"
    source_builder = _builder_with_colliders(f"{source}/selected")
    source_builder.add_shape_box(source_builder.add_body(), hx=0.1, hy=0.1, hz=0.1)
    global_builder = _builder_with_colliders("/World/Ground/collider")
    mapping = np.ones((1, 2), dtype=np.bool_)
    groups = {
        "selected": CollisionGroupCfg(prim_path_exprs=(r"{ENV_REGEX_NS}/Tool/selected",), invert_filtered_groups=True)
    }
    builder, offsets = _replicate(groups, (source,), mapping, {source: source_builder}, global_builder)

    expected = set()
    for world in range(2):
        selected, unmatched = offsets[0, world], offsets[0, world] + 1
        expected.update({(0, selected), (min(selected, unmatched), max(selected, unmatched))})
    assert set(builder.shape_collision_filter_pairs) == expected


def test_groups_filter_particle_contact_of_shapes():
    source = "/World/envs/env_0"
    names = ("Robot", "Cup", "Table")
    source_builder = _builder_with_colliders(*(f"{source}/{name}/collider" for name in names))
    source_builder.add_particle((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), 1.0)
    source_builder.add_particle((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), 1.0)
    groups = {
        "robot": CollisionGroupCfg(prim_path_exprs=(r"{ENV_REGEX_NS}/Robot/.*",), filtered_groups=("media",)),
        "cup": CollisionGroupCfg(
            prim_path_exprs=(r"{ENV_REGEX_NS}/Cup/.*",), filtered_groups=("media",), invert_filtered_groups=True
        ),
        "media": CollisionGroupCfg(prim_path_exprs=(r"{ENV_REGEX_NS}/Media/.*",)),
    }
    mapping = np.ones((1, 2), dtype=np.bool_)
    particles = {f"{source}/Media/points": (0, 2)}
    builder, offsets = _replicate(groups, (source,), mapping, {source: source_builder}, particles=particles)

    collide_particles = int(newton.ShapeFlags.COLLIDE_PARTICLES)
    for world in range(2):
        flags = [builder.shape_flags[offsets[0, world] + index] & collide_particles for index in range(len(names))]
        assert flags == [0, collide_particles, collide_particles]

    # Newton enables particle contact per shape, so a shape cannot filter only some of the particle prims it reaches.
    groups["water"] = CollisionGroupCfg(prim_path_exprs=(r"{ENV_REGEX_NS}/Water/.*",))
    particles = {f"{source}/Media/points": (0, 1), f"{source}/Water/points": (1, 1)}
    source_builder = _builder_with_colliders(*(f"{source}/{name}/collider" for name in names))
    source_builder.add_particle((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), 1.0)
    source_builder.add_particle((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), 1.0)
    with pytest.raises(ValueError, match="some particle prims but not others"):
        _replicate(groups, (source,), mapping, {source: source_builder}, particles=particles)


def test_importer_filtered_pairs_remain_replicated_alongside_declarative_policy():
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdPhysics.Scene.Define(stage, "/physicsScene")
    source = "/World/envs/env_0"
    colliders = {}
    for name in ("A", "B", "C"):
        body = UsdGeom.Xform.Define(stage, f"{source}/{name}")
        UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
        collider = UsdGeom.Cube.Define(stage, f"{source}/{name}/collider").GetPrim()
        UsdPhysics.CollisionAPI.Apply(collider)
        colliders[name] = collider
    UsdPhysics.FilteredPairsAPI.Apply(colliders["A"]).CreateFilteredPairsRel().AddTarget(colliders["B"].GetPath())
    groups = {
        "b": CollisionGroupCfg(prim_path_exprs=(r"{ENV_REGEX_NS}/B/collider",), filtered_groups=("c",)),
        "c": CollisionGroupCfg(prim_path_exprs=(r"{ENV_REGEX_NS}/C/collider",)),
    }
    plan = make_clone_plan((AssetBaseCfg(prim_path="/World/envs/env_.*"),), ((0,),), 2)
    with build_simulation_context(
        device="cpu", sim_cfg=SimulationCfg(physics=NewtonCfg(load_visual_shapes=False))
    ) as sim:
        sim.backend_manager.apply_collision_filter(plan, compile_collision_filter(groups, plan.env_template))
        builder, *_ = replicate_module._replicate_newton(stage, np.arange(2), sim, plan=plan, asset_prototype_ids=(0,))

    assert _denied_labels(builder) == {
        frozenset((f"/World/envs/env_{env}/{first}/collider", f"/World/envs/env_{env}/{second}/collider"))
        for env in range(2)
        for first, second in (("A", "B"), ("B", "C"))
    }
