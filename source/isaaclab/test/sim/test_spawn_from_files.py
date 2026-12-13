# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import os
from types import SimpleNamespace

import numpy as np
import pytest
import trimesh
from isaaclab_ov.sim.schemas import PhysxRigidBodyCfg
from PIL import Image

from pxr import Usd, UsdGeom, UsdPhysics, UsdShade

import isaaclab
import isaaclab.sim as sim_utils
from isaaclab.sim.spawners.from_files.from_files import spawn_from_usd_file
from isaaclab.sim.spawners.materials.physics_materials_cfg import UsdPhysicsRigidBodyMaterialCfg
from isaaclab.utils.assets import ISAACLAB_NUCLEUS_DIR
from isaaclab.utils.version import standalone_importers_available

pytestmark = pytest.mark.integration


@pytest.fixture
def sim():
    """Create a blank new stage for each test."""
    stage = sim_utils.create_new_stage()
    yield SimpleNamespace(stage=stage)


@pytest.mark.isaacsim_ci
def test_spawn_usd(sim):
    """Test loading prim from Usd file."""
    # Spawn cone
    cfg = sim_utils.UsdFileCfg(usd_path=f"{ISAACLAB_NUCLEUS_DIR}/Robots/FrankaEmika/Legacy/panda_instanceable.usd")
    prim = cfg.func("/World/Franka", cfg)
    # Check validity
    assert prim.IsValid()
    assert sim.stage.GetPrimAtPath("/World/Franka").IsValid()
    assert prim.GetPrimTypeInfo().GetTypeName() == "Xform"


@pytest.mark.isaacsim_ci
def test_spawn_usd_mesh_collision_props_target_colliders(sim, tmp_path):
    """Bare props reach all colliders; a pattern narrows the target without cooking visuals."""
    asset_path = tmp_path / "asset.usda"
    asset = Usd.Stage.CreateNew(str(asset_path))
    asset.SetDefaultPrim(UsdGeom.Xform.Define(asset, "/Asset").GetPrim())
    for name in ("left", "right"):
        UsdPhysics.CollisionAPI.Apply(UsdGeom.Mesh.Define(asset, f"/Asset/{name}").GetPrim())
    UsdGeom.Mesh.Define(asset, "/Asset/visual")
    asset.Save()

    bare = sim_utils.UsdFileCfg(
        usd_path=str(asset_path),
        mesh_collision_props=sim_utils.UsdPhysicsMeshCollisionCfg(mesh_approximation_name="convexHull"),
    )
    bare.func("/World/Bare", bare)
    sphere = sim_utils.UsdPhysicsMeshCollisionCfg(mesh_approximation_name="boundingSphere")
    mapped = bare.replace(mesh_collision_props={"/right": [sphere]})
    mapped.func("/World/Mapped", mapped)

    for name in ("left", "right"):
        prim = sim.stage.GetPrimAtPath(f"/World/Bare/{name}")
        assert prim.GetAttribute("physics:approximation").Get() == "convexHull"
    mapped_right = sim.stage.GetPrimAtPath("/World/Mapped/right")
    assert mapped_right.GetAttribute("physics:approximation").Get() == "boundingSphere"
    assert not sim.stage.GetPrimAtPath("/World/Mapped/left").HasAPI(UsdPhysics.MeshCollisionAPI)
    assert not sim.stage.GetPrimAtPath("/World/Bare/visual").HasAPI(UsdPhysics.MeshCollisionAPI)


@pytest.mark.isaacsim_ci
def test_spawn_usd_fails(sim):
    """Test loading prim from Usd file fails when asset usd path is invalid."""
    # Spawn cone
    cfg = sim_utils.UsdFileCfg(usd_path=f"{ISAACLAB_NUCLEUS_DIR}/Robots/FrankaEmika/panda2_instanceable.usd")

    with pytest.raises(FileNotFoundError):
        cfg.func("/World/Franka", cfg)


@pytest.mark.isaacsim_ci
def test_spawn_urdf(sim):
    """Test loading prim from URDF file into a scene that already holds another asset."""
    if not standalone_importers_available():
        pytest.skip("isaacsim_urdf_importer is not installed in this environment.")
    # The first spawn builds USD's schema registry before the converter loads the importer,
    # so the PhysX schemas the importer applies must already be part of it. Reusing a cached
    # conversion would skip the importer.
    ground = sim_utils.CuboidCfg(size=(1.0, 1.0, 0.1))
    ground.func("/World/Ground", ground)
    # Spawn franka from the repository's URDF; the converter loads the importer itself
    cfg = sim_utils.UrdfFileCfg(
        asset_path=os.path.join(
            os.path.dirname(isaaclab.__file__), "controllers", "config", "data", "lula_franka_gen.urdf"
        ),
        force_usd_conversion=True,
        fix_base=True,
        joint_drive=sim_utils.UrdfConverterCfg.JointDriveCfg(
            gains=sim_utils.UrdfConverterCfg.JointDriveCfg.PDGainsCfg(stiffness=None, damping=None)
        ),
    )
    prim = cfg.func("/World/Franka", cfg)
    # Check validity
    assert prim.IsValid()
    assert sim.stage.GetPrimAtPath("/World/Franka").IsValid()
    assert prim.GetPrimTypeInfo().GetTypeName() == "Xform"


@pytest.mark.isaacsim_ci
def test_spawn_ground_plane(sim):
    """Test loading prim for the ground plane from grid world USD."""
    # Spawn ground plane
    cfg = sim_utils.GroundPlaneCfg(color=(0.1, 0.1, 0.1), size=(10.0, 20.0))
    prim = cfg.func("/World/ground_plane", cfg)
    # Check validity
    assert prim.IsValid()
    assert sim.stage.GetPrimAtPath("/World/ground_plane").IsValid()
    assert prim.GetPrimTypeInfo().GetTypeName() == "Xform"

    mesh = UsdGeom.Mesh(sim.stage.GetPrimAtPath("/World/ground_plane/Environment/Geometry"))
    assert [tuple(uv) for uv in UsdGeom.PrimvarsAPI(mesh).GetPrimvar("st").Get()] == [
        (-2.5, -5.0),
        (2.5, -5.0),
        (2.5, 5.0),
        (-2.5, 5.0),
    ]

    shader = UsdShade.Shader.Get(sim.stage, "/World/ground_plane/Looks/theGrid/Shader")
    assert tuple(shader.GetInput("diffuse_tint").Get()) == pytest.approx((0.1, 0.1, 0.1))


# tetrahedron with one color per vertex
_TET_VERTICES = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)]
_TET_FACES = [(0, 2, 1), (0, 1, 3), (0, 3, 2), (1, 2, 3)]
_CONVEX_HULL_COLLIDER = dict(
    collision_props=[sim_utils.UsdPhysicsCollisionCfg(collision_enabled=True)],
    mesh_collision_props=[sim_utils.UsdPhysicsMeshCollisionCfg(mesh_approximation_name="convexHull")],
)


@pytest.mark.isaacsim_ci
def test_spawn_mesh_from_triangle_data(sim):
    """Test spawning in-memory triangle data as a colored rigid body with a convex-hull collider."""
    cfg = sim_utils.MeshFileCfg(
        mesh=sim_utils.MeshFileCfg.TriangleMeshCfg(
            vertices=_TET_VERTICES, faces=_TET_FACES, vertex_colors=[(255, 0, 0)] * len(_TET_VERTICES)
        ),
        rigid_props=[sim_utils.UsdPhysicsRigidBodyCfg(rigid_body_enabled=True)],
        mass_props=[sim_utils.MassCfg(mass=2.0)],
        **_CONVEX_HULL_COLLIDER,
    )
    prim = cfg.func("/World/Object", cfg)

    assert prim.HasAPI(UsdPhysics.RigidBodyAPI)
    assert UsdPhysics.MassAPI(prim).GetMassAttr().Get() == pytest.approx(2.0)
    mesh_prim = sim.stage.GetPrimAtPath("/World/Object/mesh")
    assert mesh_prim.HasAPI(UsdPhysics.CollisionAPI)
    assert UsdPhysics.MeshCollisionAPI(mesh_prim).GetApproximationAttr().Get() == "convexHull"
    assert list(UsdGeom.Mesh(mesh_prim).GetDisplayColorAttr().Get()[0]) == [1.0, 0.0, 0.0]


@pytest.mark.isaacsim_ci
def test_spawn_mesh_from_file(sim, tmp_path):
    """Test that a mesh file with two placed parts is converted into one colored, collidable rigid body."""
    scene = trimesh.Scene()
    red_box = trimesh.creation.box(extents=(1.0, 1.0, 1.0))
    red_box.visual.vertex_colors = (255, 0, 0, 255)
    scene.add_geometry(red_box)
    # glTF stores the texture as a PBR base color
    blue_box = trimesh.creation.box(extents=(1.0, 1.0, 1.0))
    # A detail away from the vertices must survive conversion, even when every vertex samples blue.
    image = Image.new("RGB", (5, 5), (0, 0, 255))
    image.putpixel((2, 2), (0, 255, 0))
    uv = blue_box.vertices[:, :2] + 0.5
    blue_box.visual = trimesh.visual.TextureVisuals(uv=uv, image=image)
    scene.add_geometry(blue_box, transform=trimesh.transformations.translation_matrix((2.0, 0.0, 0.0)))
    mesh_path = str(tmp_path / "two_boxes.glb")
    scene.export(mesh_path)

    cfg = sim_utils.MeshFileCfg(
        mesh=mesh_path,
        rigid_props=[sim_utils.UsdPhysicsRigidBodyCfg(rigid_body_enabled=True)],
        mass_props=[sim_utils.MassCfg(mass=2.0)],
        **_CONVEX_HULL_COLLIDER,
    )
    prim = cfg.func("/World/Object", cfg)

    assert prim.HasAPI(UsdPhysics.RigidBodyAPI)
    assert UsdPhysics.MassAPI(prim).GetMassAttr().Get() == pytest.approx(2.0)
    meshes = [p for p in Usd.PrimRange(prim, Usd.TraverseInstanceProxies()) if p.IsA(UsdGeom.Mesh)]
    assert len(meshes) == 1
    mesh = UsdGeom.Mesh(meshes[0])
    # both boxes are merged, with the second one's placement baked into its points
    assert len(mesh.GetPointsAttr().Get()) == 16
    assert [list(corner) for corner in mesh.GetExtentAttr().Get()] == [[-0.5, -0.5, -0.5], [2.5, 0.5, 0.5]]
    assert {tuple(color) for color in mesh.GetDisplayColorAttr().Get()} == {(1.0, 0.0, 0.0), (0.0, 0.0, 1.0)}

    (subset,) = UsdShade.MaterialBindingAPI(mesh).GetMaterialBindSubsets()
    material, _ = UsdShade.MaterialBindingAPI(subset).ComputeBoundMaterial()
    surface, _, _ = material.ComputeSurfaceSource()
    assert surface.GetIdAttr().Get() == "UsdPreviewSurface"
    sampler, _, _ = surface.GetInput("diffuseColor").GetConnectedSource()
    reader, _, _ = sampler.GetInput("st").GetConnectedSource()
    st = UsdGeom.PrimvarsAPI(mesh).GetPrimvar(reader.GetInput("varname").Get())
    assert st.GetInterpolation() == UsdGeom.Tokens.vertex
    # The textured subset must refer to the translated box in the merged mesh.
    indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)[subset.GetIndicesAttr().Get()]
    points = np.asarray(mesh.GetPointsAttr().Get())[indices]
    np.testing.assert_allclose(np.asarray(st.Get())[indices], points[..., :2] - [1.5, -0.5])
    with Image.open(sampler.GetInput("file").Get().resolvedPath) as texture:
        np.testing.assert_array_equal(np.asarray(texture.convert("RGB")), np.asarray(image))

    assert meshes[0].HasAPI(UsdPhysics.CollisionAPI)
    assert UsdPhysics.MeshCollisionAPI(meshes[0]).GetApproximationAttr().Get() == "convexHull"


@pytest.mark.isaacsim_ci
def test_mesh_outputs_share_directory_without_overwriting_assets(tmp_path):
    """Reopening one output must still resolve its original prototype and texture."""
    out_dir = tmp_path / "shared_out"
    outputs = [
        ("first.usd", True, (255, 0, 0)),
        ("second.usd", True, (0, 255, 0)),
        ("first.usda", False, (0, 0, 255)),
    ]
    for width, (usd_name, instanceable, rgb) in enumerate(outputs, start=1):
        src_dir = tmp_path / str(width)
        src_dir.mkdir()
        box = trimesh.creation.box(extents=(width, 1.0, 1.0))
        tex = Image.new("RGB", (4, 4), rgb)
        box.visual = trimesh.visual.TextureVisuals(uv=box.vertices[:, :2] + 0.5, image=tex)
        src_mesh = src_dir / "model.glb"
        box.export(str(src_mesh))
        sim_utils.MeshConverter(
            sim_utils.MeshConverterCfg(
                asset_path=str(src_mesh),
                usd_dir=str(out_dir),
                usd_file_name=usd_name,
                make_instanceable=instanceable,
            )
        )

    for width, (usd_name, _, expected_rgb) in enumerate(outputs, start=1):
        stage = Usd.Stage.Open(str(out_dir / usd_name))
        prims = Usd.PrimRange.Stage(stage, Usd.TraverseInstanceProxies())
        mesh = next(prim for prim in prims if prim.IsA(UsdGeom.Mesh))
        points = np.asarray(UsdGeom.Mesh(mesh).GetPointsAttr().Get())
        np.testing.assert_allclose(np.ptp(points, axis=0), (width, 1.0, 1.0))
        mat, _ = UsdShade.MaterialBindingAPI(mesh).ComputeBoundMaterial()
        surf, _, _ = mat.ComputeSurfaceSource()
        tex_shader, _, _ = surf.GetInput("diffuseColor").GetConnectedSource()
        with Image.open(tex_shader.GetInput("file").Get().resolvedPath) as loaded:
            np.testing.assert_array_equal(np.asarray(loaded.convert("RGB"))[0, 0], expected_rgb)


@pytest.mark.isaacsim_ci
def test_spawn_usd_with_compliant_contact_material(sim):
    """Test loading prim from USD file with physics material applied to a prim, several prims, or none."""
    usd_file_path = f"{ISAACLAB_NUCLEUS_DIR}/TacSL/gelsight_r15_finger/gelsight_r15_finger.usd"
    cases = [
        ("/World/RobotStr", "elastomer", ["elastomer"]),
        ("/World/RobotList", ["elastomer", "gelsight_finger"], ["elastomer", "gelsight_finger"]),
        ("/World/RobotNone", None, []),
    ]
    for prim_path, material_prim_path, material_links in cases:
        spawn_cfg = sim_utils.UsdFileWithCompliantContactCfg(
            usd_path=usd_file_path,
            rigid_props=PhysxRigidBodyCfg(disable_gravity=True),
            compliant_contact_stiffness=1000.0,
            compliant_contact_damping=100.0,
            physics_material_prim_path=material_prim_path,
        )
        prim = spawn_cfg.func(prim_path, spawn_cfg)

        # Check validity
        assert prim.IsValid()
        assert sim.stage.GetPrimAtPath(prim_path).IsValid()
        assert prim.GetPrimTypeInfo().GetTypeName() == "Xform"

        # Check that the physics material was applied only to the specified prims
        for link_name in ["elastomer", "gelsight_finger"]:
            material_prim = sim.stage.GetPrimAtPath(f"{prim_path}/{link_name}/compliant_material")
            if link_name not in material_links:
                assert not material_prim.IsValid(), (prim_path, link_name)
                continue
            assert material_prim.IsValid(), (prim_path, link_name)
            assert material_prim.GetAttribute("physxMaterial:compliantContactStiffness").Get() == 1000.0
            assert material_prim.GetAttribute("physxMaterial:compliantContactDamping").Get() == 100.0


@pytest.mark.parametrize("cfg_type", [sim_utils.UsdFileCfg, sim_utils.MjcfFileCfg])
def test_file_override_uninstances_colliders(tmp_path, cfg_type):
    """Converted assets honor ``make_uninstanceable`` so overrides can author on their instanced prims."""
    asset_path = str(tmp_path / "asset.usda")
    asset = Usd.Stage.CreateNew(asset_path)
    asset.SetDefaultPrim(UsdGeom.Xform.Define(asset, "/Robot").GetPrim())
    UsdPhysics.CollisionAPI.Apply(UsdGeom.Cube.Define(asset, "/Prototypes/body/geom").GetPrim())
    body = asset.DefinePrim("/Robot/body")
    body.GetReferences().AddInternalReference("/Prototypes/body")
    body.SetInstanceable(True)
    asset.Save()
    stage = Usd.Stage.CreateInMemory()

    cfg = cfg_type(make_uninstanceable=True, physics_material=UsdPhysicsRigidBodyMaterialCfg(static_friction=0.73))
    with sim_utils.use_stage(stage):
        spawn_from_usd_file("/World/Robot", asset_path, cfg)

    geom = stage.GetPrimAtPath("/World/Robot/body/geom")
    assert geom.IsValid()
    assert not geom.IsInstanceProxy()
    assert not stage.GetPrimAtPath("/World/Robot/body").IsInstance()
    material = stage.GetPrimAtPath("/World/Robot/material")
    bound, _ = UsdShade.MaterialBindingAPI(geom).ComputeBoundMaterial(materialPurpose="physics")
    assert bound.GetPath() == material.GetPath()
    assert material.GetAttribute("physics:staticFriction").Get() == pytest.approx(0.73)
