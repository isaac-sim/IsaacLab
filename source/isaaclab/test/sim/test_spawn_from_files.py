# Copyright (c) 2022-2027, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import trimesh
from isaaclab_ov.sim.schemas import PhysxCollisionCfg, PhysxRigidBodyCfg
from PIL import Image

from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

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
        asset_path=os.path.join(os.path.dirname(__file__), "urdfs", "franka.urdf"),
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


def test_mesh_converter_requires_an_asset_path():
    """Report an incomplete mesh config before the converter attempts file access."""
    with pytest.raises(TypeError, match="asset_path"):
        sim_utils.MeshConverterCfg().validate()


def test_spawn_mesh_from_file(sim, tmp_path):
    """A textured GLB keeps its placement, collision and texture when other conversions share its directory."""
    scene = trimesh.Scene()
    red_box = trimesh.creation.box()
    red_box.visual.vertex_colors = (255, 0, 0, 255)
    scene.add_geometry(red_box)
    # A detail away from the vertices must survive even when every vertex samples blue.
    image = Image.new("RGB", (5, 5), (0, 0, 255))
    image.putpixel((2, 2), (0, 255, 0))
    blue_box = trimesh.creation.box()
    blue_box.visual = trimesh.visual.TextureVisuals(uv=blue_box.vertices[:, :2] + 0.5, image=image)
    scene.add_geometry(blue_box, transform=trimesh.transformations.translation_matrix((2.0, 0.0, 0.0)))
    mesh_path = str(tmp_path / "model.glb")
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
    (mesh_prim,) = (p for p in Usd.PrimRange(prim, Usd.TraverseInstanceProxies()) if p.IsA(UsdGeom.Mesh))
    assert mesh_prim.HasAPI(UsdPhysics.CollisionAPI)
    assert UsdPhysics.MeshCollisionAPI(mesh_prim).GetApproximationAttr().Get() == "convexHull"

    # The first two outputs share a prototype directory. The last two differ only in their extension.
    (reference,) = prim.GetMetadata("references").GetAddedOrExplicitItems()
    original = Path(reference.assetPath)
    siblings = [("other.usd", True, 2.0, (0, 255, 0)), ("other.usda", False, 3.0, (255, 0, 0))]
    for name, instanceable, width, rgb in siblings:
        src = tmp_path / name / "model.glb"
        src.parent.mkdir()
        box = trimesh.creation.box(extents=(width, 1.0, 1.0))
        box.visual = trimesh.visual.TextureVisuals(uv=box.vertices[:, :2] + 0.5, image=Image.new("RGB", (4, 4), rgb))
        box.export(str(src))
        sim_utils.MeshConverter(
            sim_utils.MeshConverterCfg(
                asset_path=str(src), usd_dir=str(original.parent), usd_file_name=name, make_instanceable=instanceable
            )
        )

    # Reopen all outputs after the last write to catch overwritten prototypes and textures.
    for name, _, width, rgb in siblings:
        stage = Usd.Stage.Open(str(original.parent / name))
        (box_prim,) = (p for p in Usd.PrimRange.Stage(stage, Usd.TraverseInstanceProxies()) if p.IsA(UsdGeom.Mesh))
        points = np.asarray(UsdGeom.Mesh(box_prim).GetPointsAttr().Get())
        np.testing.assert_allclose(np.ptp(points, axis=0), (width, 1.0, 1.0))
        material, _ = UsdShade.MaterialBindingAPI(box_prim).ComputeBoundMaterial()
        surface, _, _ = material.ComputeSurfaceSource()
        sampler, _, _ = surface.GetInput("diffuseColor").GetConnectedSource()
        with Image.open(sampler.GetInput("file").Get().resolvedPath) as texture:
            assert texture.convert("RGB").getpixel((0, 0)) == rgb

    stage = Usd.Stage.Open(str(original))
    stage.Reload()
    (mesh_prim,) = (p for p in Usd.PrimRange.Stage(stage, Usd.TraverseInstanceProxies()) if p.IsA(UsdGeom.Mesh))
    mesh = UsdGeom.Mesh(mesh_prim)
    # The second box's placement is baked into the merged points.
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


def _author_frame(stage, path, translation=(0.0, 0.0, 0.0), rotation=None, rigid=False):
    """Define an xform at a local pose, ``rotation`` being an (axis, degrees) pair."""
    xform = UsdGeom.Xform.Define(stage, path)
    xform.AddTranslateOp().Set(Gf.Vec3d(*translation))
    if rotation is not None:
        xform.AddOrientOp().Set(Gf.Quatf(Gf.Rotation(Gf.Vec3d(*rotation[0]), rotation[1]).GetQuat()))
    if rigid:
        UsdPhysics.RigidBodyAPI.Apply(xform.GetPrim())
    return xform.GetPrim()


def _save_asset(path, root_path, author, articulated):
    """Save an asset whose default prim is ``root_path``, its frames authored by ``author``."""
    stage = Usd.Stage.CreateNew(str(path))
    root = _author_frame(stage, root_path, rigid=not articulated)
    if articulated:
        UsdPhysics.ArticulationRootAPI.Apply(root)
    stage.SetDefaultPrim(root)
    author(stage)
    stage.Save()
    return str(path)


def _author_arm(stage):
    """Two links and a flange offset and turned on the second link; a marker frame outside the links."""
    _author_frame(stage, "/Arm/base", rigid=True)
    _author_frame(stage, "/Arm/link1", (0.0, 0.0, 0.5), ((1.0, 0.0, 0.0), 90.0), rigid=True)
    _author_frame(stage, "/Arm/link1/flange", (0.1, 0.0, 0.2), ((0.0, 0.0, 1.0), 90.0))
    _author_frame(stage, "/Arm/marker", (0.0, 0.0, 1.0))
    joint = UsdPhysics.RevoluteJoint.Define(stage, "/Arm/joint1")
    joint.CreateBody0Rel().SetTargets(["/Arm/base"])
    joint.CreateBody1Rel().SetTargets(["/Arm/link1"])


def _author_adapter(stage):
    """A single rigid body with a mount frame and a turned tool flange."""
    _author_frame(stage, "/Adapter/frames/mount")
    _author_frame(stage, "/Adapter/frames/flange")
    _author_frame(stage, "/Adapter/tool_flange", (0.0, 0.0, 0.05), ((0.0, 1.0, 0.0), 30.0))


def _author_hand(stage):
    """An articulated hand saved fixed to the world, its base link away from the hand's origin."""
    _author_frame(stage, "/Hand/base_link", (0.3, 0.0, 0.0), ((0.0, 0.0, 1.0), 45.0), rigid=True)
    _author_frame(stage, "/Hand/finger", (0.3, 0.0, 0.1), rigid=True)
    finger_joint = UsdPhysics.RevoluteJoint.Define(stage, "/Hand/finger_joint")
    finger_joint.CreateBody0Rel().SetTargets(["/Hand/base_link"])
    finger_joint.CreateBody1Rel().SetTargets(["/Hand/finger"])
    UsdPhysics.FixedJoint.Define(stage, "/Hand/root_joint").CreateBody1Rel().SetTargets(["/Hand/base_link"])


def _author_hand_rooted_at_joint(stage):
    """The hand with its articulation root on its world root joint, as some makers save it."""
    _author_hand(stage)
    stage.GetPrimAtPath("/Hand").RemoveAPI(UsdPhysics.ArticulationRootAPI)
    UsdPhysics.ArticulationRootAPI.Apply(stage.GetPrimAtPath("/Hand/root_joint"))


def test_spawn_assembly_welds_at_mount_frames(sim, tmp_path):
    """Attachments land on their mount frames and are welded there, leaving one articulation.

    The adapter is a single rigid body on the arm's flange; the hand, an articulation saved fixed to the world,
    mounts on the adapter, so it is placed only after the adapter has moved.
    """
    hand_usd = _save_asset(tmp_path / "hand.usda", "/Hand", _author_hand, articulated=True)
    cfg = sim_utils.AssemblyCfg(
        base=sim_utils.UsdFileCfg(usd_path=_save_asset(tmp_path / "arm.usda", "/Arm", _author_arm, articulated=True)),
        parts={
            "adapter": sim_utils.PartCfg(
                asset=sim_utils.UsdFileCfg(
                    usd_path=_save_asset(tmp_path / "adapter.usda", "/Adapter", _author_adapter, articulated=False)
                ),
                parent_mount="/.*/flange",
                rot=(1.0, 0.0, 0.0, 0.0),
            ),
            "hand": sim_utils.PartCfg(
                asset=sim_utils.UsdFileCfg(usd_path=hand_usd),
                parent="adapter",
                parent_mount="/tool_flange",
                mount="/base_link",
            ),
        },
    )
    cfg.func("/World/Robot", cfg, translation=(1.0, 2.0, 0.0))

    cache = UsdGeom.XformCache()

    def world(path):
        return np.array(cache.GetLocalToWorldTransform(sim.stage.GetPrimAtPath(path)))

    # the adapter is turned half a turn about x at its mount; the hand sits flush on the adapter
    half_turn_x = np.array(Gf.Matrix4d().SetTransform(Gf.Rotation(Gf.Vec3d(1.0, 0.0, 0.0), 180.0), Gf.Vec3d(0.0)))
    for base_mount, attachment_mount, offset in (
        (
            "/World/Robot/link1/flange",
            "/World/Robot/adapter/frames/mount",
            half_turn_x,
        ),
        (
            "/World/Robot/adapter/tool_flange",
            "/World/Robot/hand/base_link",
            np.eye(4),
        ),
    ):
        np.testing.assert_allclose(world(attachment_mount), offset @ world(base_mount), atol=1e-5)
        joint = UsdPhysics.FixedJoint(sim.stage.GetPrimAtPath(f"{attachment_mount}/AssemblerFixedJoint"))
        assert joint.GetBody0Rel().GetTargets() == [Sdf.Path(base_mount)]
        assert joint.GetBody1Rel().GetTargets() == [Sdf.Path(attachment_mount)]
        # both joint frames sit at the same world pose
        frames = [
            np.array(Gf.Matrix4d().SetTransform(Gf.Rotation(Gf.Quatd(rot.Get())), Gf.Vec3d(pos.Get()))) @ world(mount)
            for mount, pos, rot in (
                (base_mount, joint.GetLocalPos0Attr(), joint.GetLocalRot0Attr()),
                (attachment_mount, joint.GetLocalPos1Attr(), joint.GetLocalRot1Attr()),
            )
        ]
        np.testing.assert_allclose(frames[0], frames[1], atol=1e-5)
    roots = [
        prim.GetPath().pathString
        for prim in Usd.PrimRange(sim.stage.GetPrimAtPath("/World/Robot"))
        if prim.HasAPI(UsdPhysics.ArticulationRootAPI)
    ]
    assert roots == ["/World/Robot"]
    assert not sim.stage.GetPrimAtPath("/World/Robot/hand/root_joint").IsActive()
    for invalid, message in (
        (cfg.replace(parts=dict(reversed(cfg.parts.items()))), "part 'hand' must be a part listed before"),
        (cfg.replace(scale=(2.0, 2.0, 2.0)), r"AssemblyCfg\.scale"),
    ):
        with pytest.raises(ValueError, match=message):
            invalid.func("/World/Invalid", invalid)
        assert not sim.stage.GetPrimAtPath("/World/Invalid")


def test_spawn_assembly_preserves_small_weld_rotation(sim, tmp_path):
    """The weld holds a small rotation offset on a mount with its own local rotation."""
    offset = Gf.Rotation(Gf.Vec3d(0.0, 0.0, 1.0), 0.012).GetQuat()
    cfg = sim_utils.AssemblyCfg(
        base=sim_utils.UsdFileCfg(usd_path=_save_asset(tmp_path / "arm.usda", "/Arm", _author_arm, articulated=True)),
        parts={
            "hand": sim_utils.PartCfg(
                asset=sim_utils.UsdFileCfg(
                    usd_path=_save_asset(tmp_path / "hand.usda", "/Hand", _author_hand, articulated=True)
                ),
                parent_mount="/link1/flange",
                mount="/base_link",
                rot=(*offset.GetImaginary(), offset.GetReal()),
            ),
        },
    )
    robot = cfg.func("/World/Robot", cfg)
    flange = robot.GetChild("link1").GetChild("flange")
    palm = robot.GetChild("hand").GetChild("base_link")
    weld = UsdPhysics.FixedJoint(palm.GetChild("AssemblerFixedJoint"))
    assert weld.GetBody0Rel().GetTargets() == [flange.GetPath()]
    assert weld.GetBody1Rel().GetTargets() == [palm.GetPath()]
    cache = UsdGeom.XformCache()
    expected_palm = Gf.Matrix4d().SetRotate(offset) * cache.GetLocalToWorldTransform(flange)
    np.testing.assert_allclose(cache.GetLocalToWorldTransform(palm), expected_palm, atol=1e-6, rtol=0)

    parent_frame = (
        Gf.Matrix4d()
        .SetRotate(Gf.Quatd(weld.GetLocalRot0Attr().Get()).GetNormalized())
        .SetTranslateOnly(Gf.Vec3d(weld.GetLocalPos0Attr().Get()))
    )
    child_frame = (
        Gf.Matrix4d()
        .SetRotate(Gf.Quatd(weld.GetLocalRot1Attr().Get()).GetNormalized())
        .SetTranslateOnly(Gf.Vec3d(weld.GetLocalPos1Attr().Get()))
    )
    np.testing.assert_allclose(
        child_frame.GetInverse() * parent_frame, Gf.Matrix4d().SetRotate(offset), atol=1e-6, rtol=0
    )


def test_spawn_usd_binds_physics_material_under_selected_prims(sim, tmp_path):
    """A mapping binds under every match and rejects an expression with no matches."""
    path = tmp_path / "asset.usda"
    asset = Usd.Stage.CreateNew(str(path))
    asset.SetDefaultPrim(UsdGeom.Xform.Define(asset, "/Asset").GetPrim())
    for name in ("left_finger", "right_finger", "base"):
        UsdGeom.Xform.Define(asset, f"/Asset/{name}")
        collider = UsdGeom.Cube.Define(asset, f"/Asset/{name}/collision")
        UsdPhysics.CollisionAPI.Apply(collider.GetPrim())
    asset.Save()

    material = UsdPhysicsRigidBodyMaterialCfg(static_friction=2.0, dynamic_friction=2.0)
    cfg = sim_utils.UsdFileCfg(usd_path=str(path), physics_material={"/(left|right)_finger": material})
    cfg.func("/World/Gripper", cfg)

    for name in ("left_finger", "right_finger"):
        target = f"/World/Gripper/{name}"
        finger = sim.stage.GetPrimAtPath(f"{target}/collision")
        bound, _ = UsdShade.MaterialBindingAPI(finger).ComputeBoundMaterial("physics")
        assert bound.GetPath() == Sdf.Path(f"{target}/material")
        assert UsdPhysics.MaterialAPI(bound.GetPrim()).GetStaticFrictionAttr().Get() == 2.0
        assert UsdPhysics.MaterialAPI(bound.GetPrim()).GetDynamicFrictionAttr().Get() == 2.0
    base = sim.stage.GetPrimAtPath("/World/Gripper/base/collision")
    assert not UsdShade.MaterialBindingAPI(base).ComputeBoundMaterial("physics")[0]

    invalid = cfg.replace(physics_material={"/missing": material})
    with pytest.raises(ValueError, match="Physics material expression.*?/World/Invalid/missing.*?matched no prims"):
        invalid.func("/World/Invalid", invalid)


def test_spawn_assembly_unroots_joint_rooted_attachment(sim, tmp_path):
    """An attachment rooted at its world joint keeps no articulation root, even on the deactivated joint.

    The property writers match inactive prims too, so a root left there would be fixed or tuned as a second one.
    """
    cfg = sim_utils.AssemblyCfg(
        base=sim_utils.UsdFileCfg(usd_path=_save_asset(tmp_path / "arm.usda", "/Arm", _author_arm, articulated=True)),
        parts={
            "hand": sim_utils.PartCfg(
                asset=sim_utils.UsdFileCfg(
                    usd_path=_save_asset(tmp_path / "hand.usda", "/Hand", _author_hand_rooted_at_joint, True)
                ),
                parent_mount="/link1/flange",
                mount="/base_link",
            ),
        },
    )
    cfg.func("/World/Robot", cfg)

    roots = [
        prim.GetPath().pathString
        for prim in sim_utils.find_matching_prims("/World/Robot(/.*)?", sim.stage)
        if prim.HasAPI(UsdPhysics.ArticulationRootAPI)
    ]
    assert roots == ["/World/Robot"]
    assert not sim.stage.GetPrimAtPath("/World/Robot/hand/root_joint").IsActive()


def test_spawn_assembly_selects_asset_variants(sim, tmp_path):
    """Each unit selects variants independently before applying its overrides."""

    def with_variants(author, root_path, sets):
        def author_with_variants(stage):
            author(stage)
            variant_sets = stage.GetPrimAtPath(root_path).GetVariantSets()
            for name, options in sets.items():
                variant_set = variant_sets.AddVariantSet(name)
                for option in options:
                    variant_set.AddVariant(option)
                variant_set.SetVariantSelection(options[0])

        return author_with_variants

    arm_usd = _save_asset(
        tmp_path / "arm.usda",
        "/Arm",
        with_variants(_author_arm, "/Arm", {"Physics": ["physx", "mujoco"], "Color": ["red", "blue"]}),
        articulated=True,
    )

    def author_hand_with_instanced_collider(stage):
        with_variants(_author_hand, "/Hand", {"Physics": ["physx", "mujoco"], "Color": ["red", "green"]})(stage)
        prototype = UsdGeom.Xform.Define(stage, "/Collider").GetPrim()
        geom = UsdGeom.Cube.Define(stage, "/Collider/geometry")
        UsdPhysics.CollisionAPI.Apply(geom.GetPrim())
        physics = stage.GetPrimAtPath("/Hand").GetVariantSets().GetVariantSet("Physics")
        physics.SetVariantSelection("mujoco")
        with physics.GetVariantEditContext():
            collider = UsdGeom.Xform.Define(stage, "/Hand/base_link/collider").GetPrim()
            collider.GetReferences().AddInternalReference(prototype.GetPath())
            collider.SetInstanceable(True)
        physics.SetVariantSelection("physx")

    hand_usd = _save_asset(tmp_path / "hand.usda", "/Hand", author_hand_with_instanced_collider, articulated=True)
    for robot, hand_variants in (("RobotA", None), ("RobotB", {"Physics": "mujoco"})):
        cfg = sim_utils.AssemblyCfg(
            base=sim_utils.UsdFileCfg(usd_path=arm_usd, variants={"Physics": "mujoco", "Color": "blue"}),
            parts={
                "hand": sim_utils.PartCfg(
                    asset=sim_utils.UsdFileCfg(
                        usd_path=hand_usd,
                        variants=hand_variants,
                        make_uninstanceable=True,
                        collision_props=PhysxCollisionCfg(contact_offset=0.005),
                    ),
                    parent_mount="/link1/flange",
                    mount="/base_link",
                ),
            },
        )
        cfg.func(f"/World/{robot}", cfg)

    def selection(path, name):
        return sim.stage.GetPrimAtPath(path).GetVariantSets().GetVariantSet(name).GetVariantSelection()

    assert selection("/World/RobotA", "Physics") == "mujoco"
    assert selection("/World/RobotA/hand", "Physics") == "physx"
    assert selection("/World/RobotA/hand", "Color") == "red"
    assert selection("/World/RobotB/hand", "Physics") == "mujoco"

    collider = sim.stage.GetPrimAtPath("/World/RobotB/hand/base_link/collider/geometry")
    assert collider.HasAPI(UsdPhysics.CollisionAPI)
    assert not collider.IsInstanceProxy()
    assert collider.GetAttribute("physxCollision:contactOffset").Get() == pytest.approx(0.005)


def test_spawn_assembly_applies_asset_properties(sim, tmp_path):
    """Assembly body properties override a part's own settings after welding."""
    hand_usd = _save_asset(tmp_path / "hand.usda", "/Hand", _author_hand, articulated=True)
    adapter_usd = _save_asset(tmp_path / "adapter.usda", "/Adapter", _author_adapter, articulated=False)
    cfg = sim_utils.AssemblyCfg(
        base=sim_utils.UsdFileCfg(usd_path=_save_asset(tmp_path / "arm.usda", "/Arm", _author_arm, articulated=True)),
        rigid_props=PhysxRigidBodyCfg(disable_gravity=True),
        parts={
            "adapter": sim_utils.PartCfg(
                asset=sim_utils.UsdFileCfg(usd_path=adapter_usd, rigid_props=PhysxRigidBodyCfg(disable_gravity=False)),
                parent_mount="/link1/flange",
                mount="/frames/mount",
            ),
            "hand": sim_utils.PartCfg(
                asset=sim_utils.UsdFileCfg(usd_path=hand_usd),
                # The attached adapter also has a flange, outside the base's mount search.
                parent_mount="/.*/flange",
                mount="/base_link",
            ),
        },
    )
    cfg.func("/World/Robot", cfg)

    def gravity_disabled(body):
        return sim.stage.GetPrimAtPath(f"/World/Robot/{body}").GetAttribute("physxRigidBody:disableGravity").Get()

    assert gravity_disabled("link1") and gravity_disabled("hand/base_link") and gravity_disabled("hand/finger")
    assert gravity_disabled("adapter")
    invalid = cfg.replace(base=cfg.base.replace(physics_material=UsdPhysicsRigidBodyMaterialCfg(static_friction=0.5)))
    with pytest.raises(ValueError, match=r"AssemblyCfg\.physics_material"):
        invalid.func("/World/Invalid", invalid)
    assert not sim.stage.GetPrimAtPath("/World/Invalid")


def test_spawn_assembly_masks_part_collisions(sim, tmp_path):
    """A masked part filters collisions between each of its bodies and its parent's bodies, never other parts."""
    adapter_usd = _save_asset(tmp_path / "adapter.usda", "/Adapter", _author_adapter, articulated=False)
    cfg = sim_utils.AssemblyCfg(
        base=sim_utils.UsdFileCfg(usd_path=_save_asset(tmp_path / "arm.usda", "/Arm", _author_arm, articulated=True)),
        parts={
            "sibling": sim_utils.PartCfg(
                asset=sim_utils.UsdFileCfg(usd_path=adapter_usd), parent_mount="/link1/flange", mount="/frames/mount"
            ),
            "adapter": sim_utils.PartCfg(
                asset=sim_utils.UsdFileCfg(usd_path=adapter_usd),
                parent_mount="/link1/flange",
                mount="/frames/mount",
                mask_collisions=True,
            ),
            "hand": sim_utils.PartCfg(
                asset=sim_utils.UsdFileCfg(
                    usd_path=_save_asset(tmp_path / "hand.usda", "/Hand", _author_hand, articulated=True)
                ),
                parent="adapter",
                parent_mount="/tool_flange",
                mount="/base_link",
                mask_collisions=True,
            ),
        },
    )
    cfg.func("/World/Robot", cfg)

    filtered = {
        prim.GetPath().pathString: UsdPhysics.FilteredPairsAPI(prim).GetFilteredPairsRel().GetTargets()
        for prim in Usd.PrimRange(sim.stage.GetPrimAtPath("/World/Robot"))
        if prim.HasAPI(UsdPhysics.FilteredPairsAPI)
    }
    assert filtered == {
        "/World/Robot/base": [Sdf.Path("/World/Robot/adapter")],
        "/World/Robot/link1": [Sdf.Path("/World/Robot/adapter")],
        "/World/Robot/adapter": [Sdf.Path("/World/Robot/hand/base_link"), Sdf.Path("/World/Robot/hand/finger")],
    }


@pytest.mark.parametrize(
    ("mount", "exception", "message"),
    [
        ("/marker", ValueError, "no rigid body at or above it"),
        ("/absent", RuntimeError, r"/World/Robot/absent.*found 0: none"),
        ("/.*/flange", RuntimeError, r"found 2: (?=.*/World/Robot/link1/flange)(?=.*/World/Robot/base/flange)"),
    ],
)
def test_spawn_assembly_rejects_unusable_mount(sim, tmp_path, mount, exception, message):
    """A mount must exist, match uniquely, and belong to a rigid body."""

    def author(stage):
        _author_arm(stage)
        _author_frame(stage, "/Arm/base/flange")

    cfg = sim_utils.AssemblyCfg(
        base=sim_utils.UsdFileCfg(usd_path=_save_asset(tmp_path / "arm.usda", "/Arm", author, articulated=True)),
        parts={
            "hand": sim_utils.PartCfg(
                asset=sim_utils.UsdFileCfg(
                    usd_path=_save_asset(tmp_path / "hand.usda", "/Hand", _author_hand, articulated=True)
                ),
                parent_mount=mount,
                mount="/base_link",
            ),
        },
    )
    with pytest.raises(exception, match=message):
        cfg.func("/World/Robot", cfg)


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
