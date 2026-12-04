# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from isaaclab.test.utils import launch_test_simulation

launch_test_simulation()

import os

import pytest
from isaaclab_isaacsim.sim.schemas import PhysxCollisionCfg, PhysxRigidBodyCfg

from pxr import Usd, UsdGeom, UsdPhysics, UsdShade

import isaaclab
import isaaclab.sim as sim_utils
from isaaclab.sim import SimulationCfg, SimulationContext
from isaaclab.sim.spawners.materials.physics_materials_cfg import UsdPhysicsRigidBodyMaterialCfg
from isaaclab.utils.assets import ISAACLAB_NUCLEUS_DIR

pytestmark = pytest.mark.integration


@pytest.fixture
def sim():
    """Create a blank new stage for each test."""
    # Create a new stage
    sim_utils.create_new_stage()
    # Simulation time-step
    dt = 0.1
    # Load kit helper
    sim = SimulationContext(SimulationCfg(dt=dt))

    yield sim

    # cleanup after test
    sim.stop()
    sim.clear_instance()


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
def test_spawn_usd_make_uninstanceable_applies_material_to_instance_colliders(sim, tmp_path):
    """Test applying a physics material to colliders inside an instanceable USD asset."""
    geometry_path = tmp_path / "geometry.usda"
    geometry_stage = Usd.Stage.CreateNew(str(geometry_path))
    geometry_root = UsdGeom.Xform.Define(geometry_stage, "/Geometry").GetPrim()
    geometry_stage.SetDefaultPrim(geometry_root)
    collider = UsdGeom.Cube.Define(geometry_stage, "/Geometry/Collider").GetPrim()
    UsdPhysics.CollisionAPI.Apply(collider)
    geometry_stage.GetRootLayer().Save()

    asset_path = tmp_path / "asset.usda"
    asset_stage = Usd.Stage.CreateNew(str(asset_path))
    asset_root = UsdGeom.Xform.Define(asset_stage, "/Asset").GetPrim()
    asset_stage.SetDefaultPrim(asset_root)
    instance = UsdGeom.Xform.Define(asset_stage, "/Asset/collisions").GetPrim()
    instance.GetReferences().AddReference(str(geometry_path), "/Geometry")
    instance.SetInstanceable(True)
    asset_stage.GetRootLayer().Save()

    cfg = sim_utils.UsdFileCfg(
        usd_path=str(asset_path),
        make_uninstanceable=True,
        physics_material=UsdPhysicsRigidBodyMaterialCfg(static_friction=0.73),
    )
    prim = cfg.func("/World/Asset", cfg)

    assert prim.IsValid()
    instance = sim.stage.GetPrimAtPath("/World/Asset/collisions")
    collider = sim.stage.GetPrimAtPath("/World/Asset/collisions/Collider")
    assert not instance.IsInstance()
    assert not collider.IsInstanceProxy()
    material = sim.stage.GetPrimAtPath("/World/Asset/material")
    bound_material, _ = UsdShade.MaterialBindingAPI(collider).ComputeBoundMaterial(materialPurpose="physics")
    assert bound_material.GetPath() == material.GetPath()
    assert material.GetAttribute("physics:staticFriction").Get() == pytest.approx(0.73)


@pytest.mark.isaacsim_ci
def test_spawn_usd_fails(sim):
    """Test loading prim from Usd file fails when asset usd path is invalid."""
    # Spawn cone
    cfg = sim_utils.UsdFileCfg(usd_path=f"{ISAACLAB_NUCLEUS_DIR}/Robots/FrankaEmika/panda2_instanceable.usd")

    with pytest.raises(FileNotFoundError):
        cfg.func("/World/Franka", cfg)


@pytest.mark.isaacsim_ci
def test_spawn_urdf(sim):
    """Test loading prim from URDF file."""
    # Spawn franka from the repository's URDF; the converter loads the importer itself
    cfg = sim_utils.UrdfFileCfg(
        asset_path=os.path.join(
            os.path.dirname(isaaclab.__file__), "controllers", "config", "data", "lula_franka_gen.urdf"
        ),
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
def test_spawn_mjcf_make_uninstanceable_applies_collision_props_to_mesh_colliders(sim, tmp_path):
    """Test applying collision properties to the mesh colliders the MJCF importer authors inside instances."""
    (tmp_path / "tetra.obj").write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nv 0 0 1\nf 1 3 2\nf 1 2 4\nf 1 4 3\nf 2 3 4\n")
    mjcf_path = tmp_path / "asset.xml"
    mjcf_path.write_text(
        '<mujoco><asset><mesh file="tetra.obj"/></asset>'
        '<worldbody><body name="base"><freejoint/><geom type="mesh" mesh="tetra"/></body></worldbody></mujoco>'
    )
    cfg = sim_utils.MjcfFileCfg(
        asset_path=str(mjcf_path),
        usd_dir=str(tmp_path / "usd"),
        make_uninstanceable=True,
        collision_props=PhysxCollisionCfg(contact_offset=0.0123),
    )
    prim = cfg.func("/World/Robot", cfg)

    colliders = [p for p in Usd.PrimRange(prim, Usd.TraverseInstanceProxies()) if p.HasAPI(UsdPhysics.CollisionAPI)]
    assert colliders
    for collider in colliders:
        assert not collider.IsInstanceProxy()
        assert collider.GetAttribute("physxCollision:contactOffset").Get() == pytest.approx(0.0123)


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
def test_spawn_mesh_from_obj_file(sim, tmp_path):
    """Test spawning an OBJ mesh file with a convex-hull collider."""
    obj_path = tmp_path / "tetrahedron.obj"
    obj_path.write_text(
        "".join(f"v {x} {y} {z}\n" for x, y, z in _TET_VERTICES)
        + "".join(f"f {a + 1} {b + 1} {c + 1}\n" for a, b, c in _TET_FACES)
    )
    cfg = sim_utils.MeshFileCfg(mesh=str(obj_path), **_CONVEX_HULL_COLLIDER)
    prim = cfg.func("/World/FileMesh", cfg)

    # the converted geometry is instanceable, so its meshes are instance proxies
    meshes = [p for p in Usd.PrimRange(prim, Usd.TraverseInstanceProxies()) if p.IsA(UsdGeom.Mesh)]
    assert meshes
    assert all(p.HasAPI(UsdPhysics.CollisionAPI) for p in meshes)
    assert all(UsdPhysics.MeshCollisionAPI(p).GetApproximationAttr().Get() == "convexHull" for p in meshes)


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
