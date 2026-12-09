# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

# note: need to enable cameras to be able to make replicator core available
from isaaclab.test.utils import launch_test_simulation

launch_test_simulation(enable_cameras=True)

import math

import numpy as np
import pytest
import torch

from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics

import isaaclab.sim as sim_utils
from isaaclab.sim.utils.prims import _to_tuple  # type: ignore[reportPrivateUsage]
from isaaclab.utils.assets import ISAACLAB_NUCLEUS_DIR, unmirror_file_path

pytestmark = [pytest.mark.integration, pytest.mark.isaacsim_ci]


@pytest.fixture(autouse=True)
def test_setup_teardown():
    """Create a blank new stage for each test."""
    # Setup: Create a new stage
    sim_utils.create_new_stage()

    # Yield for the test
    yield

    # Teardown: Clear stage after each test
    sim_utils.clear_stage()


def assert_quat_close(
    q1: Gf.Quatf | Gf.Quatd | tuple | list, q2: Gf.Quatf | Gf.Quatd | tuple | list, eps: float = 1e-6
):
    """Assert two quaternions are close."""
    if isinstance(q1, (tuple, list)):
        q1 = Gf.Quatd(q1[3], q1[0], q1[1], q1[2])
    if isinstance(q2, (tuple, list)):
        q2 = Gf.Quatd(q2[3], q2[0], q2[1], q2[2])
    assert math.isclose(q1.GetReal(), q2.GetReal(), abs_tol=eps)
    for i in range(3):
        assert math.isclose(q1.GetImaginary()[i], q2.GetImaginary()[i], abs_tol=eps)


"""
General Utils
"""


def test_create_prim():
    """Test create_prim() function."""
    # obtain stage handle
    stage = sim_utils.get_current_stage()
    # create scene
    prim = sim_utils.create_prim(prim_path="/World/Test", prim_type="Xform", stage=stage)
    # check prim created
    assert prim.IsValid()
    assert prim.GetPrimPath() == "/World/Test"
    assert prim.GetTypeName() == "Xform"

    # check recreation of prim
    with pytest.raises(ValueError, match="already exists"):
        sim_utils.create_prim(prim_path="/World/Test", prim_type="Xform", stage=stage)

    # check attribute setting
    prim = sim_utils.create_prim(prim_path="/World/Test/Cube", prim_type="Cube", stage=stage, attributes={"size": 100})
    # check attribute set
    assert prim.IsValid()
    assert prim.GetPrimPath() == "/World/Test/Cube"
    assert prim.GetTypeName() == "Cube"
    assert prim.GetAttribute("size").Get() == 100

    # check adding USD reference
    franka_usd = f"{ISAACLAB_NUCLEUS_DIR}/Robots/FrankaEmika/Legacy/panda_instanceable.usd"
    prim = sim_utils.create_prim("/World/Test/USDReference", usd_path=franka_usd, stage=stage)
    # check USD reference set
    assert prim.IsValid()
    assert prim.GetPrimPath() == "/World/Test/USDReference"
    assert prim.GetTypeName() == "Xform"
    # get the reference of the prim
    references = []
    for prim_spec in prim.GetPrimStack():
        references.extend(prim_spec.referenceList.prependedItems)
    assert len(references) == 1
    assert unmirror_file_path(str(references[0].assetPath)) == franka_usd

    # check adding semantic label
    prim = sim_utils.create_prim(
        "/World/Test/Sphere", "Sphere", stage=stage, semantic_label="sphere", attributes={"radius": 10.0}
    )
    # check semantic label set
    assert prim.IsValid()
    assert prim.GetPrimPath() == "/World/Test/Sphere"
    assert prim.GetTypeName() == "Sphere"
    assert prim.GetAttribute("radius").Get() == 10.0
    assert sim_utils.get_labels(prim)["class"] == ["sphere"]

    # check setting transform
    pos = (1.0, 2.0, 3.0)
    quat = (0.0, 0.0, 1.0, 0.0)
    scale = (1.0, 0.5, 0.5)
    prim = sim_utils.create_prim(
        "/World/Test/Xform", "Xform", stage=stage, translation=pos, orientation=quat, scale=scale
    )
    # check transform set
    assert prim.IsValid()
    assert prim.GetPrimPath() == "/World/Test/Xform"
    assert prim.GetTypeName() == "Xform"
    assert prim.GetAttribute("xformOp:translate").Get() == Gf.Vec3d(pos)
    assert_quat_close(prim.GetAttribute("xformOp:orient").Get(), quat)
    assert prim.GetAttribute("xformOp:scale").Get() == Gf.Vec3d(scale)
    # check xform operation order
    op_names = [op.GetOpName() for op in UsdGeom.Xformable(prim).GetOrderedXformOps()]
    assert op_names == ["xformOp:translate", "xformOp:orient", "xformOp:scale"]


def test_create_prim_retries_after_missing_usd(tmp_path):
    """Leave no prim when the requested file is missing, so creating the file permits retry."""
    stage = Usd.Stage.CreateInMemory()
    prim_path = "/World/RetryUSDReference"
    usd_path = tmp_path / "asset.usda"
    with pytest.raises(FileNotFoundError):
        sim_utils.create_prim(prim_path, usd_path=str(usd_path), stage=stage)
    assert not stage.GetPrimAtPath(prim_path).IsValid()

    usd_path.write_text('#usda 1.0\n(defaultPrim = "Asset")\ndef Xform "Asset" {}\n', encoding="utf-8")
    assert sim_utils.create_prim(prim_path, usd_path=str(usd_path), stage=stage).IsValid()


@pytest.mark.parametrize(
    "file_units, stage_units, scale, translation, expected_size, expected_x, expected_inertia, expected_limit",
    [
        (0.001, 1.0, None, None, 1.0, 1.0, 0.08, 0.1),
        (0.001, 0.01, (2.0, 2.0, 2.0), (5.0, 0.0, 0.0), 200.0, 5.0, 800.0, 10.0),
        (None, 1.0, None, None, 1000.0, 1000.0, 80000000.0, 100.0),
    ],
    ids=["millimeters", "scaled_with_explicit_placement", "unauthored"],
)
def test_usd_reference_units(
    tmp_path, file_units, stage_units, scale, translation, expected_size, expected_x, expected_inertia, expected_limit
):
    """Convert the selected variant's size, placement and physics to stage units, referencing the unchanged file."""
    usd_path = str(tmp_path / "cube.usda")
    file_stage = Usd.Stage.CreateNew(usd_path)
    if file_units is not None:
        UsdGeom.SetStageMetersPerUnit(file_stage, file_units)
        UsdPhysics.SetStageKilogramsPerUnit(file_stage, 0.001)
    root = UsdGeom.Xform.Define(file_stage, "/Asset")
    root.AddTranslateOp().Set(Gf.Vec3d(1000.0, 0.0, 0.0))
    file_stage.SetDefaultPrim(root.GetPrim())
    body = UsdGeom.Cube.Define(file_stage, "/Asset/Cube")
    UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
    properties = UsdPhysics.MassAPI.Apply(body.GetPrim())
    properties.CreateMassAttr(2000.0)
    properties.CreateDiagonalInertiaAttr((80000000.0,) * 3)
    # shipped assets carry backend schemas, which pass through unconverted
    body.GetPrim().AddAppliedSchema("PhysxRigidBodyAPI")
    body.GetPrim().CreateAttribute("physxRigidBody:maxDepenetrationVelocity", Sdf.ValueTypeNames.Float).Set(1000.0)
    variants = root.GetPrim().GetVariantSets().AddVariantSet("size")
    for name, size in (("small", 500.0), ("large", 1000.0)):
        variants.AddVariant(name)
        variants.SetVariantSelection(name)
        with variants.GetVariantEditContext():
            body.CreateSizeAttr(size)
    variants.SetVariantSelection("small")
    joint = UsdPhysics.PrismaticJoint.Define(file_stage, "/Asset/Slider")
    joint.CreateUpperLimitAttr(100.0)
    # without bodies, the joint is anchored in world space, outside the asset's transform
    joint.CreateLocalPos0Attr(Gf.Vec3f(0.0, 0.0, 100.0))
    drive = UsdPhysics.DriveAPI.Apply(joint.GetPrim(), "linear")
    drive.CreateStiffnessAttr(100000.0)
    file_stage.Save()
    stage = sim_utils.get_current_stage()
    UsdGeom.SetStageMetersPerUnit(stage, stage_units)
    cfg = sim_utils.UsdFileCfg(usd_path=usd_path, scale=scale, variants={"size": "large"})
    prim = cfg.func("/World/Asset", cfg, translation=translation)

    bound = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_]).ComputeWorldBound(prim)
    np.testing.assert_allclose(bound.ComputeAlignedRange().GetSize(), (expected_size,) * 3, rtol=1e-6)
    np.testing.assert_allclose(bound.ComputeAlignedRange().GetMidpoint(), (expected_x, 0, 0), atol=1e-9)
    imported = stage.GetPrimAtPath("/World/Asset/Cube")
    assert imported.GetAttribute("physics:mass").Get() == pytest.approx(2000.0 if file_units is None else 2.0)
    np.testing.assert_allclose(imported.GetAttribute("physics:diagonalInertia").Get(), (expected_inertia,) * 3)
    assert stage.GetAttributeAtPath("/World/Asset/Slider.physics:upperLimit").Get() == pytest.approx(expected_limit)
    anchor = stage.GetAttributeAtPath("/World/Asset/Slider.physics:localPos0").Get()
    np.testing.assert_allclose(anchor, (0.0, 0.0, expected_limit), rtol=1e-6)
    assert stage.GetAttributeAtPath("/World/Asset/Slider.drive:linear:physics:stiffness").Get() == pytest.approx(
        100000.0 if file_units is None else 100.0
    )
    assert imported.GetAttribute("physxRigidBody:maxDepenetrationVelocity").Get() == 1000.0
    # the scene references the file itself, so it can be exported and the file edited
    assert sim_utils.get_usd_references("/World/Asset") == [usd_path]
    assert body.GetSizeAttr().Get() == 500.0
    assert properties.GetMassAttr().Get() == 2000.0


def test_usd_reference_into_stage_without_units(tmp_path):
    """Refuse a metre file in a stage without authored units, which USD reads as centimeters; keep unitless files."""
    metre_path, unitless_path = str(tmp_path / "marker.usda"), str(tmp_path / "unitless.usda")
    for usd_path in (metre_path, unitless_path):
        file_stage = Usd.Stage.CreateNew(usd_path)
        if usd_path == metre_path:
            UsdGeom.SetStageMetersPerUnit(file_stage, 1.0)
        file_stage.SetDefaultPrim(UsdGeom.Xform.Define(file_stage, "/Marker").GetPrim())
        UsdGeom.Cube.Define(file_stage, "/Marker/Arrow")
        file_stage.Save()

    def size(prim):
        bound = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_]).ComputeWorldBound(prim)
        return bound.ComputeAlignedRange().GetSize()[0]

    bare_stage, private_stage = Usd.Stage.CreateInMemory(), sim_utils.create_new_stage(set_current=False)
    with pytest.raises(ValueError, match="centimeters"):
        sim_utils.add_usd_reference("/Marker", metre_path, stage=bare_stage)
    assert size(sim_utils.add_usd_reference("/Unitless", unitless_path, stage=bare_stage)) == pytest.approx(2.0)
    # the refusal leaves no prim behind, so the error's remedy works on the same stage
    UsdGeom.SetStageMetersPerUnit(bare_stage, 1.0)
    assert size(sim_utils.create_prim("/Marker", usd_path=metre_path, stage=bare_stage)) == pytest.approx(2.0)
    assert size(sim_utils.add_usd_reference("/Marker", metre_path, stage=private_stage)) == pytest.approx(2.0)


@pytest.mark.parametrize(
    "input_type",
    ["list", "tuple", "numpy", "torch_cpu", "torch_cuda"],
    ids=["list", "tuple", "numpy", "torch_cpu", "torch_cuda"],
)
def test_create_prim_with_different_input_types(input_type: str):
    """Test create_prim() with different input types (list, tuple, numpy array, torch tensor)."""
    # obtain stage handle
    stage = sim_utils.get_current_stage()

    # Define test values
    translation_vals = [1.0, 2.0, 3.0]
    orientation_vals = [0.0, 0.0, 0.0, 1.0]  # x, y, z, w
    scale_vals = [2.0, 3.0, 4.0]

    # Convert to the specified input type
    if input_type == "list":
        translation = translation_vals
        orientation = orientation_vals
        scale = scale_vals
    elif input_type == "tuple":
        translation = tuple(translation_vals)
        orientation = tuple(orientation_vals)
        scale = tuple(scale_vals)
    elif input_type == "numpy":
        translation = np.array(translation_vals)
        orientation = np.array(orientation_vals)
        scale = np.array(scale_vals)
    elif input_type == "torch_cpu":
        translation = torch.tensor(translation_vals)
        orientation = torch.tensor(orientation_vals)
        scale = torch.tensor(scale_vals)
    elif input_type == "torch_cuda":
        if not torch.cuda.is_available():
            pytest.skip("CUDA not available")
        translation = torch.tensor(translation_vals, device="cuda")
        orientation = torch.tensor(orientation_vals, device="cuda")
        scale = torch.tensor(scale_vals, device="cuda")

    # Create prim with translation (local space)
    prim = sim_utils.create_prim(
        f"/World/Test/Xform_{input_type}",
        "Xform",
        stage=stage,
        translation=translation,
        orientation=orientation,
        scale=scale,
    )

    # Verify prim was created correctly
    assert prim.IsValid()
    assert prim.GetPrimPath() == f"/World/Test/Xform_{input_type}"

    # Verify transform values
    assert prim.GetAttribute("xformOp:translate").Get() == Gf.Vec3d(*translation_vals)
    assert_quat_close(prim.GetAttribute("xformOp:orient").Get(), orientation_vals)
    assert prim.GetAttribute("xformOp:scale").Get() == Gf.Vec3d(*scale_vals)

    # Verify xform operation order
    op_names = [op.GetOpName() for op in UsdGeom.Xformable(prim).GetOrderedXformOps()]
    assert op_names == ["xformOp:translate", "xformOp:orient", "xformOp:scale"]


def test_create_prim_with_world_position():
    """Test create_prim() converts a world position under a non-origin parent to the local frame.

    The pose is passed as device tensors, so this also covers device-to-host conversion; the other
    input types share the conversion path covered by ``test_create_prim_with_different_input_types``.
    """
    # obtain stage handle
    stage = sim_utils.get_current_stage()

    # Create a parent prim
    _ = sim_utils.create_prim(
        "/World/Parent",
        "Xform",
        stage=stage,
        translation=(5.0, 10.0, 15.0),
        orientation=(0.0, 0.0, 0.0, 1.0),
    )

    # Define world position and orientation values
    world_pos_vals = [10.0, 20.0, 30.0]
    world_orient_vals = [0.0, 0.7071068, 0.0, 0.7071068]  # 90 deg around Y

    device = "cuda" if torch.cuda.is_available() else "cpu"
    world_pos = torch.tensor(world_pos_vals, device=device)
    world_orient = torch.tensor(world_orient_vals, device=device)

    # Create child prim with world position
    child = sim_utils.create_prim(
        "/World/Parent/Child",
        "Xform",
        stage=stage,
        position=world_pos,  # Using position (world space)
        orientation=world_orient,
    )

    # Verify prim was created
    assert child.IsValid()

    # Verify world pose matches what we specified
    world_pose = sim_utils.resolve_prim_pose(child)
    pos_result, quat_result = world_pose

    # Check position (should be close to world_pos_vals)
    for i in range(3):
        assert math.isclose(pos_result[i], world_pos_vals[i], abs_tol=1e-4)

    # Check orientation (quaternions may have sign flipped)
    quat_match = all(math.isclose(quat_result[i], world_orient_vals[i], abs_tol=1e-4) for i in range(4))
    quat_match_neg = all(math.isclose(quat_result[i], -world_orient_vals[i], abs_tol=1e-4) for i in range(4))
    assert quat_match or quat_match_neg


def test_create_prim_non_xformable():
    """Test create_prim() with non-Xformable prim types (Material, Shader, Scope).

    This test verifies that prims which are not Xformable (like Material, Shader, Scope)
    are created successfully but transform operations are not applied to them.
    This is expected behavior as documented in the create_prim function.
    """
    # obtain stage handle
    stage = sim_utils.get_current_stage()

    # Test with Material prim (not Xformable)
    material_prim = sim_utils.create_prim(
        "/World/TestMaterial",
        "Material",
        stage=stage,
        translation=(1.0, 2.0, 3.0),  # These should be ignored
        orientation=(0.0, 0.0, 0.0, 1.0),  # These should be ignored
        scale=(2.0, 2.0, 2.0),  # These should be ignored
    )

    # Verify prim was created
    assert material_prim.IsValid()
    assert material_prim.GetPrimPath() == "/World/TestMaterial"
    assert material_prim.GetTypeName() == "Material"

    # Verify that it's not Xformable
    assert not material_prim.IsA(UsdGeom.Xformable)

    # Verify that no xform operations were applied (Material prims don't support these)
    assert not material_prim.HasAttribute("xformOp:translate")
    assert not material_prim.HasAttribute("xformOp:orient")
    assert not material_prim.HasAttribute("xformOp:scale")

    # Test with Scope prim (not Xformable)
    scope_prim = sim_utils.create_prim(
        "/World/TestScope",
        "Scope",
        stage=stage,
        translation=(5.0, 6.0, 7.0),  # These should be ignored
    )

    # Verify prim was created
    assert scope_prim.IsValid()
    assert scope_prim.GetPrimPath() == "/World/TestScope"
    assert scope_prim.GetTypeName() == "Scope"

    # Verify that it's not Xformable
    assert not scope_prim.IsA(UsdGeom.Xformable)

    # Verify that no xform operations were applied (Scope prims don't support these)
    assert not scope_prim.HasAttribute("xformOp:translate")
    assert not scope_prim.HasAttribute("xformOp:orient")
    assert not scope_prim.HasAttribute("xformOp:scale")


def test_delete_prim():
    """Test delete_prim() function."""
    # obtain stage handle
    stage = sim_utils.get_current_stage()
    # create scene
    prim = sim_utils.create_prim("/World/Test/Xform", "Xform", stage=stage)
    # delete prim
    sim_utils.delete_prim("/World/Test/Xform")
    # check prim deleted
    assert not prim.IsValid()

    # check for usd reference
    prim = sim_utils.create_prim(
        "/World/Test/USDReference",
        usd_path=f"{ISAACLAB_NUCLEUS_DIR}/Robots/FrankaEmika/Legacy/panda_instanceable.usd",
        stage=stage,
    )
    # delete prim
    sim_utils.delete_prim("/World/Test/USDReference", stage=stage)
    # check prim deleted
    assert not prim.IsValid()

    # check deleting multiple prims
    prim1 = sim_utils.create_prim("/World/Test/Xform1", "Xform", stage=stage)
    prim2 = sim_utils.create_prim("/World/Test/Xform2", "Xform", stage=stage)
    sim_utils.delete_prim(("/World/Test/Xform1", "/World/Test/Xform2"), stage=stage)
    # check prims deleted
    assert not prim1.IsValid()
    assert not prim2.IsValid()


"""
USD references and variants.
"""


def test_get_usd_references():
    """Test get_usd_references() function."""
    # obtain stage handle
    stage = sim_utils.get_current_stage()

    # Create a prim without USD reference
    sim_utils.create_prim("/World/NoReference", "Xform", stage=stage)
    # Check that it has no references
    refs = sim_utils.get_usd_references("/World/NoReference", stage=stage)
    assert len(refs) == 0

    # Create a prim with a USD reference
    franka_usd = f"{ISAACLAB_NUCLEUS_DIR}/Robots/FrankaEmika/Legacy/panda_instanceable.usd"
    sim_utils.create_prim("/World/WithReference", usd_path=franka_usd, stage=stage)
    # Check that it has the expected reference (remote URLs are resolved to local paths)
    refs = sim_utils.get_usd_references("/World/WithReference", stage=stage)
    assert len(refs) == 1
    assert unmirror_file_path(refs[0]) == franka_usd

    # Test with invalid prim path
    with pytest.raises(ValueError, match="not valid"):
        sim_utils.get_usd_references("/World/NonExistent", stage=stage)


def test_select_usd_variants():
    """Test select_usd_variants() function."""
    stage = sim_utils.get_current_stage()

    # Create a dummy prim
    prim: Usd.Prim = UsdGeom.Xform.Define(stage, Sdf.Path("/World")).GetPrim()
    stage.SetDefaultPrim(prim)

    # Create the variant set and add your variants to it.
    variants = ["red", "blue", "green"]
    variant_set = prim.GetVariantSets().AddVariantSet("colors")
    for variant in variants:
        variant_set.AddVariant(variant)

    # Set the variant selection
    sim_utils.utils.select_usd_variants("/World", {"colors": "red"}, stage)

    # Check if the variant selection is correct
    assert variant_set.GetVariantSelection() == "red"

    # A variant the set does not offer must raise: USD would accept the selection and compose the
    # prim as if nothing were selected, spawning the asset without what the variant carries.
    with pytest.raises(ValueError, match="does not offer variant"):
        sim_utils.utils.select_usd_variants("/World", {"colors": "chartreuse"}, stage)
    assert variant_set.GetVariantSelection() == "red"

    # A variant set the prim does not have stays a warning, so one configuration can spawn assets
    # that expose different options.
    sim_utils.utils.select_usd_variants("/World", {"absent_set": "anything"}, stage)


"""
Property Management.
"""


def test_change_prim_property_create_new():
    """Test change_prim_property() creates new property when it doesn't exist."""
    # obtain stage handle
    stage = sim_utils.get_current_stage()
    # create a prim
    prim = sim_utils.create_prim("/World/Test", "Xform", stage=stage)

    # check that the property doesn't exist
    assert prim.GetAttribute("customValue").Get() is None

    # create a new property
    result = sim_utils.change_prim_property(
        prop_path="/World/Test.customValue",
        value=42,
        stage=stage,
        type_to_create_if_not_exist=Sdf.ValueTypeNames.Int,
        is_custom=True,
    )

    # check that the property was created successfully with the requested type
    assert result is True
    assert prim.GetAttribute("customValue").GetTypeName() == Sdf.ValueTypeNames.Int
    assert prim.GetAttribute("customValue").Get() == 42


def test_change_prim_property_clear_value():
    """Test change_prim_property() clears property value when value is None."""
    # obtain stage handle
    stage = sim_utils.get_current_stage()
    # create a cube with an attribute
    prim = sim_utils.create_prim("/World/Cube", "Cube", stage=stage, attributes={"size": 1.0})

    # check initial value
    assert prim.GetAttribute("size").Get() == 1.0

    # clear the property value
    result = sim_utils.change_prim_property(
        prop_path="/World/Cube.size",
        value=None,
        stage=stage,
    )

    # check that the value was cleared
    assert result is True
    # Note: After clearing, the attribute should go its default value
    assert prim.GetAttribute("size").Get() == 2.0


@pytest.mark.parametrize(
    "prop_path_input",
    ["/World/Cube.size", Sdf.Path("/World/Cube.size")],
    ids=["str_path", "sdf_path"],
)
def test_change_prim_property_path_types(prop_path_input):
    """Test change_prim_property() with different path input types."""
    # obtain stage handle
    stage = sim_utils.get_current_stage()
    # create a cube prim
    prim = sim_utils.create_prim("/World/Cube", "Cube", stage=stage, attributes={"size": 1.0})

    # change property using different path types
    result = sim_utils.change_prim_property(
        prop_path=prop_path_input,
        value=3.0,
        stage=stage,
    )

    # check that the change was successful
    assert result is True
    assert prim.GetAttribute("size").Get() == 3.0


def test_change_prim_property_error_invalid_prim():
    """Test change_prim_property() raises error for invalid prim path."""
    # obtain stage handle
    stage = sim_utils.get_current_stage()

    # try to change property on non-existent prim
    with pytest.raises(ValueError, match="Prim does not exist"):
        sim_utils.change_prim_property(
            prop_path="/World/NonExistent.property",
            value=1.0,
            stage=stage,
        )


def test_change_prim_property_error_missing_type():
    """Test change_prim_property() returns False when property doesn't exist and type not provided."""
    # obtain stage handle
    stage = sim_utils.get_current_stage()
    # create a prim
    prim = sim_utils.create_prim("/World/Test", "Xform", stage=stage)

    # try to create property without providing type
    result = sim_utils.change_prim_property(
        prop_path="/World/Test.nonExistentProperty",
        value=42,
        stage=stage,
    )

    # should return False since type was not provided
    assert result is False
    # property should not have been created
    assert prim.GetAttribute("nonExistentProperty").Get() is None


def test_make_ancestors_uninstanceable_expands_only_enclosing_instances():
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.Cube.Define(stage, "/Inner/shape")
    stage.DefinePrim("/Asset/Inner").GetReferences().AddInternalReference("/Inner")
    stage.GetPrimAtPath("/Asset/Inner").SetInstanceable(True)
    for name in ("A", "B"):
        stage.DefinePrim(f"/World/{name}").GetReferences().AddInternalReference("/Asset")
        stage.GetPrimAtPath(f"/World/{name}").SetInstanceable(True)

    sim_utils.make_ancestors_uninstanceable("/World/A/Inner/shape", stage)

    assert not stage.GetPrimAtPath("/World/A/Inner/shape").IsInstanceProxy()
    assert stage.GetPrimAtPath("/World/B").IsInstance()
    with Usd.EditContext(stage, stage.GetSessionLayer()):
        stage.GetPrimAtPath("/World/B").SetInstanceable(True)
    with pytest.raises(RuntimeError, match="Stronger source opinion"):
        sim_utils.make_ancestors_uninstanceable("/World/B/Inner", stage)


"""
Internal Helpers.
"""


def test_to_tuple_edge_cases():
    """Test _to_tuple() squeezes a batch of one, converts mixed scalar items, and rejects N-D input.

    Plain list/tuple/numpy/torch inputs are covered through ``create_prim`` in
    ``test_create_prim_with_different_input_types``.
    """
    # squeezing first dimension (batch size 1)
    assert _to_tuple(torch.tensor([[1.0, 2.0]])) == (1.0, 2.0)
    assert _to_tuple(np.array([[1.0, 2.0, 3.0]])) == (1.0, 2.0, 3.0)

    # mixed sequences of numpy/torch scalar items and floats
    result = _to_tuple([np.float32(1.0), 2.0, 3.0])
    assert len(result) == 3
    assert all(isinstance(x, float) for x in result)
    assert _to_tuple([torch.tensor(1.0), 2.0, 3.0]) == (1.0, 2.0, 3.0)
    assert _to_tuple((np.float32(1.0), 2.0, torch.tensor(3.0))) == (1.0, 2.0, 3.0)

    with pytest.raises(ValueError, match="not one dimensional"):
        _to_tuple(np.array([[1.0, 2.0], [3.0, 4.0]]))

    with pytest.raises(ValueError, match="not one dimensional"):
        _to_tuple(torch.tensor([[[1.0, 2.0]], [[3.0, 4.0]]]))

    with pytest.raises(ValueError, match="only one element tensors can be converted"):
        _to_tuple((torch.tensor([1.0, 2.0]), 3.0))
