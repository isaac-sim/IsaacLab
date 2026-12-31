# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for stage utilities."""

import tempfile
from pathlib import Path

import pytest

from pxr import Usd, UsdGeom, UsdPhysics, UsdUtils

import isaaclab.sim as sim_utils

pytestmark = [pytest.mark.integration, pytest.mark.isaacsim_ci]


def test_create_new_stage():
    """Test creating a new stage attached to USD context."""
    stage = sim_utils.create_new_stage()

    # Should return a valid stage
    assert stage is not None
    assert isinstance(stage, Usd.Stage)
    assert UsdGeom.GetStageUpAxis(stage) == UsdGeom.Tokens.z
    assert UsdGeom.GetStageMetersPerUnit(stage) == 1.0
    assert UsdPhysics.GetStageKilogramsPerUnit(stage) == 1.0

    # Stage should be the current stage, in the stage cache
    current_stage = sim_utils.get_current_stage()
    assert stage == current_stage
    assert UsdUtils.StageCache.Get().GetId(stage).IsValid()

    # Stage should have a root prim
    root_prim = stage.GetPseudoRoot()
    assert root_prim.IsValid()


def test_create_new_stage_keeps_current_stage():
    """Test a stage created with set_current=False carries the Z-up, metre and kilogram conventions and leaves the
    current stage and the stage cache unchanged."""
    current_stage = sim_utils.create_new_stage()
    stage = sim_utils.create_new_stage(set_current=False)

    assert stage != current_stage
    assert UsdGeom.GetStageUpAxis(stage) == UsdGeom.Tokens.z
    assert UsdGeom.GetStageMetersPerUnit(stage) == 1.0
    assert UsdPhysics.GetStageKilogramsPerUnit(stage) == 1.0
    assert sim_utils.get_current_stage() == current_stage
    assert not UsdUtils.StageCache.Get().GetId(stage).IsValid()


def test_save_and_open_stage():
    """Test saving and opening a stage."""
    with tempfile.TemporaryDirectory() as temp_dir:
        # Create a stage with some content
        stage = sim_utils.create_new_stage()
        stage.DefinePrim("/World", "Xform")
        stage.DefinePrim("/World/TestCube", "Cube")

        # Save the stage
        save_path = Path(temp_dir) / "test_stage.usd"
        result = sim_utils.save_stage(str(save_path), save_and_reload_in_place=False)

        # Save should succeed
        assert result is True
        assert save_path.exists()

        # Switch to a different stage before opening
        sim_utils.create_new_stage()
        sim_utils.get_current_stage().DefinePrim("/DifferentPrim", "Xform")

        # Open the saved stage; it becomes the current stage
        opened_stage = sim_utils.open_stage(str(save_path))
        assert isinstance(opened_stage, Usd.Stage)
        assert sim_utils.get_current_stage() == opened_stage

        # Verify content was preserved
        test_cube = opened_stage.GetPrimAtPath("/World/TestCube")
        assert test_cube.IsValid()
        assert test_cube.GetTypeName() == "Cube"


def test_open_stage_invalid_path():
    """Test opening a stage with invalid path."""
    with pytest.raises(ValueError, match="not supported"):
        sim_utils.open_stage("/invalid/path/to/stage.invalid")


def test_use_stage_with_invalid_input():
    """Test use_stage with invalid input."""
    with pytest.raises((TypeError, AssertionError)):
        with sim_utils.use_stage("not a stage"):  # type: ignore
            pass


def test_save_stage_with_reload():
    """Test saving stage with reload in place."""
    with tempfile.TemporaryDirectory() as temp_dir:
        # Create a stage with content
        stage = sim_utils.create_new_stage()
        stage.DefinePrim("/World", "Xform")
        stage.DefinePrim("/World/TestSphere", "Sphere")

        # Save with reload
        save_path = Path(temp_dir) / "test_reload.usd"
        result = sim_utils.save_stage(str(save_path), save_and_reload_in_place=True)

        assert result is True
        assert save_path.exists()

        # Stage should be reloaded, content should be preserved
        current_stage = sim_utils.get_current_stage()
        test_sphere = current_stage.GetPrimAtPath("/World/TestSphere")
        assert test_sphere.IsValid()


def test_save_stage_invalid_path():
    """Test saving stage with invalid path."""
    _ = sim_utils.create_new_stage()

    with pytest.raises(ValueError, match="not supported"):
        sim_utils.save_stage("/tmp/test.invalid")


@pytest.mark.parametrize(
    "scheme, scheme_end",
    [
        ("http://", "example.com/file.usd"),
        ("https://", "example.com/assets/textures/sky.hdr"),
        ("omniverse://", "path/to/file.usd"),
        ("s3://", "bucket-name/path/to/asset.usd"),
    ],
)
def test_save_stage_preserves_uri_asset_paths(scheme, scheme_end):
    """Test saving stage preserves URI asset paths."""
    from pxr import UsdLux

    with tempfile.TemporaryDirectory() as temp_dir:
        stage = sim_utils.create_new_stage()
        dome_light = UsdLux.DomeLight.Define(stage, "/World/skyLight")
        ref = scheme + scheme_end
        dome_light.CreateTextureFileAttr().Set(ref)

        save_path = Path(temp_dir) / "test_stage.usda"
        result = sim_utils.save_stage(str(save_path), save_and_reload_in_place=False)

        assert result is True
        saved_stage = save_path.read_text(encoding="utf-8")
        assert f"@{ref}@" in saved_stage
        assert f"../{scheme}" not in saved_stage
        assert rf"..\{scheme}" not in saved_stage


def test_close_stage():
    """Test closing the current stage, which leaves other stages open."""
    from pxr import UsdUtils

    # Create a stage, and the one to close after it
    other = sim_utils.create_new_stage()
    stage = sim_utils.create_new_stage()
    assert stage is not None

    # Close it
    result = sim_utils.close_stage()

    assert result is True
    # the closed stage is no longer the current stage
    assert sim_utils.get_current_stage() != stage
    # only the closed stage left the stage cache
    cache = UsdUtils.StageCache.Get()
    assert cache.Contains(other) and not cache.Contains(stage)
    with sim_utils.use_stage(other):
        sim_utils.close_stage()


def test_clear_stage():
    """Test clearing the stage deletes local prims and keeps protected ones."""
    # Create a new stage
    stage = sim_utils.create_new_stage()

    # Add some prims
    stage.DefinePrim("/World", "Xform")
    stage.DefinePrim("/World/Cube", "Cube")
    stage.DefinePrim("/World/Sphere", "Sphere")
    # prims the default predicate must preserve
    stage.DefinePrim("/Render/Vars", "Scope")

    # Clear the stage
    sim_utils.clear_stage()

    # locally authored prims are removed; protected prims and the root survive
    for path in ("/World", "/World/Cube", "/World/Sphere"):
        assert not stage.GetPrimAtPath(path).IsValid(), path
    for path in ("/", "/Render", "/Render/Vars"):
        assert stage.GetPrimAtPath(path).IsValid(), path


def test_get_current_stage_id():
    """Test getting the current stage ID."""
    # Create a new stage
    sim_utils.create_new_stage()

    # Get stage ID
    stage_id = sim_utils.get_current_stage_id()

    # Should be a valid integer ID
    assert isinstance(stage_id, int)
    assert stage_id >= 0


def test_resolve_paths_keeps_search_path_assets():
    """Test resolve_paths leaves search-path asset identifiers untouched.

    Identifiers such as the MDL module ``OmniPBR.mdl`` are resolved against the renderer's module
    path rather than the layer's directory, so re-anchoring one to the destination layer yields a
    path relative to the process working directory that resolves to nothing.
    """
    from pxr import Sdf, UsdShade

    from isaaclab.sim.utils.stage import resolve_paths

    with tempfile.TemporaryDirectory() as temp_dir:
        # Create a mesh the source asset references through a directory-qualified relative path
        mesh_path = Path(temp_dir) / "meshes" / "mesh.usda"
        mesh_path.parent.mkdir(parents=True, exist_ok=True)
        mesh_stage = Usd.Stage.CreateNew(str(mesh_path))
        mesh_stage.GetRootLayer().Save()

        # Create the source asset with a mesh reference and an MDL shader
        source_path = Path(temp_dir) / "asset.usda"
        source_stage = Usd.Stage.CreateNew(str(source_path))
        world_prim = source_stage.DefinePrim("/World", "Xform")
        world_prim.GetReferences().AddReference("./meshes/mesh.usda")
        shader = UsdShade.Shader.Define(source_stage, "/World/Looks/red/red")
        shader.SetSourceAsset(Sdf.AssetPath("OmniPBR.mdl"), "mdl")
        source_stage.GetRootLayer().Save()

        # Copy the layer one directory deeper, as export_prim_to_file does for instanceable meshes
        dest_path = Path(temp_dir) / "Props" / "instanceable_meshes.usda"
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        dest_layer = Sdf.Layer.CreateNew(str(dest_path))
        dest_layer.TransferContent(source_stage.GetRootLayer())

        resolve_paths(str(source_path), str(dest_path))
        dest_layer.Save()

        contents = dest_layer.ExportToString()
        # the MDL module keeps its search-path identifier
        assert "@OmniPBR.mdl@" in contents
        # the mesh reference is re-anchored to the new location
        assert "@../meshes/mesh.usda@" in contents


def test_stage_context_tracking():
    """Test that stage context is properly tracked across operations."""
    # Create initial stage
    stage1 = sim_utils.create_new_stage()
    stage1.DefinePrim("/Stage1Marker", "Xform")

    # Verify it's the current stage
    current = sim_utils.get_current_stage()
    assert current.GetPrimAtPath("/Stage1Marker").IsValid()

    # Create another stage - should become current
    stage2 = sim_utils.create_new_stage()
    stage2.DefinePrim("/Stage2Marker", "Xform")

    current = sim_utils.get_current_stage()
    assert current.GetPrimAtPath("/Stage2Marker").IsValid()
    assert not current.GetPrimAtPath("/Stage1Marker").IsValid()

    # Use stage context manager to temporarily switch
    with sim_utils.use_stage(stage1):
        current = sim_utils.get_current_stage()
        assert current.GetPrimAtPath("/Stage1Marker").IsValid()

    # After context manager, should be back to stage2
    current = sim_utils.get_current_stage()
    assert current.GetPrimAtPath("/Stage2Marker").IsValid()
