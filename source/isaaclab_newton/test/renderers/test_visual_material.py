# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for Newton's compiled visual-material writers."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
import warp as wp
from isaaclab_newton.physics import NewtonBackendCfg, NewtonBuilderCfg
from isaaclab_newton.renderers.newton_warp_renderer import NewtonWarpRenderer
from isaaclab_newton.renderers.visual_material import (
    VisualShapeColorWriter,
    import_builder_visual_material_paths,
)
from newton import ModelBuilder
from newton.selection import ArticulationView

from pxr import Sdf, Usd, UsdGeom, UsdShade

from isaaclab.renderers.base_renderer import VisualMaterialBatch
from isaaclab.sim import SimulationContext


def _srgb(colors: torch.Tensor) -> torch.Tensor:
    return torch.where(colors <= 0.0031308, 12.92 * colors, 1.055 * colors.pow(1.0 / 2.4) - 0.055)


def _material_backend(material_paths: list[str], monkeypatch):
    stage = Usd.Stage.CreateInMemory()
    sim = object.__new__(SimulationContext)
    sim._backend_registry = []
    monkeypatch.setattr(SimulationContext, "instance", lambda: sim)
    cfg = NewtonBackendCfg(physics_cfg=object(), device="cpu")
    builder = sim.get_or_create_backend(NewtonBuilderCfg(physics_cfg=cfg.physics_cfg))
    for index, material_path in enumerate(material_paths):
        shape = UsdGeom.Cube.Define(stage, f"/World/shape_{index}")
        builder.add_shape_box(-1, label=str(shape.GetPath()))
        if material_path:
            material = UsdShade.Material.Define(stage, material_path)
            UsdShade.MaterialBindingAPI.Apply(shape.GetPrim()).Bind(material)
    import_builder_visual_material_paths(builder, stage)
    return sim.get_or_create_backend(cfg)


def test_import_captures_effective_material_binding() -> None:
    stage = Usd.Stage.CreateInMemory()
    root = UsdGeom.Xform.Define(stage, "/World/Robot")
    shape = UsdGeom.Cube.Define(stage, "/World/Robot/mesh")
    material = UsdShade.Material.Define(stage, "/World/Looks/robot")
    UsdShade.MaterialBindingAPI.Apply(root.GetPrim()).Bind(material)
    builder = ModelBuilder()
    builder.add_shape_box(-1, label=str(shape.GetPath()))

    colors = tuple(tuple(color) for color in builder.shape_color)
    import_builder_visual_material_paths(builder, stage)

    assert builder.finalize(device="cpu").isaaclab.visual_material_path == ["/World/Looks/robot"]
    assert tuple(tuple(color) for color in builder.shape_color) == colors


def test_import_preserves_binding_to_a_logical_clone_not_yet_on_stage() -> None:
    stage = Usd.Stage.CreateInMemory()
    root = UsdGeom.Xform.Define(stage, "/World/envs/env_1/Robot")
    shape = UsdGeom.Cube.Define(stage, "/World/envs/env_1/Robot/mesh")
    relationship = UsdShade.MaterialBindingAPI.Apply(root.GetPrim()).GetDirectBindingRel()
    relationship.SetTargets([Sdf.Path("/World/envs/env_1/Robot/material")])
    builder = ModelBuilder()
    builder.add_shape_box(-1, label=str(shape.GetPath()))

    import_builder_visual_material_paths(builder, stage)

    assert builder.finalize(device="cpu").isaaclab.visual_material_path == ["/World/envs/env_1/Robot/material"]


def test_material_writer_scatters_only_dirty_material_rows(monkeypatch) -> None:
    backend = _material_backend(["/Looks/a", "/Looks/b", "/Looks/a", ""], monkeypatch)
    model = backend.model
    values = torch.tensor([[0.1, 0.2, 0.3], [0.8, 0.6, 0.4]])
    batch = VisualMaterialBatch(
        "color", ("/Looks/a", "/Looks/b"), ("/Looks/a/Shader", "/Looks/b/Shader"), ("color", "color"), values
    )
    renderer = object.__new__(NewtonWarpRenderer)
    renderer.backend = backend
    writer = renderer.visual_material_writer((batch,))
    before = wp.to_torch(model.shape_color).clone()
    launch = wp.launch
    launches = 0

    def count_launch(*args, **kwargs):
        nonlocal launches
        launches += 1
        return launch(*args, **kwargs)

    monkeypatch.setattr(wp, "launch", count_launch)
    writer(
        {"color": wp.array([1], dtype=wp.int32, device="cpu")},
        wp.array([0], dtype=wp.int32, device="cpu"),
    )
    wp.synchronize()

    assert launches == 1
    expected = _srgb(values)
    actual = wp.to_torch(model.shape_color)
    torch.testing.assert_close(actual[[0, 2]], before[[0, 2]])
    torch.testing.assert_close(actual[1], expected[1])


def _articulation_model(num_envs: int = 3):
    scene = ModelBuilder()
    paths = []
    for env_id in range(num_envs):
        path = f"/World/envs/env_{env_id}/Robot"
        robot = ModelBuilder()
        base = robot.add_link(label=f"{path}/base")
        link = robot.add_link(label=f"{path}/link")
        root_joint = robot.add_joint_free(base, label=f"{path}/root_joint")
        child_joint = robot.add_joint_fixed(base, link, label=f"{path}/fixed_joint")
        robot.add_articulation([root_joint, child_joint], label=path)
        robot.add_shape_box(base, label=f"{path}/base/visual_a")
        robot.add_shape_box(base, label=f"{path}/base/visual_b")
        robot.add_shape_box(link, label=f"{path}/link/visual")
        scene.add_world(robot)
        paths.append(path)
    return scene.finalize(device="cpu"), tuple(paths)


def test_shape_writer_samples_each_body_and_selected_environment_independently() -> None:
    model, paths = _articulation_model()
    original = wp.to_torch(model.shape_color).clone()
    writer = VisualShapeColorWriter(model, ArticulationView(model, list(paths), verbose=False), ("base", "link"))
    colors = torch.tensor(
        [
            [[0.1, 0.2, 0.3], [0.3, 0.4, 0.5]],
            [[0.5, 0.6, 0.7], [0.7, 0.8, 0.9]],
        ]
    )

    writer(colors, torch.tensor([0, 2], dtype=torch.int32))
    wp.synchronize()

    actual = wp.to_torch(model.shape_color).reshape(3, 3, 3)
    expected = _srgb(colors)
    torch.testing.assert_close(actual[0, :2], expected[0, 0].expand(2, 3))
    torch.testing.assert_close(actual[0, 2], expected[0, 1])
    torch.testing.assert_close(actual[1], original.reshape(3, 3, 3)[1])
    torch.testing.assert_close(actual[2, :2], expected[1, 0].expand(2, 3))
    torch.testing.assert_close(actual[2, 2], expected[1, 1])


@pytest.mark.pr
def test_intrinsic_updates_preserve_shared_ray_storage():
    """Uniform updates reuse the ray field; nonuniform calibration fails without changing rays."""
    device = "cpu"  # the ray kernel is device-agnostic
    data = SimpleNamespace(
        _distortion=None,
        width=16,
        height=8,
        _intrinsic_status=wp.zeros(1, dtype=wp.int32, device=device),
        camera_rays=wp.empty((8, 16, 1, 2), dtype=wp.vec3f, device=device),
    )
    renderer = NewtonWarpRenderer.__new__(NewtonWarpRenderer)
    matrix = np.array([[20.0, 0, 8], [0, 20.0, 4], [0, 0, 1]], dtype=np.float32)
    matrices = wp.array([matrix, matrix], dtype=wp.mat33f, device=device)
    parameters = wp.empty((5, 2), dtype=wp.float32, device=device)
    pointer = data.camera_rays.ptr
    renderer.update_camera_intrinsics(data, matrices, parameters)
    before = data.camera_rays.numpy().copy()
    matrix[0, 0] *= 0.5
    matrices.assign(np.stack([matrix, matrix]))
    renderer.update_camera_intrinsics(data, matrices, parameters)
    after = data.camera_rays.numpy().copy()
    assert data.camera_rays.ptr == pointer
    assert not np.array_equal(before, after)
    different = np.stack([matrix, matrix])
    different[1, 0, 0] *= 0.5
    matrices.assign(different)
    with pytest.raises(ValueError, match="identical camera intrinsics"):
        renderer.update_camera_intrinsics(data, matrices, parameters)
    np.testing.assert_array_equal(data.camera_rays.numpy(), after)
