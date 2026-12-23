# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for the tactile point layout of the visuo-tactile sensor."""

from types import SimpleNamespace

import pytest
import torch

from pxr import Gf, UsdGeom

import isaaclab.sim as sim_utils

from isaaclab_contrib.sensors.tacsl_sensor.visuotactile_sensor import VisuoTactileSensor

pytestmark = pytest.mark.unit

# Closed pad of 24 x 30 x 4 mm. The wide contact face lies at z = 4 mm in the mesh frame.
_POINTS = [
    (sx * x, sy * y, z)
    for x, y, z in ((0.0096, 0.012, 0.0), (0.012, 0.015, 0.004))
    for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))
]
_QUADS = [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
_TRIANGLES = [triangle for a, b, c, d in _QUADS for triangle in ((a, b, c), (a, c, d))]


@pytest.mark.parametrize(
    ("faces", "translation", "rotation_x", "scale", "normal_axis", "face_center"),
    [
        pytest.param(_QUADS, (0.0, 0.0, 0.0), 0.0, 1.0, 2, (0.0, 0.0, 0.004), id="quad-faces"),
        pytest.param(_TRIANGLES, (0.01, 0.0, 0.02), 90.0, 1.0, 1, (0.01, -0.004, 0.02), id="mesh-pose"),
        pytest.param(_TRIANGLES, (0.0, 0.0, 0.0), 0.0, 0.001, 2, (0.0, 0.0, 0.004), id="millimeter-mesh"),
    ],
)
def test_tactile_points_lie_on_contact_face(
    monkeypatch, faces, translation, rotation_x, scale, normal_axis, face_center
):
    """Tactile points cover the contact face in the elastomer body frame, however the mesh is authored."""
    stage = sim_utils.create_new_stage()
    body = UsdGeom.Xform.Define(stage, "/Body")
    body.AddTranslateOp().Set(Gf.Vec3d(1.0, 2.0, 3.0))
    visuals = UsdGeom.Xform.Define(stage, "/Body/visuals")
    visuals.AddTranslateOp().Set(Gf.Vec3d(*translation))
    visuals.AddRotateXOp().Set(rotation_x)
    visuals.AddScaleOp().Set(Gf.Vec3f(scale))
    mesh = UsdGeom.Mesh.Define(stage, "/Body/visuals/pad")
    mesh.CreatePointsAttr([Gf.Vec3f(*(value / scale for value in point)) for point in _POINTS])
    mesh.CreateFaceVertexCountsAttr([len(face) for face in faces])
    mesh.CreateFaceVertexIndicesAttr([index for face in faces for index in face])

    # Resolving the sensor path needs a running simulation, which the mesh sampling does not.
    monkeypatch.setattr(
        sim_utils, "resolve_matching_prims_from_source", lambda *args, **kwargs: [(body.GetPrim(), "/Body")]
    )
    sensor = SimpleNamespace(cfg=SimpleNamespace(prim_path="/Body/sensor", tactile_array_size=(20, 25)), _device="cpu")
    VisuoTactileSensor._generate_tactile_points(sensor, num_divs=[20, 25], margin=0.003, visualize=False)

    points = sensor._tactile_pos_local
    expected = torch.tensor(face_center)
    assert points.shape == (500, 3)
    torch.testing.assert_close(points.mean(dim=0), expected, atol=1e-6, rtol=0.0)
    torch.testing.assert_close(points[:, normal_axis], expected[normal_axis].expand(len(points)), atol=1e-6, rtol=0.0)
