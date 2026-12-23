# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from types import SimpleNamespace

import pytest
import torch

from pxr import Gf, UsdGeom

import isaaclab.sim as sim_utils
import isaaclab.utils.math as math_utils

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
    ("faces", "translation", "rotation", "scale"),
    [
        pytest.param(_QUADS, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), 1.0, id="quad-faces"),
        pytest.param(_TRIANGLES, (0.01, 0.0, 0.02), (20.0, 30.0, 40.0), 1.0, id="mesh-pose"),
        pytest.param(_TRIANGLES, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), 0.001, id="millimeter-mesh"),
    ],
)
def test_tactile_frames_follow_contact_face(
    monkeypatch: pytest.MonkeyPatch,
    faces: list[tuple[int, ...]],
    translation: tuple[float, float, float],
    rotation: tuple[float, float, float],
    scale: float,
) -> None:
    """Tactile points and frames follow the contact face in the elastomer body frame, however the mesh is authored."""
    stage = sim_utils.create_new_stage()
    body = UsdGeom.Xform.Define(stage, "/Body")
    body.AddTranslateOp().Set(Gf.Vec3d(1.0, 2.0, 3.0))
    visuals = UsdGeom.Xform.Define(stage, "/Body/visuals")
    visuals.AddTranslateOp().Set(Gf.Vec3d(*translation))
    visuals.AddRotateXYZOp().Set(Gf.Vec3f(*rotation))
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

    # The 3 mm margins leave 18 mm for the 21 gaps across the short side, which sets the spacing of the centered grid.
    spacing = 0.018 / 21
    grid = torch.cartesian_prod(
        spacing * (torch.arange(20) - 9.5), spacing * (torch.arange(25) - 12.0), torch.tensor([0.004])
    )
    pad_to_body = math_utils.matrix_from_quat(math_utils.quat_from_euler_xyz(*torch.deg2rad(torch.tensor(rotation))))
    expected_points = grid @ pad_to_body.T + torch.tensor(translation)
    torch.testing.assert_close(sensor._tactile_pos_local, expected_points, atol=1e-6, rtol=0.0)

    # The first frame axis runs against the first grid axis, and the last one points into the pad.
    expected_frames = (pad_to_body @ torch.diag(torch.tensor([-1.0, 1.0, -1.0]))).expand(500, 3, 3)
    frames = math_utils.matrix_from_quat(sensor._tactile_quat_local)
    torch.testing.assert_close(frames, expected_frames, atol=1e-5, rtol=0.0)
