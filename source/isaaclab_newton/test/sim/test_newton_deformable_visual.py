# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Test the Newton volume deformable render-mesh contract."""

from types import SimpleNamespace

import numpy as np
import pytest
import warp as wp
from isaaclab_newton.physics import NewtonManager
from isaaclab_newton.sim.schemas import NewtonDeformableBodyPropertiesCfg

from pxr import Sdf, Usd, UsdGeom

from isaaclab.scene_data.deformable_discovery import deformable_entry, deformable_geometry_batches
from isaaclab.scene_data.scene_data_provider import SceneDataProvider
from isaaclab.sim.schemas import define_deformable_body_properties

pytestmark = [pytest.mark.kitless, pytest.mark.unit]


@pytest.mark.parametrize("writer", ["backend", "legacy"])
@pytest.mark.filterwarnings(
    "ignore:(NewtonDeformableBodyPropertiesCfg|define_deformable_body_properties) is deprecated:DeprecationWarning"
)
def test_newton_volume_deformable_preserves_textured_visual_mesh(writer):
    """Keep the UV and normal domains attached to the render mesh as tetrahedral nodes move."""
    stage = Usd.Stage.CreateInMemory()
    body = UsdGeom.Xform.Define(stage, "/Body").GetPrim()
    mesh = UsdGeom.TetMesh.Define(stage, "/Body/sim")
    nodes = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)]
    mesh.CreatePointsAttr(nodes)
    mesh.CreateTetVertexIndicesAttr([(0, 1, 2, 3)])
    mesh.CreateSurfaceFaceVertexIndicesAttr(UsdGeom.TetMesh.ComputeSurfaceFaces(mesh, Usd.TimeCode.Default()))

    visual_path = "/Body/visual"
    visual = UsdGeom.Mesh.Define(stage, visual_path)
    visual_points = [(0.25, 0.25, 0.25), (0.5, 0.25, 0.125), (0.125, 0.5, 0.125)]
    visual.CreatePointsAttr(visual_points)
    visual.CreateFaceVertexCountsAttr([3])
    visual.CreateFaceVertexIndicesAttr([2, 0, 1])
    uv = UsdGeom.PrimvarsAPI(visual).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
    uv_values = [(0, 0), (1, 0), (0, 1)]
    uv.Set(uv_values)
    uv.SetIndices([2, 0, 1])
    normals = [(0, 0, 1)] * 3
    visual.CreateNormalsAttr(normals)
    visual.SetNormalsInterpolation(UsdGeom.Tokens.faceVarying)

    if writer == "backend":
        NewtonManager.setup_deformable_body(body, "volume", mesh.GetPrim(), visual.GetPrim())
    else:
        define_deformable_body_properties("/Body", NewtonDeformableBodyPropertiesCfg(), stage, deformable_type="volume")

    assert list(visual.GetFaceVertexCountsAttr().Get()) == [3]
    assert list(visual.GetFaceVertexIndicesAttr().Get()) == [2, 0, 1]
    np.testing.assert_array_equal(visual.GetPointsAttr().Get(), visual_points)
    assert uv.GetInterpolation() == UsdGeom.Tokens.vertex
    assert list(uv.GetIndices()) == [2, 0, 1]
    np.testing.assert_array_equal(uv.Get(), uv_values)
    assert visual.GetNormalsInterpolation() == UsdGeom.Tokens.faceVarying
    np.testing.assert_array_equal(visual.GetNormalsAttr().Get(), normals)

    entry = deformable_entry(body)
    assert entry is not None
    batches = deformable_geometry_batches([entry], [0], device="cpu")
    publication, _ = batches[0]
    publication.points = wp.array(nodes, dtype=wp.vec3f, device="cpu")
    backend = SimpleNamespace(geometry_timestamp=0, get_geometry_batches=lambda _: batches)
    provider = SceneDataProvider(backend)
    np.testing.assert_allclose(provider.get_geometry_points()[visual_path].numpy(), visual_points, atol=1e-6)

    # Moving the positive-x node stretches x and adds a z displacement proportional to x.
    publication.points.assign(np.array([(0, 0, 0), (2, 0, 0.5), (0, 1, 0), (0, 0, 1)], dtype=np.float32))
    backend.geometry_timestamp += 1
    expected_points = [(0.5, 0.25, 0.375), (1, 0.25, 0.375), (0.25, 0.5, 0.1875)]
    np.testing.assert_allclose(provider.get_geometry_points()[visual_path].numpy(), expected_points, atol=1e-6)
