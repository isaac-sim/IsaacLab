# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Unit tests: ``boundingCube`` collision boxes enclose the mesh without a tilted, oversized fit."""

import math

import newton
import numpy as np
import pytest
import trimesh
from isaaclab_newton.cloner.newton_clone_utils import build_source_builders
from isaaclab_newton.physics.newton_builder import usd_schema_resolvers
from newton import GeoType

from pxr import Usd, UsdGeom, UsdPhysics

# Vertices of the collision mesh of Isaac/Props/Blocks/*_block.usd, a rounded cube whose
# half-width is 0.9400884 mesh units. The stacking tasks spawn it with a scale of 0.025,
# so the block is 47 mm wide.
_ROUNDED_CUBE_POINTS = [
    (0.9318289, 0.9318289, 0.9118885), (0.9118885, 0.9400884, 0.9118885), (0.9118885, 0.9318289, 0.9318289),
    (0.9118885, 0.9118885, 0.9400884), (0.9318289, 0.9118885, 0.9318289), (0.9400884, 0.9118885, 0.9118885),
    (-0.9318289, 0.9318289, 0.9118885), (-0.9400884, 0.9118885, 0.9118885), (-0.9318289, 0.9118885, 0.9318289),
    (-0.9118885, 0.9118885, 0.9400884), (-0.9118885, 0.9318289, 0.9318289), (-0.9118885, 0.9400884, 0.9118885),
    (-0.9318289, -0.9318289, 0.9118885), (-0.9400884, -0.9118885, -0.9118885), (-0.9118885, -0.9318289, 0.9318289),
    (-0.9118885, -0.9118885, 0.9400884), (-0.9318289, -0.9118885, 0.9318289), (-0.9400884, -0.9118885, 0.9118885),
    (0.9318289, -0.9318289, 0.9118885), (0.9400884, -0.9118885, 0.9118885), (0.9318289, -0.9118885, 0.9318289),
    (0.9118885, -0.9118885, 0.9400884), (0.9118885, -0.9318289, 0.9318289), (0.9118885, -0.9400884, 0.9118885),
    (-0.9318289, -0.9318289, -0.9118885), (-0.9400884, -0.9118885, -0.9118885), (-0.9318289, -0.9118885, -0.9318289),
    (-0.9118885, -0.9118885, -0.9400884), (-0.9118885, -0.9318289, -0.9318289), (-0.9118885, -0.9400884, -0.9118885),
    (-0.9318289, 0.9318289, -0.9118885), (-0.9118885, 0.9400884, -0.9118885), (-0.9118885, 0.9318289, -0.9318289),
    (-0.9118885, 0.9118885, -0.9400884), (-0.9318289, 0.9118885, -0.9318289), (-0.9400884, 0.9118885, -0.9118885),
    (0.9318289, 0.9318289, -0.9118885), (0.9400884, 0.9118885, -0.9118885), (0.9318289, 0.9118885, -0.9318289),
    (0.9118885, 0.9118885, -0.9400884), (0.9118885, 0.9318289, -0.9318289), (0.9118885, 0.9400884, -0.9118885),
    (0.9318289, -0.9318289, -0.9118885), (0.9118885, -0.9400884, -0.9118885), (0.9118885, -0.9318289, -0.9318289),
    (0.9118885, -0.9118885, -0.9400884), (0.9318289, -0.9118885, -0.9318289), (0.9400884, -0.9118885, -0.9118885),
    (0.9281641, 0.9281641, 0.9281641), (-0.9281641, 0.9281641, 0.9281641), (-0.9281641, -0.9281641, 0.9281641),
    (0.9281641, -0.9281641, 0.9281641), (-0.9281641, -0.9281641, -0.9281641), (-0.9281641, 0.9281641, -0.9281641),
    (0.9281641, 0.9281641, -0.9281641), (0.9281641, -0.9281641, -0.9281641),
]  # fmt: skip


def _box_points(half_extents, yaw=0.0):
    """Corners of a box centered at the origin, optionally rotated about Z by ``yaw`` [rad]."""
    c, s = math.cos(yaw), math.sin(yaw)
    hx, hy, hz = half_extents
    return [
        (c * x - s * y, s * x + c * y, z) for z in (-hz, hz) for x, y in ((-hx, -hy), (hx, -hy), (hx, hy), (-hx, hy))
    ]


def _make_stage(points, scale=1.0) -> Usd.Stage:
    """A rigid body whose collision mesh is the convex hull of ``points`` and authors ``boundingCube``."""
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    body = UsdGeom.Xform.Define(stage, "/Body")
    UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
    mesh = UsdGeom.Mesh.Define(stage, "/Body/geom")
    hull = trimesh.convex.convex_hull(np.asarray(points, dtype=np.float64))
    mesh.CreatePointsAttr([tuple(map(float, p)) for p in hull.vertices])
    mesh.CreateFaceVertexCountsAttr([3] * len(hull.faces))
    mesh.CreateFaceVertexIndicesAttr([int(i) for i in hull.faces.reshape(-1)])
    UsdGeom.Xformable(mesh).AddScaleOp().Set((scale, scale, scale))
    UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
    UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr("boundingCube")
    return stage


def _collision_box(stage) -> tuple[np.ndarray, np.ndarray]:
    """Shape transform and half-extents of the body's ``boundingCube`` collision box."""
    builders = build_source_builders(
        stage,
        ["/Body"],
        create_builder=lambda: newton.ModelBuilder(up_axis=newton.Axis.Z),
        schema_resolvers=usd_schema_resolvers(None),
    )
    builder = builders["/Body"]
    index = builder.shape_label.index("/Body/geom")
    assert builder.shape_type[index] == GeoType.BOX
    return np.asarray(builder.shape_transform[index], dtype=np.float64), np.asarray(
        builder.shape_scale[index], dtype=np.float64
    )


def test_rounded_cube_block_collides_as_a_47_mm_box():
    """The stacking block mesh gets an axis-aligned 47 mm box instead of a tilted, larger one."""
    transform, half_extents = _collision_box(_make_stage(_ROUNDED_CUBE_POINTS, scale=0.025))

    np.testing.assert_allclose(2.0e3 * half_extents, [47.00442] * 3, rtol=1.0e-5)
    np.testing.assert_allclose(transform[:3], 0.0, atol=1.0e-7)
    # The box axes coincide with the mesh axes, up to sign.
    rotation = np.abs(transform[3:])
    assert rotation[3] == pytest.approx(1.0, abs=1.0e-6) or np.count_nonzero(rotation[:3] > 1.0e-6) == 1


def test_tight_oriented_box_is_kept():
    """A box mesh rotated in its own coordinates keeps its tight oriented fit."""
    _, half_extents = _collision_box(_make_stage(_box_points((1.0, 0.2, 0.1), yaw=0.5)))

    np.testing.assert_allclose(sorted(half_extents), [0.1, 0.2, 1.0], rtol=1.0e-5)
