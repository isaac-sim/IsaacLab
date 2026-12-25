# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Unit tests: ``boundingCube`` collision boxes enclose the mesh without a tilted, oversized fit."""

import math

import newton
import numpy as np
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


def _box_points(half_extents: tuple[float, float, float], yaw: float = 0.0) -> list[tuple[float, float, float]]:
    """Corners of a box centered at the origin, optionally rotated about Z by ``yaw`` [rad]."""
    c, s = math.cos(yaw), math.sin(yaw)
    hx, hy, hz = half_extents
    return [
        (c * x - s * y, s * x + c * y, z) for z in (-hz, hz) for x, y in ((-hx, -hy), (hx, -hy), (hx, hy), (-hx, hy))
    ]


def _make_stage(points: list[tuple[float, float, float]], scale: float = 1.0) -> Usd.Stage:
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


def _collision_box(stage: Usd.Stage) -> tuple[np.ndarray, np.ndarray]:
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


def _assert_axes_aligned(transform: np.ndarray) -> None:
    """Assert the box rotation maps each box axis onto a mesh axis, up to sign."""
    x, y, z, w = transform[3:]
    rotation = np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )
    # Each row of an axis-aligned rotation has one entry of magnitude 1.
    np.testing.assert_allclose(np.sort(np.abs(rotation), axis=1), [[0.0, 0.0, 1.0]] * 3, atol=1.0e-6)


def test_rounded_cube_block_collides_as_a_47_mm_box() -> None:
    """The stacking block mesh gets an axis-aligned 47 mm box instead of a tilted, larger one."""
    transform, half_extents = _collision_box(_make_stage(_ROUNDED_CUBE_POINTS, scale=0.025))

    np.testing.assert_allclose(2.0e3 * half_extents, [47.00442] * 3, rtol=1.0e-5)
    np.testing.assert_allclose(transform[:3], 0.0, atol=1.0e-7)
    _assert_axes_aligned(transform)


def test_tight_oriented_box_is_kept() -> None:
    """A box mesh rotated in its own coordinates keeps its tight oriented fit."""
    _, half_extents = _collision_box(_make_stage(_box_points((1.0, 0.2, 0.1), yaw=0.5)))

    np.testing.assert_allclose(sorted(half_extents), [0.1, 0.2, 1.0], rtol=1.0e-5)


def test_scaled_body_keeps_the_scaled_mesh_offset() -> None:
    """A mesh translated under a scaled body keeps its offset scaled by the body."""
    stage = _make_stage(_ROUNDED_CUBE_POINTS)
    UsdGeom.Xformable(stage.GetPrimAtPath("/Body")).AddScaleOp().Set((0.025, 0.025, 0.025))
    mesh = UsdGeom.Xformable(stage.GetPrimAtPath("/Body/geom"))
    mesh.ClearXformOpOrder()
    mesh.AddTranslateOp().Set((1.0, 0.0, 0.0))

    transform, half_extents = _collision_box(stage)

    np.testing.assert_allclose(transform[:3], [0.025, 0.0, 0.0], atol=1.0e-7)
    np.testing.assert_allclose(2.0e3 * half_extents, [47.00442] * 3, rtol=1.0e-5)
    _assert_axes_aligned(transform)
