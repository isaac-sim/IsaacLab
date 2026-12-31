# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause


"""Utility functions for working with meshes."""

from collections.abc import Callable

import numpy as np
import trimesh

from pxr import Usd, UsdGeom

__all__ = [
    "read_triangle_mesh",
    "create_trimesh_from_geom_mesh",
    "create_trimesh_from_geom_shape",
    "convert_faces_to_triangles",
    "PRIMITIVE_MESH_TYPES",
]


def read_triangle_mesh(mesh_prim: Usd.Prim) -> tuple[np.ndarray, np.ndarray]:
    """Read local vertices (N, 3) and triangle indices (M, 3) without applying the USD prim transform."""
    if not mesh_prim.IsA(UsdGeom.Mesh):
        raise ValueError(f"Prim at path '{mesh_prim.GetPath()}' is not a mesh.")
    mesh = UsdGeom.Mesh(mesh_prim)
    points = np.asarray(mesh.GetPointsAttr().Get())
    faces = convert_faces_to_triangles(
        np.asarray(mesh.GetFaceVertexIndicesAttr().Get()), np.asarray(mesh.GetFaceVertexCountsAttr().Get())
    )
    return points, faces


def create_trimesh_from_geom_mesh(mesh_prim: Usd.Prim) -> trimesh.Trimesh:
    """Create a Trimesh from the local geometry of a USD mesh prim."""
    return trimesh.Trimesh(*read_triangle_mesh(mesh_prim))


def create_trimesh_from_geom_shape(prim: Usd.Prim) -> trimesh.Trimesh:
    """Converts a primitive object to a trimesh.

    Args:
        prim: The prim that should be converted to a trimesh.

    Returns:
        A trimesh object representing the primitive in its local coordinates. Cylinders, capsules,
        and cones respect their authored axis, with cone apices pointing along the positive axis.
        Prim transforms are not applied.

    Raises:
        ValueError: If the prim is not a supported primitive. Check PRIMITIVE_MESH_TYPES for supported primitives.
    """
    if prim.GetTypeName() not in PRIMITIVE_MESH_TYPES:
        raise ValueError(f"Prim at path '{prim.GetPath()}' is not a primitive mesh. Cannot convert to trimesh.")

    return _MESH_CONVERTERS_CALLBACKS[prim.GetTypeName()](prim)


def convert_faces_to_triangles(faces: np.ndarray, point_counts: np.ndarray) -> np.ndarray:
    """Fan-triangulate flat USD face indices into an array of shape (num_triangles, 3), preserving winding."""
    if (point_counts == 3).all():
        return faces.reshape(-1, 3)
    if (point_counts == 4).all():
        return faces.reshape(-1, 4).take([0, 1, 2, 0, 2, 3], axis=1).reshape(-1, 3)

    # Every corner after the first two completes a triangle with the first and previous corners.
    starts = np.cumsum(point_counts) - point_counts
    first = np.repeat(starts, point_counts)
    last = np.flatnonzero(np.arange(faces.size) >= first + 2)
    return np.column_stack((faces[first[last]], faces[last - 1], faces[last]))


"""
Internal USD Shape Handlers.
"""


def _create_plane_trimesh(prim: Usd.Prim) -> trimesh.Trimesh:
    """Creates a trimesh for a plane primitive."""
    size = (2e6, 2e6)
    vertices = np.array([[size[0], size[1], 0], [size[0], 0.0, 0], [0.0, size[1], 0], [0.0, 0.0, 0]]) - np.array(
        [size[0] / 2.0, size[1] / 2.0, 0.0]
    )
    faces = np.array([[1, 0, 2], [2, 3, 1]])
    return trimesh.Trimesh(vertices=vertices, faces=faces)


def _create_cube_trimesh(prim: Usd.Prim) -> trimesh.Trimesh:
    """Creates a trimesh for a cube primitive."""
    size = prim.GetAttribute("size").Get()
    extends = [size, size, size]
    return trimesh.creation.box(extends)


def _create_sphere_trimesh(prim: Usd.Prim, subdivisions: int = 2) -> trimesh.Trimesh:
    """Creates a trimesh for a sphere primitive."""
    radius = prim.GetAttribute("radius").Get()
    return trimesh.creation.icosphere(radius=radius, subdivisions=subdivisions)


def _align_length_axis(mesh: trimesh.Trimesh, axis: str) -> trimesh.Trimesh:
    """Rotates a Z-aligned trimesh so its length points along the USD ``axis`` attribute."""
    if axis == "X":
        mesh.apply_transform(trimesh.transformations.rotation_matrix(np.radians(90), [0, 1, 0]))
    elif axis == "Y":
        mesh.apply_transform(trimesh.transformations.rotation_matrix(np.radians(-90), [1, 0, 0]))
    return mesh


def _create_cylinder_trimesh(prim: Usd.Prim) -> trimesh.Trimesh:
    """Creates a trimesh for a cylinder primitive."""
    radius = prim.GetAttribute("radius").Get()
    height = prim.GetAttribute("height").Get()
    mesh = trimesh.creation.cylinder(radius=radius, height=height)
    return _align_length_axis(mesh, prim.GetAttribute("axis").Get())


def _create_capsule_trimesh(prim: Usd.Prim) -> trimesh.Trimesh:
    """Creates a trimesh for a capsule primitive."""
    radius = prim.GetAttribute("radius").Get()
    height = prim.GetAttribute("height").Get()
    mesh = trimesh.creation.capsule(radius=radius, height=height)
    return _align_length_axis(mesh, prim.GetAttribute("axis").Get())


def _create_cone_trimesh(prim: Usd.Prim) -> trimesh.Trimesh:
    """Creates a trimesh for a cone primitive."""
    radius = prim.GetAttribute("radius").Get()
    height = prim.GetAttribute("height").Get()
    mesh = trimesh.creation.cone(radius=radius, height=height)
    # shift all vertices down by height/2 for usd / trimesh cone primitive definition discrepancy
    mesh.apply_translation((0.0, 0.0, -height / 2.0))
    return _align_length_axis(mesh, prim.GetAttribute("axis").Get())


_MESH_CONVERTERS_CALLBACKS: dict[str, Callable[[Usd.Prim], trimesh.Trimesh]] = {
    "Plane": _create_plane_trimesh,
    "Cube": _create_cube_trimesh,
    "Sphere": _create_sphere_trimesh,
    "Cylinder": _create_cylinder_trimesh,
    "Capsule": _create_capsule_trimesh,
    "Cone": _create_cone_trimesh,
}

PRIMITIVE_MESH_TYPES = list(_MESH_CONVERTERS_CALLBACKS.keys())
"""List of supported primitive mesh types that can be converted to a trimesh."""
