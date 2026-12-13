# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import logging
import os

import numpy as np
import trimesh

from pxr import Gf, Sdf, Tf, Usd, UsdGeom, Vt

from ..schemas import schemas
from ..schemas.schemas_cfg import SchemaFragment
from ..spawners.utils import apply_schema_props
from ..utils import delete_prim, export_prim_to_file
from .asset_converter_base import AssetConverterBase
from .mesh_converter_cfg import MeshConverterCfg

logger = logging.getLogger(__name__)


class MeshConverter(AssetConverterBase):
    """Converter for a triangle mesh file (for example OBJ, STL, PLY or glTF) to a USD file.

    This class reads the mesh with `trimesh`_ and writes its geometry to USD, with the vertex, face or material
    colors as display colors (texture images are sampled at the vertices). All meshes in the file are merged into
    one, with scene transforms baked in. Materials, animation and skins are not converted, and the file formats
    are those the installed trimesh readers support (FBX is not one of them). It stores the output USD file in an
    instanceable format since that is what is typically used in all learning related applications.

    To make the asset instanceable, we must follow a certain structure dictated by how USD scene-graph
    instancing and physics work. The rigid body component must be added to each instance and not the
    referenced asset (i.e. the prototype prim itself). This is because the rigid body component defines
    properties that are specific to each instance and cannot be shared under the referenced asset. For
    more information, please check the `documentation <https://docs.isaacsim.omniverse.nvidia.com/latest/physics/simulation_fundamentals.html#rigid-body>`_.

    Due to the above, we follow the following structure:

    * ``{prim_path}`` - The root prim that is an Xform with the rigid body and mass APIs if configured.
    * ``{prim_path}/geometry`` - The prim that contains the mesh.
      If instancing is enabled, this prim will be an instanceable reference to the prototype prim.

    .. _trimesh: https://trimesh.org

    .. caution::
        The coordinates are kept as they are and Z-up convention is assumed, even though STL files from many CAD
        export programs and glTF files are Y-up. Asset orientation convention can either be modified directly in the
        export process or an offset can be added within the config in Isaac Lab.

    """

    cfg: MeshConverterCfg
    """The configuration instance for mesh to USD conversion."""

    def __init__(self, cfg: MeshConverterCfg):
        """Initializes the class.

        Args:
            cfg: The configuration instance for mesh to USD conversion.
        """
        super().__init__(cfg=cfg)

    """
    Implementation specific methods.
    """

    def _convert_asset(self, cfg: MeshConverterCfg):
        """Generate USD from a triangle mesh file.

        The USD file has Z-up axis and takes the file's units as meters.
        The asset hierarchy is arranged as follows:

        .. code-block:: none
            mesh_file_basename (default prim)
                |- /geometry
                    |- /mesh

        Args:
            cfg: The configuration for conversion of mesh to USD.

        Raises:
            ValueError: If the file holds no triangle mesh, an empty mesh or non-finite coordinates.
        """
        # resolve mesh name and format
        mesh_file_basename = os.path.splitext(os.path.basename(cfg.asset_path))[0]

        # Check if mesh_file_basename is a valid USD identifier
        if not Tf.IsValidIdentifier(mesh_file_basename):
            # Correct the name to a valid identifier and update the basename
            mesh_file_basename_original = mesh_file_basename
            mesh_file_basename = Tf.MakeValidIdentifier(mesh_file_basename)
            logger.warning(
                f"Input file name '{mesh_file_basename_original}' is an invalid identifier for the mesh prim path."
                f" Renaming it to '{mesh_file_basename}' for the conversion."
            )

        # Read every mesh in the file and merge them into one, as the scene transforms are baked in
        parts = trimesh.load_scene(cfg.asset_path, process=False).dump()
        if len(parts) == 0 or any(not isinstance(part, trimesh.Trimesh) or part.is_empty for part in parts):
            raise ValueError(f"Expected '{cfg.asset_path}' to contain only non-empty triangle meshes.")
        for part in parts:
            if part.visual.kind == "texture":
                # glTF and COLLADA materials are PBR; their simple form carries the base color and texture
                if isinstance(part.visual.material, trimesh.visual.material.PBRMaterial):
                    part.visual.material = part.visual.material.to_simple()
                # Keep the material color: sample the texture image at the vertices, or use the material's color
                if part.visual.uv is not None and part.visual.material.image is not None:
                    part.visual = part.visual.to_color()
                else:
                    part.visual = trimesh.visual.ColorVisuals(part, face_colors=part.visual.material.main_color)
        mesh = trimesh.util.concatenate(parts)
        if not np.isfinite(mesh.vertices).all():
            raise ValueError(f"The mesh in '{cfg.asset_path}' contains non-finite coordinates.")

        # Write into the output file's layer, so that the instance reference below resolves next to it and stages
        # that still hold an earlier conversion of the same file see the new content
        layer = Sdf.Layer.Find(self.usd_path)
        if layer is None:
            layer = Sdf.Layer.CreateNew(self.usd_path)
        else:
            layer.Clear()
        stage = Usd.Stage.Open(layer)
        # Z-up in meters
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        xform_prim = UsdGeom.Xform.Define(stage, f"/{mesh_file_basename}").GetPrim()
        stage.SetDefaultPrim(xform_prim)
        geom_prim = UsdGeom.Xform.Define(stage, f"/{mesh_file_basename}/geometry").GetPrim()
        # Write the triangles and their colors
        usd_mesh = UsdGeom.Mesh.Define(stage, f"/{mesh_file_basename}/geometry/mesh")
        usd_mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
        usd_mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.asarray(mesh.vertices, dtype=np.float32)))
        usd_mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(mesh.faces), 3, dtype=np.int32)))
        usd_mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(np.asarray(mesh.faces, dtype=np.int32).ravel()))
        usd_mesh.CreateExtentAttr(Vt.Vec3fArray.FromNumpy(np.asarray(mesh.bounds, dtype=np.float32)))
        if mesh.visual.kind in ("vertex", "face"):
            by_face = mesh.visual.kind == "face"
            rgba = mesh.visual.face_colors if by_face else mesh.visual.vertex_colors
            colors = np.ascontiguousarray(rgba[:, :3], dtype=np.float32) / 255.0
            interpolation = UsdGeom.Tokens.uniform if by_face else UsdGeom.Tokens.vertex
            usd_mesh.CreateDisplayColorPrimvar(interpolation).Set(Vt.Vec3fArray.FromNumpy(colors))

        # Apply collision schemas throughout the imported mesh hierarchy.
        for mesh_prim in Usd.PrimRange(geom_prim):
            if mesh_prim.IsA(UsdGeom.Mesh):
                # Collider properties such as offset, scale, etc. anchor at this mesh prim.
                if cfg.collision_props is not None:
                    apply_schema_props(
                        cfg.collision_props,
                        str(mesh_prim.GetPath()),
                        schemas.apply_collision_properties,
                        schemas.define_collision_properties,
                        stage,
                    )
                # Add collision mesh
                if cfg.mesh_collision_props is not None:
                    # Transition bridge: route a fragment (or list of fragments) through the new
                    # ``apply_mesh_collision_properties`` family writer; otherwise fall back to the
                    # legacy single-cfg ``define_mesh_collision_properties`` path.
                    mesh_collision_frags = (
                        cfg.mesh_collision_props
                        if isinstance(cfg.mesh_collision_props, (list, tuple))
                        else [cfg.mesh_collision_props]
                    )
                    if all(isinstance(f, SchemaFragment) for f in mesh_collision_frags):
                        schemas.apply_mesh_collision_properties(
                            prim_path=mesh_prim.GetPath(), fragments=mesh_collision_frags, stage=stage
                        )
                    else:
                        schemas.define_mesh_collision_properties(
                            prim_path=mesh_prim.GetPath(), cfg=cfg.mesh_collision_props, stage=stage
                        )
        # Apply translation, rotation, and scale to the Xform
        geom_xform = UsdGeom.Xform(geom_prim)
        geom_xform.ClearXformOpOrder()

        # translation
        translate_op = geom_xform.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble)
        translate_op.Set(Gf.Vec3d(*cfg.translation))
        # rotation
        orient_op = geom_xform.AddOrientOp(UsdGeom.XformOp.PrecisionDouble)
        orient_op.Set(Gf.Quatd(cfg.rotation[3], cfg.rotation[0], cfg.rotation[1], cfg.rotation[2]))
        # scale
        scale_op = geom_xform.AddScaleOp(UsdGeom.XformOp.PrecisionDouble)
        scale_op.Set(Gf.Vec3d(*cfg.scale))

        # Handle instanceable
        # Create a new Xform prim that will be the prototype prim
        if cfg.make_instanceable:
            # Export Xform to a file so we can reference it from all instances
            export_prim_to_file(
                path=os.path.join(self.usd_dir, self.usd_instanceable_meshes_path),
                source_prim_path=geom_prim.GetPath(),
                stage=stage,
            )
            # Delete the original prim that will now be a reference
            geom_prim_path = geom_prim.GetPath().pathString
            delete_prim(geom_prim_path, stage=stage)
            # Update references to exported Xform and make it instanceable
            geom_undef_prim = stage.DefinePrim(geom_prim_path)
            geom_undef_prim.GetReferences().AddReference(self.usd_instanceable_meshes_path, primPath=geom_prim_path)
            geom_undef_prim.SetInstanceable(True)

        # Mass and rigid body properties go on the top-level prim after everything else so that
        # instances of this asset do not unintentionally share them.
        xform_prim_path = str(xform_prim.GetPath())
        if cfg.mass_props is not None:
            apply_schema_props(
                cfg.mass_props, xform_prim_path, schemas.apply_mass_properties, schemas.define_mass_properties, stage
            )
        if cfg.rigid_props is not None:
            apply_schema_props(
                cfg.rigid_props,
                xform_prim_path,
                schemas.apply_rigid_body_properties,
                schemas.define_rigid_body_properties,
                stage,
            )

        # Write the USD file
        stage.Save()
