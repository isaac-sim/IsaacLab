# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import logging
import os
from typing import TYPE_CHECKING

import numpy as np
import trimesh

from pxr import Gf, Sdf, Tf, Usd, UsdGeom, UsdShade, Vt

from ..schemas import schemas
from ..schemas.schemas_cfg import SchemaFragment
from ..spawners.utils import apply_schema_props
from ..utils import delete_prim, export_prim_to_file
from .asset_converter_base import AssetConverterBase
from .mesh_converter_cfg import MeshConverterCfg

if TYPE_CHECKING:
    from PIL import Image

logger = logging.getLogger(__name__)


class MeshConverter(AssetConverterBase):
    """Converter for a triangle mesh file (for example OBJ, STL, PLY or glTF) to a USD file.

    This class reads the mesh with `trimesh`_ and writes its geometry to USD, with the vertex, face or material
    colors as display colors. It binds USD preview materials for diffuse colors and base color textures.
    All meshes in the file are merged into one, with scene transforms baked in. Animation and skins are
    not converted. Supported formats depend on the installed trimesh readers and exclude FBX.
    By default the USD file is instanceable.

    To make the asset instanceable, we must follow a certain structure dictated by how USD scene-graph
    instancing and physics work. The rigid body component must be added to each instance and not the
    referenced asset (i.e. the prototype prim itself). This is because the rigid body component defines
    properties that are specific to each instance and cannot be shared under the referenced asset. For
    more information, please check the `documentation <https://docs.isaacsim.omniverse.nvidia.com/latest/physics/simulation_fundamentals.html#rigid-body>`_.

    Due to the above, we follow the following structure:

    * ``{prim_path}`` - The root prim that is an Xform with the rigid body and mass APIs if configured.
    * ``{prim_path}/geometry`` - The prim that contains the mesh (and ``Looks`` when materials are bound).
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

    @property
    def usd_instanceable_meshes_path(self) -> str:
        """Keep the prototype private to this output, even when two inputs have the same name."""
        return f"./Props/{os.path.basename(self.usd_file_name)}_meshes.usd"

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
                    |- /Looks (when materials are bound)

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
        # Keep the original material and UVs before generating fallback display colors.
        materials = {}
        for index, part in enumerate(parts):
            visual = part.visual
            if visual.kind == "texture":
                source = visual.material
                pbr = source if isinstance(source, trimesh.visual.material.PBRMaterial) else source.to_pbr()
                materials[index] = (source.name, pbr, visual.uv)
                if visual.uv is not None and pbr.baseColorTexture is not None:
                    part.visual = visual.to_color()
                else:
                    part.visual = trimesh.visual.ColorVisuals(part, face_colors=pbr.main_color)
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
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        xform_prim = UsdGeom.Xform.Define(stage, f"/{mesh_file_basename}").GetPrim()
        stage.SetDefaultPrim(xform_prim)
        geom_prim = UsdGeom.Xform.Define(stage, f"/{mesh_file_basename}/geometry").GetPrim()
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

        if materials:
            self._write_materials(usd_mesh, parts, materials)

        mesh_prim_path = usd_mesh.GetPrim().GetPath()
        if cfg.collision_props is not None:
            apply_schema_props(
                cfg.collision_props,
                str(mesh_prim_path),
                schemas.apply_collision_properties,
                schemas.define_collision_properties,
                stage,
            )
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
                    prim_path=mesh_prim_path, fragments=mesh_collision_frags, stage=stage
                )
            else:
                schemas.define_mesh_collision_properties(
                    prim_path=mesh_prim_path, cfg=cfg.mesh_collision_props, stage=stage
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

        stage.Save()

    def _write_materials(
        self,
        mesh: UsdGeom.Mesh,
        parts: list[trimesh.Trimesh],
        materials: dict[int, tuple[str | None, trimesh.visual.material.PBRMaterial, np.ndarray | None]],
    ) -> None:
        """Bind preview surfaces to the original face ranges in the merged mesh."""
        stage = mesh.GetPrim().GetStage()
        looks = UsdGeom.Scope.Define(stage, mesh.GetPath().GetParentPath().AppendChild("Looks"))
        # trimesh concatenates both triangles and vertices in input order.
        faces = np.cumsum([0] + [len(part.faces) for part in parts])
        vertices = np.cumsum([0] + [len(part.vertices) for part in parts])
        uvs = None
        for index, (name, pbr, uv) in materials.items():
            path = f"{looks.GetPath()}/material_{index}"
            material = UsdShade.Material.Define(stage, path)
            if name:
                material.GetPrim().SetDisplayName(name)
            surface = UsdShade.Shader.Define(stage, f"{path}/Shader")
            surface.CreateIdAttr("UsdPreviewSurface")
            material.CreateSurfaceOutput().ConnectToSource(surface.CreateOutput("surface", Sdf.ValueTypeNames.Token))
            diffuse = surface.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f)
            color = np.ones(3) if pbr.baseColorFactor is None else pbr.baseColorFactor[:3] / 255.0
            diffuse.Set(Gf.Vec3f(*color.tolist()))
            if pbr.roughnessFactor is not None:
                surface.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(pbr.roughnessFactor)
            if pbr.metallicFactor is not None:
                surface.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(pbr.metallicFactor)
            if uv is not None and pbr.baseColorTexture is not None:
                if uvs is None:
                    uvs = np.zeros((vertices[-1], 2), dtype=np.float32)
                uvs[vertices[index] : vertices[index + 1]] = uv
                self._connect_texture(diffuse, pbr.baseColorTexture, color, index)

            binding = UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim())
            if len(parts) > 1:
                indices = np.arange(faces[index], faces[index + 1], dtype=np.int32)
                subset = binding.CreateMaterialBindSubset(f"part_{index}", Vt.IntArray.FromNumpy(indices))
                binding = UsdShade.MaterialBindingAPI.Apply(subset.GetPrim())
            binding.Bind(material)

        if uvs is not None:
            st = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(
                "st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex
            )
            st.Set(Vt.Vec2fArray.FromNumpy(uvs))

    def _connect_texture(self, diffuse: UsdShade.Input, image: Image.Image, color: np.ndarray, index: int) -> None:
        """Write the base color image and connect its UV sampler to the preview surface."""
        stage = diffuse.GetPrim().GetStage()
        path = diffuse.GetPrim().GetPath().GetParentPath()
        # Keep the extension so model.usd and model.usda can share a directory.
        filename = f"./textures/{os.path.basename(self.usd_file_name)}_{index}.png"
        os.makedirs(os.path.join(self.usd_dir, "textures"), exist_ok=True)
        image.convert("RGBA").save(os.path.join(self.usd_dir, filename))
        reader = UsdShade.Shader.Define(stage, f"{path}/UV")
        reader.CreateIdAttr("UsdPrimvarReader_float2")
        reader.CreateInput("varname", Sdf.ValueTypeNames.String).Set("st")
        sampler = UsdShade.Shader.Define(stage, f"{path}/Texture")
        sampler.CreateIdAttr("UsdUVTexture")
        sampler.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(filename)
        sampler.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
        sampler.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("repeat")
        sampler.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("repeat")
        sampler.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(*color.tolist(), 1.0))
        sampler.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(
            reader.CreateOutput("result", Sdf.ValueTypeNames.Float2)
        )
        diffuse.ConnectToSource(sampler.CreateOutput("rgb", Sdf.ValueTypeNames.Float3))
