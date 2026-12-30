# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import logging
import os
import tempfile
from contextlib import nullcontext
from typing import TYPE_CHECKING

import numpy as np
from filelock import FileLock

from ... import converters, schemas
from ...utils import (
    add_labels,
    bind_physics_material,
    bind_visual_material,
    change_prim_property,
    clone,
    create_prim,
    find_matching_prims,
    get_all_matching_child_prims,
    get_current_stage,
    get_first_matching_child_prim,
    has_deformable_body_api,
    make_uninstanceable,
    move_rigid_body_to_root,
    select_usd_variants,
    set_prim_visibility,
)
from ..materials import PreviewSurfaceCfg, SurfaceDeformableBodyMaterialBaseCfg
from ..materials.physics_materials import spawn_physics_material
from ..materials.visual_materials import _author_material_inputs
from ..utils import (
    apply_mesh_collision_props,
    apply_schema_props,
    bare_fragments,
    fragment_mapping,
    props_expr,
    resolve_deformable_slot,
    subtree_carries_api,
)
from . import from_files_cfg

if TYPE_CHECKING:
    from pxr import Gf, Sdf, Usd  # noqa: F401

logger = logging.getLogger(__name__)


@clone
def spawn_from_usd(
    prim_path: str,
    cfg: from_files_cfg.UsdFileCfg,
    translation: tuple[float, float, float] | None = None,
    orientation: tuple[float, float, float, float] | None = None,
    **kwargs,
) -> Usd.Prim:
    """Spawn an asset from a USD file and override the settings with the given config.

    In the case of a USD file, the asset is spawned at the default prim specified in the USD file.
    If a default prim is not specified, then the asset is spawned at the root prim.

    In case a prim already exists at the given prim path, then the function does not create a new prim
    or throw an error that the prim already exists. Instead, it just takes the existing prim and overrides
    the settings with the given config.

    .. note::
        This function is decorated with :func:`clone` that resolves prim path into list of paths
        if the input prim path is a regex pattern. This is done to support spawning multiple assets
        from a single and cloning the USD prim at the given path expression.

    Args:
        prim_path: The prim path or pattern to spawn the asset at. If the prim path is a regex pattern,
            then the asset is spawned at all the matching prim paths.
        cfg: The configuration instance.
        translation: The translation to apply to the prim w.r.t. its parent prim. Defaults to None, in which
            case the translation specified in the USD file is used.
        orientation: The orientation in (x, y, z, w) to apply to the prim w.r.t. its parent prim. Defaults to None,
            in which case the orientation specified in the USD file is used.

    Returns:
        The prim of the spawned asset.

    Raises:
        FileNotFoundError: If the USD file does not exist at the given path.
    """
    # spawn asset from the given usd file
    return spawn_from_usd_file(prim_path, cfg.usd_path, cfg, translation, orientation)


@clone
def spawn_from_urdf(
    prim_path: str,
    cfg: from_files_cfg.UrdfFileCfg,
    translation: tuple[float, float, float] | None = None,
    orientation: tuple[float, float, float, float] | None = None,
    **kwargs,
) -> Usd.Prim:
    """Spawn an asset from a URDF file and override the settings with the given config.

    It uses the :class:`UrdfConverter` class to create a USD file from URDF. This file is then imported
    at the specified prim path.

    In case a prim already exists at the given prim path, then the function does not create a new prim
    or throw an error that the prim already exists. Instead, it just takes the existing prim and overrides
    the settings with the given config.

    .. note::
        This function is decorated with :func:`clone` that resolves prim path into list of paths
        if the input prim path is a regex pattern. This is done to support spawning multiple assets
        from a single and cloning the USD prim at the given path expression.

    Args:
        prim_path: The prim path or pattern to spawn the asset at. If the prim path is a regex pattern,
            then the asset is spawned at all the matching prim paths.
        cfg: The configuration instance.
        translation: The translation to apply to the prim w.r.t. its parent prim. Defaults to None, in which
            case the translation specified in the generated USD file is used.
        orientation: The orientation in (x, y, z, w) to apply to the prim w.r.t. its parent prim. Defaults to None,
            in which case the orientation specified in the generated USD file is used.

    Returns:
        The prim of the spawned asset.

    Raises:
        FileNotFoundError: If the URDF file does not exist at the given path.
    """
    # urdf loader to convert urdf to usd
    urdf_loader = converters.UrdfConverter(cfg)
    # spawn asset from the generated usd file
    return spawn_from_usd_file(prim_path, urdf_loader.usd_path, cfg, translation, orientation)


@clone
def spawn_from_mjcf(
    prim_path: str,
    cfg: from_files_cfg.MjcfFileCfg,
    translation: tuple[float, float, float] | None = None,
    orientation: tuple[float, float, float, float] | None = None,
) -> Usd.Prim:
    """Spawn an asset from a MJCF file and override the settings with the given config.

    It uses the :class:`MjcfConverter` class to create a USD file from MJCF. This file is then imported
    at the specified prim path.

    In case a prim already exists at the given prim path, then the function does not create a new prim
    or throw an error that the prim already exists. Instead, it just takes the existing prim and overrides
    the settings with the given config.

    .. note::
        This function is decorated with :func:`clone` that resolves prim path into list of paths
        if the input prim path is a regex pattern. This is done to support spawning multiple assets
        from a single and cloning the USD prim at the given path expression.

    Args:
        prim_path: The prim path or pattern to spawn the asset at. If the prim path is a regex pattern,
            then the asset is spawned at all the matching prim paths.
        cfg: The configuration instance.
        translation: The translation to apply to the prim w.r.t. its parent prim. Defaults to None, in which
            case the translation specified in the generated USD file is used.
        orientation: The orientation in (x, y, z, w) to apply to the prim w.r.t. its parent prim. Defaults to None,
            in which case the orientation specified in the generated USD file is used.

    Returns:
        The prim of the spawned asset.

    Raises:
        FileNotFoundError: If the MJCF file does not exist at the given path.
    """
    # mjcf loader to convert mjcf to usd
    mjcf_loader = converters.MjcfConverter(cfg)
    # spawn asset from the generated usd file
    return spawn_from_usd_file(prim_path, mjcf_loader.usd_path, cfg, translation, orientation)


@clone
def spawn_from_mesh(
    prim_path: str,
    cfg: from_files_cfg.MeshFileCfg,
    translation: tuple[float, float, float] | None = None,
    orientation: tuple[float, float, float, float] | None = None,
    **kwargs,
) -> Usd.Prim:
    """Spawn a mesh from a mesh file or from in-memory triangle data.

    A mesh file path is converted to USD with :class:`~isaaclab.sim.converters.MeshConverter`, which
    also applies the collision, mass, and rigid body properties, and the result is referenced at
    ``prim_path``. In-memory meshes are authored as an Xform at ``prim_path`` with a USD mesh prim at
    ``{prim_path}/mesh``.

    .. note::
        This function is decorated with :func:`clone` that resolves prim path into list of paths
        if the input prim path is a regex pattern. This is done to support spawning multiple assets
        from a single configuration.

    Args:
        prim_path: The prim path or pattern to spawn the mesh at.
        cfg: The mesh spawner configuration.
        translation: Translation of the mesh root [m] with respect to its parent prim. Defaults to None,
            in which case the translation is not modified.
        orientation: Orientation of the mesh root in (x, y, z, w) with respect to its parent prim.
            Defaults to None, in which case the orientation is not modified.
        **kwargs: Additional keyword arguments, unused and accepted for compatibility with other spawners.

    Returns:
        The prim of the spawned mesh root.

    Raises:
        ValueError: If the in-memory mesh data does not have the expected shapes.
    """
    if isinstance(cfg.mesh, str):
        mesh_converter = converters.MeshConverter(
            converters.MeshConverterCfg(
                asset_path=cfg.mesh,
                mass_props=cfg.mass_props,
                rigid_props=cfg.rigid_props,
                collision_props=cfg.collision_props,
                mesh_collision_props=cfg.mesh_collision_props if cfg.collision_props is not None else None,
            )
        )
        usd_cfg = from_files_cfg.UsdFileCfg(
            usd_path=mesh_converter.usd_path,
            scale=cfg.scale,
            visual_material_path=cfg.visual_material_path,
            visual_material=cfg.visual_material,
            physics_material_path=cfg.physics_material_path,
            physics_material=cfg.physics_material,
        )
        return spawn_from_usd_file(prim_path, mesh_converter.usd_path, usd_cfg, translation, orientation)

    return _spawn_mesh_data(prim_path, cfg, translation, orientation)


def spawn_ground_plane(
    prim_path: str,
    cfg: from_files_cfg.GroundPlaneCfg,
    translation: tuple[float, float, float] | None = None,
    orientation: tuple[float, float, float, float] | None = None,
    **kwargs,
) -> Usd.Prim:
    """Spawns a ground plane into the scene.

    This function loads the USD file containing the grid plane asset from Isaac Sim. It may
    not work with other assets for ground planes. In those cases, please use the `spawn_from_usd`
    function.

    Note:
        This function takes keyword arguments to be compatible with other spawners. However, it does not
        use any of the kwargs.

    Args:
        prim_path: The path to spawn the asset at.
        cfg: The configuration instance.
        translation: The translation to apply to the prim w.r.t. its parent prim. Defaults to None, in which
            case the translation specified in the USD file is used.
        orientation: The orientation in (x, y, z, w) to apply to the prim w.r.t. its parent prim. Defaults to None,
            in which case the orientation specified in the USD file is used.

    Returns:
        The prim of the spawned asset.

    Raises:
        ValueError: If the prim path already exists.
    """
    stage = get_current_stage()
    prim = create_prim(prim_path, usd_path=cfg.usd_path, translation=translation, orientation=orientation, stage=stage)

    if cfg.physics_material is not None:
        material_path = f"{prim_path}/physicsMaterial"
        spawn_physics_material(material_path, cfg.physics_material, stage=stage)
        collision_prim = get_first_matching_child_prim(
            prim_path, predicate=lambda _prim: _prim.GetTypeName() == "Plane", stage=stage
        )
        if collision_prim is None:
            raise ValueError(f"No collision prim found at path: '{prim_path}'.")
        bind_physics_material(str(collision_prim.GetPath()), material_path, stage=stage)

    # Scale only the mesh
    # Warning: This is specific to the default grid plane asset.
    environment_prim = stage.GetPrimAtPath(f"{prim_path}/Environment")
    if environment_prim.IsValid():
        environment_prim.GetAttribute("xformOp:scale").Set((cfg.size[0] / 100.0, cfg.size[1] / 100.0, 1.0))

        # The default asset maps its texture through ``primvars:st`` alone, so rescale the UVs with the
        # plane to keep the 2 m tile -- and therefore the 1 m checks -- metric in every renderer.
        if cfg.usd_path == from_files_cfg._DEFAULT_GROUND_PLANE_USD:
            from pxr import Gf, UsdGeom  # noqa: PLC0415

            half_u = cfg.size[0] / (2.0 * from_files_cfg._DEFAULT_GROUND_PLANE_TILE_SIZE)
            half_v = cfg.size[1] / (2.0 * from_files_cfg._DEFAULT_GROUND_PLANE_TILE_SIZE)
            mesh = UsdGeom.Mesh(stage.GetPrimAtPath(f"{prim_path}/Environment/Geometry"))
            UsdGeom.PrimvarsAPI(mesh).GetPrimvar("st").Set(
                [
                    Gf.Vec2f(-half_u, -half_v),
                    Gf.Vec2f(half_u, -half_v),
                    Gf.Vec2f(half_u, half_v),
                    Gf.Vec2f(-half_u, half_v),
                ]
            )

    # Change the color of the plane
    # Warning: This is specific to the default grid plane asset.
    if cfg.color is not None:
        from pxr import Gf, Sdf  # noqa: PLC0415

        change_prim_property(
            prop_path=f"{prim_path}/Looks/theGrid/Shader.inputs:diffuse_tint",
            value=Gf.Vec3f(*cfg.color),
            stage=stage,
            type_to_create_if_not_exist=Sdf.ValueTypeNames.Color3f,
        )
    # Hide the asset's light: it isn't bright enough and interferes with the user's lighting
    light_prim = stage.GetPrimAtPath(f"{prim_path}/SphereLight")
    if light_prim.IsValid():
        set_prim_visibility(light_prim, False)

    # semantic labels do not allow spaces
    if cfg.semantic_tags is not None:
        for semantic_type, semantic_value in cfg.semantic_tags:
            add_labels(prim, labels=[semantic_value.replace(" ", "_")], instance_name=semantic_type.replace(" ", "_"))
    set_prim_visibility(prim, cfg.visible)
    return prim


"""
Helper functions.
"""


def _body_family_targeting(value, prim_path: str, api_type) -> tuple[dict | None, bool]:
    """Resolve the target mapping and API-creation flag for one body schema family.

    Assets that already carry the family's defining API are tuned in place, wherever the carriers
    sit in the subtree. Authored art assets ship without physics schemas, though, and a task
    configuration turns one into a simulated body simply by handing the spawner a fragment. For
    that convenience form the family falls back to the spawn prim: the API is created there and
    the fragments are authored onto it, so the asset becomes a single body rather than silently
    reaching the backend with none. An explicit mapping is always honored as written.

    Args:
        value: The value of the family's spawner-configuration field.
        prim_path: The path of the spawn prim that anchors the target patterns.
        api_type: The USD API schema that defines the family (e.g. ``UsdPhysics.RigidBodyAPI``).

    Returns:
        A tuple ``(mapping, create_if_missing)``. The mapping is None when the value is a legacy
        configuration that must route to the legacy writers.
    """
    mapping = fragment_mapping(value, "(/.*)?")
    if mapping is None or not mapping or not bare_fragments(value):
        return mapping, False
    if subtree_carries_api(prim_path, api_type, get_current_stage()):
        return mapping, False
    return {"": next(iter(mapping.values()))}, True


def _apply_body_schema_properties(prim_path: str, cfg: from_files_cfg.FileCfg) -> None:
    """Author the rigid-body, collision, mesh-collision, and mass schema families on the spawned asset.

    Fragment mappings apply one writer call per entry, in insertion order (later entries override
    earlier ones per attribute); legacy single cfgs route to the legacy nested writers.

    Args:
        prim_path: The path of the spawn prim that anchors the target patterns.
        cfg: The file spawner configuration carrying the schema fields.
    """
    from pxr import UsdPhysics  # noqa: PLC0415

    # modify rigid body properties
    if cfg.rigid_props is not None:
        rigid_props_mapping, rigid_props_create = _body_family_targeting(
            cfg.rigid_props, prim_path, UsdPhysics.RigidBodyAPI
        )
        if rigid_props_mapping is not None:
            for pattern, fragments in rigid_props_mapping.items():
                schemas.apply_rigid_body_properties(
                    props_expr(prim_path, pattern), fragments, create_if_missing=rigid_props_create
                )
        else:
            schemas.modify_rigid_body_properties(prim_path, cfg.rigid_props)
    # modify collision properties
    if cfg.collision_props is not None:
        collision_props_mapping, collision_props_create = _body_family_targeting(
            cfg.collision_props, prim_path, UsdPhysics.CollisionAPI
        )
        if collision_props_mapping is not None:
            for pattern, fragments in collision_props_mapping.items():
                schemas.apply_collision_properties(
                    props_expr(prim_path, pattern), fragments, create_if_missing=collision_props_create
                )
        else:
            schemas.modify_collision_properties(prim_path, cfg.collision_props)
    # modify mesh-collision properties on the colliders, including any created by collision_props above
    if cfg.mesh_collision_props is not None:
        apply_mesh_collision_props(cfg.mesh_collision_props, prim_path, "(/.*)?", get_current_stage())
    # modify mass properties
    if cfg.mass_props is not None:
        mass_props_mapping, mass_props_create = _body_family_targeting(cfg.mass_props, prim_path, UsdPhysics.MassAPI)
        if mass_props_mapping is not None:
            for pattern, fragments in mass_props_mapping.items():
                schemas.apply_mass_properties(
                    props_expr(prim_path, pattern),
                    fragments,
                    create_if_missing=cfg.mass_props_create_if_missing or mass_props_create,
                )
        else:
            schemas.modify_mass_properties(prim_path, cfg.mass_props)


def _apply_articulation_schema_properties(prim_path: str, cfg: from_files_cfg.FileCfg) -> None:
    """Author the articulation-root, tendon, and joint-drive schema families on the spawned asset.

    Fragment mappings apply one writer call per entry, in insertion order (later entries override
    earlier ones per attribute); legacy single cfgs route to the legacy nested writers.

    Args:
        prim_path: The path of the spawn prim that anchors the target patterns.
        cfg: The file spawner configuration carrying the schema fields.
    """
    # modify articulation root properties
    # ``fix_root_link`` is a spawner-level topology flag (not a schema property); it is honored on the
    # fragment path independently of whether any articulation schema properties were supplied.
    articulation_props = cfg.articulation_props
    articulation_fix_root_link = cfg.fix_root_link
    # a legacy single cfg routes to the legacy writer -- it owns its own ``fix_root_link`` field; a
    # mapping (also an empty one) routes to the fragment writer, where the spawner-level topology
    # flag is honored even without any schema properties to author.
    articulation_mapping = fragment_mapping(articulation_props, "(/.*)?")
    if articulation_props is not None and articulation_mapping is None:
        if articulation_fix_root_link is not None:
            logger.warning(
                f"Ignoring the spawner-level 'fix_root_link={articulation_fix_root_link}' because"
                " 'articulation_props' is a legacy cfg, which owns its own 'fix_root_link' field. Set"
                " it on that cfg instead."
            )
        schemas.modify_articulation_root_properties(prim_path, articulation_props)
    else:
        articulation_entries = list(articulation_mapping.items()) if articulation_mapping else []
        if articulation_entries:
            # the root topology is fixed once; entries after the first must not re-fix it
            for index, (pattern, fragments) in enumerate(articulation_entries):
                schemas.apply_articulation_root_properties(
                    props_expr(prim_path, pattern),
                    fragments,
                    fix_root_link=articulation_fix_root_link if index == 0 else None,
                    create_if_missing=cfg.articulation_props_create_if_missing,
                )
        elif articulation_fix_root_link is not None:
            # topology-only path: no fragments to author, but the root link must still be fixed
            schemas.apply_articulation_root_properties(
                props_expr(prim_path, "(/.*)?"),
                [],
                fix_root_link=articulation_fix_root_link,
                create_if_missing=cfg.articulation_props_create_if_missing,
            )
    # modify tendon properties
    if cfg.fixed_tendons_props is not None:
        fixed_tendons_props_mapping = fragment_mapping(cfg.fixed_tendons_props, "(/.*)?")
        if fixed_tendons_props_mapping is not None:
            for pattern, fragments in fixed_tendons_props_mapping.items():
                schemas.apply_fixed_tendon_properties(props_expr(prim_path, pattern), fragments)
        else:
            schemas.modify_fixed_tendon_properties(prim_path, cfg.fixed_tendons_props)
    if cfg.spatial_tendons_props is not None:
        spatial_tendons_props_mapping = fragment_mapping(cfg.spatial_tendons_props, "(/.*)?")
        if spatial_tendons_props_mapping is not None:
            for pattern, fragments in spatial_tendons_props_mapping.items():
                schemas.apply_spatial_tendon_properties(props_expr(prim_path, pattern), fragments)
        else:
            schemas.modify_spatial_tendon_properties(prim_path, cfg.spatial_tendons_props)
    # define drive API on the joints
    # note: these are only for setting low-level simulation properties. all others should be set or are
    #  and overridden by the articulation/actuator properties.
    if cfg.joint_drive_props is not None:
        # fragment mapping -> apply_joint_drive_properties (the MujocoJointCfg fragment handles its
        # own body-gravcomp coupling in apply_mujoco_joint, so the fragment path adds no backend
        # coupling here); a legacy single cfg -> the pre-existing gravcomp auto-enable +
        # modify_joint_drive_properties below.
        joint_drive_props_mapping = fragment_mapping(cfg.joint_drive_props, "(/.*)?")
        if joint_drive_props_mapping is not None:
            for pattern, fragments in joint_drive_props_mapping.items():
                schemas.apply_joint_drive_properties(
                    props_expr(prim_path, pattern),
                    fragments,
                    ensure_drives_exist=cfg.ensure_drives_exist,
                    create_if_missing=cfg.joint_drive_props_create_if_missing,
                )
        else:
            # auto-enable body-level gravcomp if joint-level actuator gravcomp is requested
            # without it — actuatorgravcomp has no effect since there are no forces to route.
            # Only auto-populates when the user did not already set ``gravcomp`` themselves;
            # an explicit ``MujocoRigidBodyPropertiesCfg(gravcomp=0.5)`` is preserved as-is.
            from isaaclab_newton.sim.schemas.schemas_cfg import (
                MujocoJointDrivePropertiesCfg,
                MujocoRigidBodyCfg,
                MujocoRigidBodyPropertiesCfg,
            )

            # gravcomp may be authored either via the legacy MujocoRigidBodyPropertiesCfg or via a
            # MujocoRigidBodyCfg fragment in the rigid_props mapping. Treat either as "already set".
            rigid_props_mapping = fragment_mapping(cfg.rigid_props, "(/.*)?")
            if rigid_props_mapping is not None:
                rigid_props_list = [fragment for fragments in rigid_props_mapping.values() for fragment in fragments]
            else:
                rigid_props_list = [cfg.rigid_props]
            body_gravcomp_unset = not any(
                isinstance(f, (MujocoRigidBodyPropertiesCfg, MujocoRigidBodyCfg)) and f.gravcomp is not None
                for f in rigid_props_list
            )
            if (
                isinstance(cfg.joint_drive_props, MujocoJointDrivePropertiesCfg)
                and cfg.joint_drive_props.actuatorgravcomp
                and body_gravcomp_unset
            ):
                logger.info(
                    "Joint-level actuator gravity compensation requires body-level gravcomp."
                    " Auto-setting MujocoRigidBodyPropertiesCfg(gravcomp=1.0)."
                )
                schemas.modify_rigid_body_properties(prim_path, MujocoRigidBodyPropertiesCfg(gravcomp=1.0))
            schemas.modify_joint_drive_properties(prim_path, cfg.joint_drive_props)


def _triangle_mesh_arrays(mesh_source) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Return the vertices, triangle faces, and RGBA vertex colors in ``[0, 1]`` of an in-memory mesh source."""
    if isinstance(mesh_source, from_files_cfg.MeshFileCfg.TrimeshObjectCfg):
        mesh = mesh_source.mesh
        vertices, faces, colors = mesh.vertices, mesh.faces, mesh.visual.vertex_colors
    elif isinstance(mesh_source, from_files_cfg.MeshFileCfg.TriangleMeshCfg):
        vertices, faces, colors = mesh_source.vertices, mesh_source.faces, mesh_source.vertex_colors
    else:
        raise TypeError(
            "Expected a mesh file path, MeshFileCfg.TriangleMeshCfg, or MeshFileCfg.TrimeshObjectCfg."
            f" Received: {type(mesh_source).__name__}."
        )

    vertices = np.asarray(vertices, dtype=np.float32)
    faces = np.asarray(faces, dtype=np.int64)
    if vertices.ndim != 2 or vertices.shape[1] != 3:
        raise ValueError(f"Expected mesh vertices with shape (num_vertices, 3). Received: {vertices.shape}.")
    if faces.ndim != 2 or faces.shape[1] != 3:
        raise ValueError(f"Expected triangle faces with shape (num_faces, 3). Received: {faces.shape}.")
    if colors is None or len(colors) == 0:
        return vertices, faces, None

    colors = np.asarray(colors, dtype=np.float32)
    if colors.shape not in ((len(vertices), 3), (len(vertices), 4)):
        raise ValueError(
            f"Expected one RGB or RGBA color per vertex, shape ({len(vertices)}, 3 or 4). Received: {colors.shape}."
        )
    if colors.max() > 1.0:
        colors = colors / 255.0
    if colors.shape[1] == 3:
        colors = np.hstack([colors, np.ones((len(colors), 1), dtype=np.float32)])
    return vertices, faces, colors


def _spawn_mesh_data(
    prim_path: str,
    cfg: from_files_cfg.MeshFileCfg,
    translation: tuple[float, float, float] | None,
    orientation: tuple[float, float, float, float] | None,
) -> Usd.Prim:
    """Author an in-memory mesh as an Xform at ``prim_path`` with a mesh prim at ``{prim_path}/mesh``."""
    from pxr import Sdf, UsdGeom  # noqa: PLC0415

    stage = get_current_stage()
    vertices, faces, colors = _triangle_mesh_arrays(cfg.mesh)

    root_prim = create_prim(
        prim_path, "Xform", translation=translation, orientation=orientation, scale=cfg.scale, stage=stage
    )
    mesh_prim_path = f"{prim_path}/mesh"
    mesh_prim = create_prim(
        mesh_prim_path,
        "Mesh",
        attributes={
            "points": vertices,
            "faceVertexIndices": faces.flatten(),
            "faceVertexCounts": np.full(len(faces), 3),
            "subdivisionScheme": "bilinear",
        },
        stage=stage,
    )
    if colors is not None:
        UsdGeom.PrimvarsAPI(mesh_prim).CreatePrimvar(
            "displayColor", Sdf.ValueTypeNames.Color3fArray, UsdGeom.Tokens.vertex
        ).Set(colors[:, :3])
        UsdGeom.PrimvarsAPI(mesh_prim).CreatePrimvar(
            "displayOpacity", Sdf.ValueTypeNames.FloatArray, UsdGeom.Tokens.vertex
        ).Set(colors[:, 3])

    # collision properties anchor at the mesh prim, like the mesh converter
    if cfg.collision_props is not None:
        apply_schema_props(
            cfg.collision_props,
            mesh_prim_path,
            schemas.apply_collision_properties,
            schemas.define_collision_properties,
            stage,
        )
        if cfg.mesh_collision_props is not None:
            apply_mesh_collision_props(cfg.mesh_collision_props, mesh_prim_path, "", stage)

    if cfg.visual_material is not None:
        material_path = (
            cfg.visual_material_path
            if cfg.visual_material_path.startswith("/")
            else f"{prim_path}/{cfg.visual_material_path}"
        )
        cfg.visual_material.func(material_path, cfg.visual_material)
        bind_visual_material(mesh_prim_path, material_path, stage=stage)
    if cfg.physics_material is not None:
        material_path = (
            cfg.physics_material_path
            if cfg.physics_material_path.startswith("/")
            else f"{prim_path}/{cfg.physics_material_path}"
        )
        spawn_physics_material(material_path, cfg.physics_material, stage=stage)
        bind_physics_material(mesh_prim_path, material_path, stage=stage)

    # mass and rigid body properties anchor at the root prim
    if cfg.rigid_props is not None:
        if cfg.mass_props is not None:
            apply_schema_props(
                cfg.mass_props, prim_path, schemas.apply_mass_properties, schemas.define_mass_properties, stage
            )
        apply_schema_props(
            cfg.rigid_props, prim_path, schemas.apply_rigid_body_properties, schemas.define_rigid_body_properties, stage
        )

    return root_prim


def _usd_spawn_lock():
    # Serialize asset download and USD composition across training ranks to avoid cache I/O races.
    if int(os.environ.get("LOCAL_WORLD_SIZE", "1")) > 1:
        return FileLock(os.path.join(tempfile.gettempdir(), "isaaclab_usd_spawn.lock"))
    return nullcontext()


def spawn_from_usd_file(
    prim_path: str,
    usd_path: str,
    cfg: from_files_cfg.FileCfg,
    translation: tuple[float, float, float] | None = None,
    orientation: tuple[float, float, float, float] | None = None,
    **kwargs,
) -> Usd.Prim:
    """Spawn an asset from a USD file and override the settings with the given config.

    In case a prim already exists at the given prim path, then the function does not create a new prim
    or throw an error that the prim already exists. Instead, it just takes the existing prim and overrides
    the settings with the given config.

    Args:
        prim_path: The prim path or pattern to spawn the asset at. If the prim path is a regex pattern,
            then the asset is spawned at all the matching prim paths.
        usd_path: The path to the USD file to spawn the asset from.
        cfg: The configuration instance.
        translation: The translation to apply to the prim w.r.t. its parent prim. Defaults to None, in which
            case the translation specified in the generated USD file is used.
        orientation: The orientation in (x, y, z, w) to apply to the prim w.r.t. its parent prim. Defaults to None,
            in which case the orientation specified in the generated USD file is used.

    Returns:
        The prim of the spawned asset.

    Raises:
        FileNotFoundError: If the USD file does not exist at the given path.
        ValueError: If deformable properties are used with mesh-collision properties.
    """
    # deformable bodies collide through their simulation mesh, which the mesh-collision slot would cook
    deformable_values = (cfg.deformable_props, cfg.volume_deformable_props, cfg.surface_deformable_props)
    if cfg.mesh_collision_props is not None and any(value is not None for value in deformable_values):
        raise ValueError("Deformable bodies collide through their simulation mesh and take no 'mesh_collision_props'.")
    is_usd_file = isinstance(cfg, from_files_cfg.UsdFileCfg)
    variants = cfg.variants if is_usd_file else None
    with _usd_spawn_lock():
        stage = get_current_stage()
        if not stage.GetPrimAtPath(prim_path).IsValid():
            create_prim(
                prim_path,
                usd_path=usd_path,
                variants=variants,
                translation=translation,
                orientation=orientation,
                scale=cfg.scale,
                stage=stage,
            )
        else:
            logger.warning(f"A prim already exists at prim path: '{prim_path}'.")
            if variants:
                select_usd_variants(prim_path, variants, stage=stage)
    _apply_file_properties(prim_path, cfg, stage)
    return stage.GetPrimAtPath(prim_path)


def _apply_file_properties(prim_path: str, cfg: from_files_cfg.FileCfg, stage: Usd.Stage) -> None:
    """Author file spawner overrides on a composed subtree."""
    is_usd_file = isinstance(cfg, from_files_cfg.UsdFileCfg)
    # make instance proxies editable before any override tries to author properties on them
    if cfg.make_uninstanceable:
        make_uninstanceable(prim_path, stage=stage)
    # TODO: Consider a generic asset reorganization mechanism for ill-formed assets in place of this option.
    if is_usd_file and cfg.move_rigid_body_to_root:
        move_rigid_body_to_root(prim_path, stage=stage)

    # author the deformable dict slot first so any collision_props keyed to the created sim mesh
    # (e.g. {"/sim_mesh": [...]}) can match it in _apply_body_schema_properties below
    deformable_slot = resolve_deformable_slot(cfg)
    if deformable_slot is not None:
        kind, mapping = deformable_slot
        writer = (
            schemas.apply_volume_deformable_properties
            if kind == "volume"
            else schemas.apply_surface_deformable_properties
        )
        for pattern, fragments in mapping.items():
            writer(props_expr(prim_path, pattern), fragments, create_if_missing=True, stage=stage)
    # modify rigid body, collision, and mass properties
    _apply_body_schema_properties(prim_path, cfg)
    # modify articulation root, tendon, and joint drive properties
    _apply_articulation_schema_properties(prim_path, cfg)

    # define deformable body properties, or modify if deformable body API is present (PhysX only)
    if cfg.deformable_props is not None:
        prim = stage.GetPrimAtPath(prim_path)
        deformable_type = (
            "surface" if isinstance(cfg.physics_material, SurfaceDeformableBodyMaterialBaseCfg) else "volume"
        )
        if has_deformable_body_api(prim):
            schemas.modify_deformable_body_properties(prim_path, cfg.deformable_props, stage)
        else:
            schemas.define_deformable_body_properties(prim_path, cfg.deformable_props, stage, deformable_type)
        if cfg.mass_props is not None:
            raise ValueError(
                """MassPropertiesCfg are not supported for deformable bodies
                and should be set through deformable_props with mass=<value>."""
            )

    # apply visual material
    if cfg.visual_material is not None:
        if cfg.visual_material_path is None:
            from pxr import Usd, UsdShade  # noqa: PLC0415

            # Author existing surface inputs with or without Kit, before cloning the prototype.
            context = "" if isinstance(cfg.visual_material, PreviewSurfaceCfg) else "mdl"
            for prim in Usd.PrimRange(stage.GetPrimAtPath(prim_path)):
                if prim.IsA(UsdShade.Material) and UsdShade.Material(prim).GetSurfaceOutput(context):
                    shader, _, _ = UsdShade.Material(prim).ComputeSurfaceSource(context)
                    if shader:
                        _author_material_inputs(shader.GetPrim(), cfg.visual_material)
        else:
            material_path = (
                cfg.visual_material_path
                if cfg.visual_material_path.startswith("/")
                else f"{prim_path}/{cfg.visual_material_path}"
            )
            cfg.visual_material.func(material_path, cfg.visual_material)
            bind_visual_material(prim_path, material_path, stage=stage)

    for part_path, material_path in cfg.visual_material_bindings.items():
        from pxr import UsdShade  # noqa: PLC0415

        target_path = f"{prim_path}/{part_path}"
        material_path = (
            material_path if material_path.startswith("/") else f"{prim_path}/{material_path.removeprefix('./')}"
        )
        binding = UsdShade.MaterialBindingAPI.Apply(stage.GetPrimAtPath(target_path))
        relationship = binding.GetDirectBindingRel()
        relationship.SetTargets([material_path])
        UsdShade.MaterialBindingAPI.SetMaterialBindingStrength(relationship, UsdShade.Tokens.strongerThanDescendants)

    # apply physics material
    if isinstance(cfg.physics_material, dict):
        if cfg.physics_material_path.startswith("/"):
            raise ValueError("A physics material mapping requires a relative physics_material_path.")
        for pattern, material in cfg.physics_material.items():
            expression = props_expr(prim_path, pattern)
            targets = find_matching_prims(expression, stage)
            if not targets:
                raise ValueError(f"Physics material expression '{expression}' matched no prims.")
            for matched_prim in targets:
                target = matched_prim.GetPath().pathString
                material_path = f"{target}/{cfg.physics_material_path}"
                spawn_physics_material(material_path, material, stage=stage)
                bind_physics_material(target, material_path, stage=stage)
    elif cfg.physics_material is not None:
        material_path = (
            cfg.physics_material_path
            if cfg.physics_material_path.startswith("/")
            else f"{prim_path}/{cfg.physics_material_path}"
        )
        spawn_physics_material(material_path, cfg.physics_material, stage=stage)
        bind_physics_material(prim_path, material_path, stage=stage)


@clone
def spawn_from_usd_with_compliant_contact_material(
    prim_path: str,
    cfg: from_files_cfg.UsdFileWithCompliantContactCfg,
    translation: tuple[float, float, float] | None = None,
    orientation: tuple[float, float, float, float] | None = None,
    **kwargs,
) -> Usd.Prim:
    """Spawn an asset from a USD file and apply physics material to specified prims.

    This function extends the :meth:`spawn_from_usd` function by allowing application of compliant contact
    physics materials to specified prims within the spawned asset. This is useful for configuring
    contact behavior of specific parts within the asset.

    Args:
        prim_path: The prim path or pattern to spawn the asset at. If the prim path is a regex pattern,
            then the asset is spawned at all the matching prim paths.
        cfg: The configuration instance containing the USD file path and physics material settings.
        translation: The translation to apply to the prim w.r.t. its parent prim. Defaults to None, in which
            case the translation specified in the USD file is used.
        orientation: The orientation in (x, y, z, w) to apply to the prim w.r.t. its parent prim. Defaults to None,
            in which case the orientation specified in the USD file is used.

    Returns:
        The prim of the spawned asset with the physics material applied to the specified prims.

    Raises:
        FileNotFoundError: If the USD file does not exist at the given path.
    """
    prim = spawn_from_usd_file(prim_path, cfg.usd_path, cfg, translation, orientation)
    stiff = cfg.compliant_contact_stiffness
    damp = cfg.compliant_contact_damping
    if cfg.physics_material_prim_path is None:
        logger.warning("No physics material prim path specified. Skipping physics material application.")
        return prim

    if isinstance(cfg.physics_material_prim_path, str):
        prim_paths = [cfg.physics_material_prim_path]
    else:
        prim_paths = cfg.physics_material_prim_path

    if stiff is not None or damp is not None:
        from isaaclab_ov.sim.spawners.materials import PhysxRigidBodyMaterialCfg  # noqa: PLC0415

        material_kwargs = {}
        if stiff is not None:
            material_kwargs["compliant_contact_stiffness"] = stiff
        if damp is not None:
            material_kwargs["compliant_contact_damping"] = damp
        material_cfg = PhysxRigidBodyMaterialCfg(**material_kwargs)

        for path in prim_paths:
            if not path.startswith("/"):
                rigid_body_prim_path = f"{prim_path}/{path}"
            else:
                rigid_body_prim_path = path

            material_path = f"{rigid_body_prim_path}/compliant_material"
            material_cfg.func(material_path, material_cfg)

            bind_physics_material(
                rigid_body_prim_path,
                material_path,
            )
            logger.info(
                f"Applied physics material to prim: {rigid_body_prim_path} with compliance stiffness: {stiff} and"
                f" compliance damping: {damp}."
            )

    return prim


def _find_assembly_mount(root: str, mount: str, stage: Usd.Stage, excluded: tuple[Sdf.Path, ...] = ()) -> str:
    """Resolve a mount expression to one prim outside the excluded subtrees."""
    expression = props_expr(root, mount)
    matches = [
        prim.GetPath()
        for prim in find_matching_prims(expression, stage)
        if not any(prim.GetPath().HasPrefix(part) for part in excluded)
    ]
    if len(matches) != 1:
        paths = ", ".join(path.pathString for path in matches) or "none"
        raise RuntimeError(f"Expected one assembly mount for '{expression}', found {len(matches)}: {paths}.")
    return matches[0].pathString


@clone
def spawn_assembly(
    prim_path: str,
    cfg: from_files_cfg.AssemblyCfg,
    translation: tuple[float, float, float] | None = None,
    orientation: tuple[float, float, float, float] | None = None,
    **kwargs,
) -> Usd.Prim:
    """Spawn the configured base and its parts, weld them, and apply assembly overrides."""
    from pxr import Gf, Sdf, Usd, UsdPhysics  # noqa: PLC0415

    # TODO: Remove this temporary copy once Isaac Sim ships its Robot Assembler without Kit, and import that instead.
    from .robot_assembler import RobotAssembler  # noqa: PLC0415

    if cfg.base.physics_material is not None:
        raise ValueError("Set AssemblyCfg.physics_material instead of base.physics_material.")
    if cfg.scale is not None:
        raise ValueError("AssemblyCfg.scale is not supported.")
    for index, (name, part) in enumerate(cfg.parts.items()):
        if not Sdf.Path.IsValidIdentifier(name):
            raise ValueError(f"Invalid assembly part name '{name}'.")
        if part.parent is not None and part.parent not in list(cfg.parts)[:index]:
            raise ValueError(f"Parent '{part.parent}' of assembly part '{name}' must be a part listed before it.")

    prim = cfg.base.func(prim_path, cfg.base, translation, orientation, **kwargs)
    stage = prim.GetStage()
    assembler = RobotAssembler(stage)
    part_paths = {name: Sdf.Path(prim_path).AppendChild(name) for name in cfg.parts}
    excluded = tuple(part_paths.values())
    weld_paths = set()
    for name, part in cfg.parts.items():
        parent_path = prim_path if part.parent is None else part_paths[part.parent].pathString
        part_path = part_paths[name].pathString
        parent_only = excluded if part.parent is None else ()
        parent_mount = _find_assembly_mount(parent_path, part.parent_mount, stage, parent_only)
        part.asset.func(part_path, part.asset)
        mount = _find_assembly_mount(part_path, part.mount, stage)
        x, y, z, w = part.rot
        offset = Gf.Matrix4d().SetTransform(Gf.Rotation(Gf.Quatd(w, x, y, z)), Gf.Vec3d(*part.pos))
        welded = assembler.assemble(prim_path, parent_mount, part_path, mount, offset=offset)
        weld_paths.add(welded.fixed_joint.GetPath())
        if part.mask_collisions:
            # pair bodies, not the part root: Newton drops a filtered pair whose end is not a body or collider
            part_bodies = get_all_matching_child_prims(
                part_path, lambda p: p.HasAPI(UsdPhysics.RigidBodyAPI), stage=stage
            )
            for body in get_all_matching_child_prims(
                parent_path,
                lambda p: p.HasAPI(UsdPhysics.RigidBodyAPI)
                and not any(p.GetPath().HasPrefix(child) for child in parent_only),
                stage=stage,
            ):
                for part_body in part_bodies:
                    assembler.mask_collisions(body.GetPath().pathString, part_body.GetPath().pathString)

    names = {}
    for child in Usd.PrimRange(prim, Usd.TraverseInstanceProxies()):
        path = child.GetPath()
        if path in weld_paths:
            continue
        if child.HasAPI(UsdPhysics.RigidBodyAPI) or child.IsA(UsdPhysics.Joint):
            name = child.GetName()
            if name in names:
                raise ValueError(f"Duplicate body or joint '{name}' in assembly: {names[name]} and {path}.")
            names[name] = path
    _apply_file_properties(prim_path, cfg, stage)
    return prim
