# Copyright (c) 2022-2027, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

from collections.abc import Callable
from dataclasses import MISSING
from typing import TYPE_CHECKING

from isaaclab.utils import configclass
from isaaclab.utils.assets import ISAACLAB_NUCLEUS_DIR

from ... import converters, schemas
from .. import materials
from ..spawner_cfg import DeformableObjectSpawnerCfg, RigidObjectSpawnerCfg, SpawnerCfg

if TYPE_CHECKING:
    import numpy as np
    import trimesh

_DEFAULT_GROUND_PLANE_USD = (
    f"{ISAACLAB_NUCLEUS_DIR}/Environments/Grid/default_ground_plane_checker_v1/default_ground_plane.usda"
)
_PhysicsMaterial = (
    materials.PhysicsMaterialCfg
    | materials.RigidBodyMaterialFragment
    | materials.DeformableMaterialFragment
    | list[materials.RigidBodyMaterialFragment | materials.DeformableMaterialFragment]
)
_DEFAULT_GROUND_PLANE_TILE_SIZE = 2.0


@configclass
class FileCfg(RigidObjectSpawnerCfg, DeformableObjectSpawnerCfg):
    """Configuration parameters for spawning an asset from a file.

    This class is a base class for spawning assets from files. It includes the common parameters
    for spawning assets from files, such as the path to the file and the function to use for spawning
    the asset.

    Note:
        By default, all properties are set to None. This means that no properties will be added or modified
        to the prim outside of the properties available by default when spawning the prim.

        If they are set to a value, then the properties are modified on the spawned prim in a nested manner.
        This is done by calling the respective function with the specified properties.
    """

    scale: tuple[float, float, float] | None = None
    """Scale of the asset. Defaults to None, in which case the scale is not modified."""

    make_uninstanceable: bool = False
    """Whether to disable USD instancing below the spawned prim before applying overrides. Defaults to False.

    Descendants of an instanceable prim are instance proxies, which cannot be edited. Enable this option
    when a recursive override, such as :attr:`collision_props`, :attr:`physics_material` or authored
    :attr:`visual_material` inputs, has to author properties on those descendants, for example on the mesh
    colliders that the URDF and MJCF importers author inside instances. Disabling instancing makes them
    editable at the cost of stage memory, so leave this option disabled unless an override requires it.

    Please check the :meth:`~isaaclab.sim.utils.make_uninstanceable` function for more information.
    """

    articulation_props: (
        dict[str, list[schemas.ArticulationRootFragment]]
        | schemas.ArticulationRootFragment
        | list[schemas.ArticulationRootFragment]
        | schemas.ArticulationRootBaseCfg
        | None
    ) = None
    """Properties to apply to the articulation root.

    Accepts either a mapping from target pattern to a list of
    :class:`~isaaclab.sim.schemas.ArticulationRootFragment` fragments
    (e.g. ``{"/.*": [PhysxArticulationCfg(...), NewtonArticulationCfg(...)]}``) or a single legacy
    cfg (e.g. :class:`~isaaclab.sim.schemas.ArticulationRootBaseCfg`). On the fragment path each
    fragment writes its own namespace.

    Keys are regular-expression suffixes appended to the spawn prim, so a key carries its own leading ``/`` when it
    targets descendants (``""`` the anchor itself, ``"/[^/]+"`` its direct children, ``"/.*"`` everything beneath it).
    Entries apply in insertion order, so on overlapping targets later entries override earlier ones per attribute. As
    a shorthand for the common case, a bare fragment or a list of fragments is read as ``{"": [...]}``, i.e. the
    anchor prim itself.
    """

    articulation_props_create_if_missing: bool = False
    """Whether the articulation writer may apply ``UsdPhysics.ArticulationRootAPI`` when no matched
    prim carries it. Defaults to False. The flag applies to every entry of the
    :attr:`articulation_props` mapping.

    Creation applies to every matched prim lacking the API; when enabling this, narrow the
    pattern -- typically a bare fragment, which anchors the spawn prim itself. Only consumed when
    :attr:`articulation_props` is given as fragments.
    """

    fix_root_link: bool | None = None
    """Whether to fix the root link of the articulation. Defaults to None.

    This is a non-USD, spawner-level behaviour flag consumed by
    :func:`~isaaclab.sim.schemas.apply_articulation_root_properties` on the fragment/topology path,
    including when :attr:`articulation_props` is ``None`` or an empty mapping. When the mapping has
    several entries, the flag is honored on the first entry only, since the root topology must not
    be re-fixed per entry. It is handled independently of whether any schema properties are
    supplied:

    * If set to None, the root link is not modified.
    * If the articulation already has a fixed root link, this flag enables or disables the fixed joint.
    * If the articulation does not have a fixed root link, this flag creates a fixed joint between the
      world frame and the root link (named "FixedJoint" under the articulation prim).

    When :attr:`articulation_props` is given as a legacy cfg, set
    :attr:`~isaaclab.sim.schemas.ArticulationRootBaseCfg.fix_root_link` on that cfg instead.
    """

    fixed_tendons_props: (
        dict[str, list[schemas.FixedTendonFragment]]
        | schemas.FixedTendonFragment
        | list[schemas.FixedTendonFragment]
        | schemas.FixedTendonPropertiesCfg
        | None
    ) = None
    """Properties to apply to the fixed tendons (if any).

    Accepts either a mapping from target pattern to a list of
    :class:`~isaaclab.sim.schemas.FixedTendonFragment` fragments or the legacy
    :class:`~isaaclab_ov.sim.schemas.PhysxFixedTendonPropertiesCfg`.

    Keys are regular-expression suffixes appended to the spawn prim, so a key carries its own leading ``/`` when it
    targets descendants (``""`` the anchor itself, ``"/[^/]+"`` its direct children, ``"/.*"`` everything beneath it).
    Entries apply in insertion order, so on overlapping targets later entries override earlier ones per attribute. As
    a shorthand for the common case, a bare fragment or a list of fragments is read as ``{"": [...]}``, i.e. the
    anchor prim itself.
    """

    spatial_tendons_props: (
        dict[str, list[schemas.SpatialTendonFragment]]
        | schemas.SpatialTendonFragment
        | list[schemas.SpatialTendonFragment]
        | schemas.SpatialTendonPropertiesCfg
        | None
    ) = None
    """Properties to apply to the spatial tendons (if any).

    Accepts either a mapping from target pattern to a list of
    :class:`~isaaclab.sim.schemas.SpatialTendonFragment` fragments or the legacy
    :class:`~isaaclab_ov.sim.schemas.PhysxSpatialTendonPropertiesCfg`.

    Keys are regular-expression suffixes appended to the spawn prim, so a key carries its own leading ``/`` when it
    targets descendants (``""`` the anchor itself, ``"/[^/]+"`` its direct children, ``"/.*"`` everything beneath it).
    Entries apply in insertion order, so on overlapping targets later entries override earlier ones per attribute. As
    a shorthand for the common case, a bare fragment or a list of fragments is read as ``{"": [...]}``, i.e. the
    anchor prim itself.
    """

    joint_drive_props: (
        dict[str, list[schemas.JointDriveFragment]]
        | schemas.JointDriveFragment
        | list[schemas.JointDriveFragment]
        | schemas.JointDriveBaseCfg
        | None
    ) = None
    """Properties to apply to a joint.

    Accepts either a mapping from target pattern to a list of
    :class:`~isaaclab.sim.schemas.JointDriveFragment` fragments
    (e.g. ``{"/.*": [UsdPhysicsDriveCfg(...), PhysxJointCfg(...)]}``) or a single legacy cfg
    (e.g. :class:`~isaaclab.sim.schemas.JointDriveBaseCfg`). On the fragment path,
    ``UsdPhysics.DriveAPI`` is applied (presence-gated) only when a
    :class:`~isaaclab.sim.schemas.UsdPhysicsDriveCfg` fragment is present, and each fragment writes
    its own namespace.

    Keys are regular-expression suffixes appended to the spawn prim, so a key carries its own leading ``/`` when it
    targets descendants (``""`` the anchor itself, ``"/[^/]+"`` its direct children, ``"/.*"`` everything beneath it).
    Entries apply in insertion order, so on overlapping targets later entries override earlier ones per attribute. As
    a shorthand for the common case, a bare fragment or a list of fragments is read as ``{"": [...]}``, i.e. the
    anchor prim itself.

    .. note::
        The joint drive properties set the USD attributes of all the joint drives in the asset.
        We recommend using this attribute sparingly and only when necessary. Instead, please use the
        :attr:`~isaaclab.assets.ArticulationCfg.actuators` parameter to set the joint drive properties
        for specific joints in an articulation.
    """

    joint_drive_props_create_if_missing: bool = False
    """Whether the joint-drive writer may apply the defining USD drive API to matched joint prims
    that lack it. Defaults to False. The flag applies to every entry of the
    :attr:`joint_drive_props` mapping.

    Only consumed when :attr:`joint_drive_props` is given as fragments. This is independent of
    :attr:`ensure_drives_exist`, which instead patches zero-gain drives with a minimal stiffness.
    """

    ensure_drives_exist: bool = False
    """Whether to ensure every joint drive is active when authoring :attr:`joint_drive_props`.

    When True, any joint drive whose authored stiffness *and* damping are both zero is given a
    minimal stiffness (``1e-3``) so that backends (e.g. Newton) create proper actuators for it.
    This is a spawner-level behavior flag (not a USD attribute and not a fragment field). It is
    only consumed when :attr:`joint_drive_props` is given as fragments, and applies to every entry
    of the mapping; legacy :class:`~isaaclab.sim.schemas.JointDriveBaseCfg` cfgs carry their own
    ``ensure_drives_exist`` field.
    """

    visual_material_path: str | None = "material"
    """Path to the visual material to use for the prim. Defaults to "material".

    Relative paths are resolved below the spawned prim. None applies non-None inputs from
    :attr:`visual_material` to connected surface shaders with or without Kit, preserving textures and
    bindings. Preview configs use the universal surface output; MDL configs use the MDL output.
    The config must match the authored shader. Enable :attr:`make_uninstanceable` for
    materials inside instances. Named paths create and bind a replacement material with or without Kit.
    Ignored when :attr:`visual_material` is None.
    """

    visual_material: materials.VisualMaterialCfg | None = None
    """Visual material to create and bind, or inputs to apply to the asset's authored shaders.

    Note:
        If None, materials are unchanged. Set :attr:`visual_material_path` to None to update
        existing shader inputs without replacing materials. Config fields set to None are not applied.
    """

    visual_material_bindings: dict[str, str] = {}
    """Visual material bindings for selected asset-relative prims.

    Keys name prims below the spawned asset. Relative values name materials below that asset,
    so native clone backends remap their bindings with each clone. Absolute values name global
    materials shared by every clone.
    """

    physics_material_path: str = "material"
    """Path to the physics material to use for the prim. Defaults to "material".

    If the path is relative, then it will be relative to the prim's path.
    This parameter is ignored if `physics_material` is None.
    """

    physics_material: _PhysicsMaterial | None = None
    """Physics material properties.

    Accepts either a legacy material cfg, a single
    :class:`~isaaclab.sim.spawners.materials.RigidBodyMaterialFragment` or
    :class:`~isaaclab.sim.spawners.materials.DeformableMaterialFragment`, or a list of such
    single-namespace fragments (rigid and deformable fragments may be mixed in one list).

    Note:
        If None, then no custom physics material will be added.
    """


@configclass
class UsdFileCfg(FileCfg):
    """USD file to spawn asset from.

    USD files are imported directly into the scene. However, given their complexity, there are various different
    operations that can be performed on them. For example, selecting variants, applying materials, or modifying
    existing properties.

    To prevent the explosion of configuration parameters, the available operations are limited to the most common
    ones. These include:

    - **Selecting variants**: This is done by specifying the :attr:`variants` parameter.
    - **Creating and applying materials**: This is done by specifying the :attr:`visual_material` parameter.
    - **Modifying existing properties**: This is done by specifying the respective properties in the configuration
      class. For instance, to modify the scale of the imported prim, set the :attr:`scale` parameter.

    Isaac Lab stages use meters and kilograms. A file declaring other units through ``metersPerUnit`` or
    ``kilogramsPerUnit`` is converted when referenced, preserving its physical size and standard USD physics values.
    The :attr:`scale` applies on top of unit conversion, for intentional resizing. See
    :func:`~isaaclab.sim.utils.prims.add_usd_reference` for what is converted.

    See :meth:`spawn_from_usd` for more information.

    .. note::
        The configuration parameters include various properties. If not `None`, these properties
        are modified on the spawned prim in a nested manner.

        If they are set to a value, then the properties are modified on the spawned prim in a nested manner.
        This is done by calling the respective function with the specified properties.
    """

    func: Callable | str = "{DIR}.from_files:spawn_from_usd"

    usd_path: str = MISSING
    """Path to the USD file to spawn asset from."""

    physics_material: _PhysicsMaterial | dict[str, _PhysicsMaterial] | None = None
    """Physics material for the asset, or a mapping from prim path expressions to materials.

    Each mapping key is a regex suffix appended to the asset's prim path, as in spawner
    property mappings. The resulting expression must match at least one whole prim path.
    The material binds to each match and its eligible descendants. With a mapping,
    :attr:`physics_material_path` must be relative and names the material below each target.
    Enable :attr:`make_uninstanceable` to write bindings on instance proxies.
    """

    variants: object | dict[str, str] | None = None
    """Variants to select from in the input USD file. Defaults to None, in which case no variants are applied.

    This can either be a configclass object, in which case each attribute is used as a variant set name and
    its specified value, or a dictionary mapping between the two. Please check the
    :meth:`~isaaclab.sim.utils.select_usd_variants` function for more information.
    """

    move_rigid_body_to_root: bool = False
    """Whether to move the file's single rigid body onto the spawned prim. Defaults to False.

    Enable this option when the file nests its rigid body at a file-specific path and is spawned
    with other files through :class:`~isaaclab.sim.spawners.wrappers.MultiAssetSpawnerCfg`, which
    needs every file to hold its body at the same path. The move happens before the rigid-body,
    mass, and collision overrides are applied.

    Please check the :func:`~isaaclab.sim.utils.move_rigid_body_to_root` function for more information.
    """


@configclass
class UrdfFileCfg(FileCfg, converters.UrdfConverterCfg):
    """URDF file to spawn asset from.

    It uses the :class:`UrdfConverter` class to create a USD file from URDF and spawns the imported
    USD file. Similar to the :class:`UsdFileCfg`, the generated USD file can be modified by specifying
    the respective properties in the configuration class.

    See :meth:`spawn_from_urdf` for more information.

    .. note::
        The configuration parameters include various properties. If not `None`, these properties
        are modified on the spawned prim in a nested manner.

        If they are set to a value, then the properties are modified on the spawned prim in a nested manner.
        This is done by calling the respective function with the specified properties.

    """

    func: Callable | str = "{DIR}.from_files:spawn_from_urdf"


@configclass
class MjcfFileCfg(FileCfg, converters.MjcfConverterCfg):
    """MJCF file to spawn asset from.

    It uses the :class:`MjcfConverter` class to create a USD file from MJCF and spawns the imported
    USD file. Similar to the :class:`UsdFileCfg`, the generated USD file can be modified by specifying
    the respective properties in the configuration class.

    See :meth:`spawn_from_mjcf` for more information.

    .. note::
        The configuration parameters include various properties. If not `None`, these properties
        are modified on the spawned prim in a nested manner.

        If they are set to a value, then the properties are modified on the spawned prim in a nested manner.
        This is done by calling the respective function with the specified properties.

    """

    func: Callable | str = "{DIR}.from_files:spawn_from_mjcf"


"""
Spawning ground plane.
"""


@configclass
class UsdFileWithCompliantContactCfg(UsdFileCfg):
    """Configuration for spawning a USD asset with compliant contact physics material.

    This class extends :class:`UsdFileCfg` to support applying compliant contact properties
    (stiffness and damping) to specific prims in the spawned asset. It uses the
    :meth:`spawn_from_usd_with_compliant_contact_material` function to perform the spawning and
    material application.
    """

    func: Callable | str = "{DIR}.from_files:spawn_from_usd_with_compliant_contact_material"

    compliant_contact_stiffness: float | None = None
    """Stiffness of the compliant contact. Defaults to None.

    This parameter is the same as
    :attr:`~isaaclab.sim.spawners.materials.RigidBodyMaterialCfg.compliant_contact_stiffness`.
    """

    compliant_contact_damping: float | None = None
    """Damping of the compliant contact. Defaults to None.

    This parameter is the same as
    :attr:`isaaclab.sim.spawners.materials.RigidBodyMaterialCfg.compliant_contact_damping`.
    """

    physics_material_prim_path: str | list[str] | None = None
    """Path to the prim or prims to apply the physics material to. Defaults to None, in which case the
    physics material is not applied.

    If the path is relative, then it will be relative to the prim's path.
    If None, then the physics material will not be applied.
    """


@configclass
class PartCfg:
    """An asset welded to the base or another part."""

    asset: FileCfg = MISSING
    """The part's file and its own configuration."""

    parent: str | None = None
    """Name of the parent part, listed before this part. None selects the base."""

    parent_mount: str = MISSING
    """Spawner-style regex suffix of the parent unit's prim path. Must match exactly one whole prim path."""

    mount: str = "/.*/mount"
    """Spawner-style regex suffix of this part's prim path. Must match exactly one whole prim path."""

    pos: tuple[float, float, float] = (0.0, 0.0, 0.0)
    """Additional translation [m] in the parent mount frame."""

    rot: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0)
    """Additional quaternion rotation (x, y, z, w) in the parent mount frame."""

    mask_collisions: bool = False
    """Whether to filter collisions between this part and its parent."""


@configclass
class AssemblyCfg(FileCfg):
    """A base and named parts welded into one articulation.

    Each unit chooses its own variants and applies its own properties at spawn time. Assembly
    properties are applied after welding, and take precedence throughout the assembled robot.
    Set a base-only property on :attr:`base` or use a scoped override on the assembly.
    Set robot-wide physics materials on :class:`AssemblyCfg`.
    """

    func: Callable | str = "{DIR}.from_files:spawn_assembly"

    base: FileCfg = MISSING
    """Root asset, spawned at the assembly's prim path."""

    parts: dict[str, PartCfg] = {}
    """Parts keyed by their prim names immediately below the assembly root."""

    physics_material: _PhysicsMaterial | dict[str, _PhysicsMaterial] | None = None
    """Physics material for the assembly. Mapping keys follow :attr:`UsdFileCfg.physics_material`."""


@configclass
class GroundPlaneCfg(SpawnerCfg):
    """Create a ground plane prim.

    This uses Isaac Lab's metric checker ground plane with NVIDIA-green landmarks by default.
    """

    func: Callable | str = "{DIR}.from_files:spawn_ground_plane"

    usd_path: str = _DEFAULT_GROUND_PLANE_USD
    """Path to the USD file to spawn asset from. Defaults to Isaac Lab's ground plane on Nucleus."""

    color: tuple[float, float, float] | None = None
    """The color tint of the ground plane. Defaults to None.

    If None, the authored material colors remain unchanged. An explicit value multiplicatively
    tints the diffuse texture without changing its authored roughness.
    """

    size: tuple[float, float] = (100.0, 100.0)
    """The size of the ground plane. Defaults to 100 m x 100 m."""

    physics_material: (
        materials.RigidBodyMaterialBaseCfg
        | materials.RigidBodyMaterialFragment
        | list[materials.RigidBodyMaterialFragment]
    ) = materials.RigidBodyMaterialBaseCfg()
    """Physics material properties. Defaults to the default rigid body material.

    The ground plane only spawns a collision plane, so this only accepts rigid-body materials: a
    legacy :class:`~isaaclab.sim.spawners.materials.RigidBodyMaterialBaseCfg`, a single
    :class:`~isaaclab.sim.spawners.materials.RigidBodyMaterialFragment`, or a list of such
    single-namespace fragments.
    """


@configclass
class MeshFileCfg(RigidObjectSpawnerCfg):
    """Spawn a mesh from a mesh file or from in-memory triangle data.

    A mesh file path (e.g. ``.obj``, ``.stl``, or ``.ply``) is converted to USD with
    :class:`~isaaclab.sim.converters.MeshConverter` and referenced. In-memory meshes are authored
    directly as a USD mesh prim at ``{prim_path}/mesh``.

    The mesh is visual-only by default. Set :attr:`collision_props` to enable collision and
    :attr:`mesh_collision_props` to choose the collision approximation, e.g. triangle mesh for
    terrain or convex hull for dynamic objects.
    """

    @configclass
    class TriangleMeshCfg:
        """Triangle mesh data to author directly as a USD mesh prim."""

        vertices: np.ndarray | list[tuple[float, float, float]] = MISSING
        """Mesh vertices [m], shape ``(num_vertices, 3)``."""

        faces: np.ndarray | list[tuple[int, int, int]] = MISSING
        """Triangle vertex indices, shape ``(num_faces, 3)``."""

        vertex_colors: np.ndarray | list[tuple[float, ...]] | None = None
        """RGB or RGBA vertex colors in ``[0, 1]`` or ``[0, 255]``, shape ``(num_vertices, 3 or 4)``.

        Defaults to None, in which case no vertex colors are authored.
        """

    @configclass
    class TrimeshObjectCfg:
        """In-memory :class:`trimesh.Trimesh` to author directly as a USD mesh prim.

        Its vertex colors, if any, are authored as display colors.
        """

        mesh: trimesh.Trimesh = MISSING
        """The triangle mesh."""

    func: Callable | str = "{DIR}.from_files:spawn_from_mesh"

    mesh: str | TriangleMeshCfg | TrimeshObjectCfg = MISSING
    """Mesh source to spawn: a mesh file path, :class:`TriangleMeshCfg`, or :class:`TrimeshObjectCfg`."""

    scale: tuple[float, float, float] | None = None
    """Scale of the mesh root prim. Defaults to None, in which case the scale is not modified."""

    mesh_collision_props: (
        schemas.MeshCollisionBaseCfg | schemas.MeshCollisionFragment | list[schemas.MeshCollisionFragment] | None
    ) = None
    """Mesh collision approximation to apply to the mesh prim. Defaults to None.

    Only used when :attr:`collision_props` is set. Accepts the same values as
    :attr:`~isaaclab.sim.converters.MeshConverterCfg.mesh_collision_props`; unlike the other spawners,
    the target-pattern mapping form is not accepted: the properties anchor at each mesh prim, which is a leaf
    collider, so the bare form already reaches every collider a mapping could match.
    """

    visual_material_path: str = "visualMaterial"
    """Path to the visual material to use for the mesh. Defaults to "visualMaterial".

    If the path is relative, then it will be relative to the prim's path.
    """

    visual_material: materials.VisualMaterialCfg | None = None
    """Visual material properties. Defaults to None, in which case no visual material is added."""

    physics_material_path: str = "physicsMaterial"
    """Path to the physics material to use for the mesh. Defaults to "physicsMaterial".

    If the path is relative, then it will be relative to the prim's path.
    """

    physics_material: (
        materials.PhysicsMaterialCfg
        | materials.RigidBodyMaterialFragment
        | list[materials.RigidBodyMaterialFragment]
        | None
    ) = None
    """Physics material properties. Defaults to None, in which case no physics material is added.

    Accepts a legacy material cfg, a single
    :class:`~isaaclab.sim.spawners.materials.RigidBodyMaterialFragment`, or a list of such fragments.
    """
