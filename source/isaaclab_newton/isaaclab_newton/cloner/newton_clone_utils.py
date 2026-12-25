# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import warp as wp
from newton import GeoType, JointType, Mesh, ModelBuilder, ShapeFlags

from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

from isaaclab.cloner import ClonePlan
from isaaclab.cloner import path as clone_path
from isaaclab.scene_data.deformable_discovery import DeformableStageEntry
from isaaclab.sim.utils.newton_model_utils import replace_newton_builder_shape_colors, resolve_display_color
from isaaclab.utils.string import to_camel_case

from isaaclab_newton.renderers.visual_material import import_builder_visual_material_paths
from isaaclab_newton.sim.spawners.materials import (
    NewtonDeformableBodyMaterialCfg,
    NewtonSurfaceDeformableBodyMaterialCfg,
)


def add_deformable_from_usd(
    builder: ModelBuilder, stage: Usd.Stage, geometry: DeformableStageEntry, color: tuple[float, float, float] | None
) -> None:
    """Add a discovered deformable's geometry, Newton material, and native element ranges.

    Args:
        builder: Source builder that receives the complete deformable prototype.
        stage: Stage containing the authored geometry and bound physics material.
        geometry: Deformable prototype discovered beneath an imported source.
        color: sRGB display color of the deformable, or ``None`` for Newton's default.

    Note:
        Replace this importer with native ``add_usd`` when Isaac Lab's authored schemas and
        Newton material attributes have parity (newton-physics/newton#3036 and #3038).
        The native USD importer landed in #3192; that alone does not establish material parity.
    """
    prim = stage.GetPrimAtPath(geometry.root_path)
    material = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial(materialPurpose="physics")[0].GetPrim()
    if not material:
        raise ValueError(f"Deformable {geometry.root_path!r} requires a bound Newton physics material.")
    if geometry.deformable_type == "volume":
        add_mesh = builder.add_soft_mesh
        defaults = NewtonDeformableBodyMaterialCfg()
        names = ("density", "particle_radius", "k_mu", "k_lambda", "k_damp")
    else:
        add_mesh = builder.add_cloth_mesh
        defaults = NewtonSurfaceDeformableBodyMaterialCfg()
        names = ("density", "particle_radius", "tri_ke", "tri_ka", "tri_kd", "edge_ke", "edge_kd")
    material_kwargs = {}
    for name in names:
        attr = material.GetAttribute(f"newton:{to_camel_case(name, to='cC')}")
        material_kwargs[name] = attr.Get() if attr.IsValid() else getattr(defaults, name)

    add_mesh(
        vertices=geometry.vertices,
        indices=geometry.indices,
        pos=wp.vec3(*geometry.init_pos),
        rot=wp.quat(*geometry.init_rot),
        scale=1.0,
        vel=wp.vec3(),
        label=geometry.root_path,
        color=color,
        **material_kwargs,
    )


def add_visual_deformables_to_sources(
    builders: dict[str, ModelBuilder], stage: Usd.Stage, entries: Sequence[DeformableStageEntry]
) -> None:
    """Add each visual deformable to every imported source containing its USD subtree."""
    for entry in entries:
        color = resolve_display_color(stage, entry.vis_mesh_path)
        for path in reversed(Sdf.Path(entry.root_path).GetPrefixes()):
            builder = builders.get(str(path))
            if builder is None:
                continue
            pose = dict(pos=wp.vec3(*entry.init_pos), rot=wp.quat(*entry.init_rot), scale=1.0, vel=wp.vec3())
            surface = entry.deformable_type == "surface" or entry.vis_mesh_path != entry.sim_mesh_path
            if surface:
                add_mesh = builder.add_cloth_mesh
                mesh = dict(vertices=entry.vis_vertices, indices=entry.vis_indices, density=1.0)
                mesh.update(tri_ke=1e4, tri_ka=1e4, tri_kd=1.5e-6, edge_ke=5.0, edge_kd=1e-2, particle_radius=0.008)
            else:
                add_mesh = builder.add_soft_mesh
                mesh = dict(vertices=entry.vertices, indices=entry.indices, density=1000.0)
                mesh.update(k_mu=1e5, k_lambda=1e5, k_damp=0.0)
            add_mesh(label=entry.vis_mesh_path, color=color, **mesh, **pose)


def _rigid_transform_without_scale(matrix: Gf.Matrix4d) -> wp.transform:
    """Translation and rotation of a USD matrix, with scale and shear removed."""
    transform = Gf.Transform(matrix)
    rotation = transform.GetRotation().GetQuat()
    imaginary = rotation.GetImaginary()
    return wp.transform(
        wp.vec3(*transform.GetTranslation()),
        wp.quat(imaginary[0], imaginary[1], imaginary[2], rotation.GetReal()),
    )


def refit_bounding_cube_shapes(builder: ModelBuilder, stage: Usd.Stage, import_result: dict[str, Any] | None) -> None:
    """Refit ``boundingCube`` boxes that are larger than the mesh bounds along the mesh axes.

    The pinned Newton revision fits ``physics:approximation = "boundingCube"`` around the principal
    axes of inertia. When those axes are ambiguous, as for a cube with three equal moments of
    inertia, the box comes out tilted and larger than the mesh. Such a box is replaced by the
    axis-aligned bounds of the scaled mesh, placed with the mesh pose relative to its body.
    Boxes that are already no larger than those bounds, such as a tight oriented box, are kept.

    Args:
        builder: Builder populated by :meth:`newton.ModelBuilder.add_usd`.
        stage: Stage that was imported.
        import_result: Import result returned by :meth:`newton.ModelBuilder.add_usd`, or ``None``.
    """
    if not import_result:
        return
    path_shape_scale = import_result.get("path_shape_scale", {})
    xform_cache: UsdGeom.XformCache | None = None
    for path, index in import_result.get("path_shape_map", {}).items():
        if builder.shape_type[index] != GeoType.BOX or path not in path_shape_scale:
            continue
        prim = stage.GetPrimAtPath(path)
        if not prim or not prim.IsA(UsdGeom.Mesh):
            continue
        approximation = prim.GetAttribute("physics:approximation")
        if not approximation or str(approximation.Get()).lower() != "boundingcube":
            continue
        points = UsdGeom.Mesh(prim).GetPointsAttr().Get()
        if points is None or len(points) == 0:
            continue
        vertices = np.asarray(points, dtype=np.float64).reshape(-1, 3) * np.asarray(
            path_shape_scale[path], dtype=np.float64
        )
        lower, upper = vertices.min(axis=0), vertices.max(axis=0)
        half_extents = (upper - lower) * 0.5
        fitted = np.asarray(builder.shape_scale[index], dtype=np.float64)
        if np.prod(fitted) <= np.prod(half_extents) * (1.0 + 1.0e-4):
            continue

        if xform_cache is None:
            xform_cache = UsdGeom.XformCache()
        mesh_to_frame = xform_cache.GetLocalToWorldTransform(prim)
        body = builder.shape_body[index]
        if body >= 0:
            body_prim = stage.GetPrimAtPath(builder.body_label[body])
            if body_prim and body_prim.IsValid():
                if body_prim.GetPath() == prim.GetPath():
                    mesh_to_frame = Gf.Matrix4d(1.0)
                else:
                    # Invert the body pose without its scale, so a scaled body still scales the mesh offset.
                    body_to_world = xform_cache.GetLocalToWorldTransform(body_prim)
                    body_transform = Gf.Transform(body_to_world)
                    body_pose = Gf.Matrix4d(1.0)
                    body_pose.SetTransform(body_transform.GetRotation(), body_transform.GetTranslation())
                    mesh_to_frame = mesh_to_frame * body_pose.GetInverse()
        frame = _rigid_transform_without_scale(mesh_to_frame)
        if body < 0:
            # Static shapes are stored in world space, rotated from the stage up axis to the builder up axis.
            stage_up = wp.vec3(
                *{"X": (1.0, 0.0, 0.0), "Y": (0.0, 1.0, 0.0), "Z": (0.0, 0.0, 1.0)}[
                    str(UsdGeom.GetStageUpAxis(stage)).upper()
                ]
            )
            builder_up = wp.vec3(*np.asarray(builder.up_vector, dtype=np.float64))
            frame = wp.transform(wp.vec3(), wp.quat_between_vectors(stage_up, builder_up)) * frame
        center = wp.transform(wp.vec3(*((lower + upper) * 0.5)), wp.quat_identity())
        builder.shape_transform[index] = frame * center
        builder.shape_scale[index] = wp.vec3(*half_extents)


def build_source_builders(
    stage: Usd.Stage,
    sources: Sequence[str],
    create_builder: Callable[[], ModelBuilder],
    schema_resolvers: Sequence[Any],
    *,
    ignore_paths: Sequence[str] | None = None,
    load_visual_shapes: bool = True,
    skip_mesh_approximation: bool = False,
    import_results_out: dict[str, dict[str, Any]] | None = None,
    sdf_mesh_reduction: float | None = None,
) -> dict[str, ModelBuilder]:
    """Build one Newton builder for each clone source prim path.

    By default, Newton's importer applies each shape's authored
    ``physics:approximation``. Render-only callers can bypass collision mesh
    approximation with ``skip_mesh_approximation``.

    Args:
        stage: USD stage containing the source prims.
        sources: Source prim paths to build a builder for.
        create_builder: Factory returning a fresh :class:`ModelBuilder`.
        schema_resolvers: Schema resolvers forwarded to Newton's USD importer.
        ignore_paths: Prim paths skipped during import.
        load_visual_shapes: Whether to import visual-only geometry. Importing it costs
            USD parse time and memory that only pays off when the shapes are rendered
            or ray cast.
        skip_mesh_approximation: Whether to skip collision mesh approximation during import.
        sdf_mesh_reduction: Optional target fraction of triangles removed from SDF collision meshes.
            Visual geometry and body inertia are retained; reduction precedes replication and SDF cooking.
        import_results_out: Optional caller-owned output mapping populated in place with each
            source's USD import result.
    """
    builders = {}
    collision_meshes = {}
    sources = tuple(dict.fromkeys(sources))
    for source in sources:
        builder = create_builder()
        import_result = builder.add_usd(
            stage,
            root_path=source,
            load_visual_shapes=load_visual_shapes,
            hide_collision_shapes=True,
            skip_mesh_approximation=skip_mesh_approximation,
            schema_resolvers=schema_resolvers,
            ignore_paths=ignore_paths or (),
            return_deformable_results=True,
            allow_unsafe_torch_checkpoints=True,
        )
        if sdf_mesh_reduction is not None and not skip_mesh_approximation:
            sdf_shapes = [
                i
                for i, flags in enumerate(builder.shape_flags)
                if flags & ShapeFlags.COLLIDE_SHAPES
                and (
                    builder.shape_sdf_max_resolution[i] is not None
                    or builder.shape_sdf_target_voxel_size[i] is not None
                )
            ]
            if sdf_shapes:
                builder.approximate_meshes(
                    method="quadratic",
                    shape_indices=sdf_shapes,
                    target_reduction=sdf_mesh_reduction,
                    keep_visual_shapes=load_visual_shapes,
                    raise_on_failure=True,
                )
        if not skip_mesh_approximation:
            refit_bounding_cube_shapes(builder, stage, import_result)
        replace_newton_builder_shape_colors(builder, stage)
        if load_visual_shapes:
            # Newton groups all static shapes under body -1. Use imported visual paths to
            # keep an unrelated static visual from hiding a procedural primitive collider.
            shapes = import_result["path_shape_map"]
            static_shapes = {path: index for path, index in shapes.items() if builder.shape_body[index] == -1}
            visual_ancestors = set()
            for path, index in static_shapes.items():
                flags = builder.shape_flags[index]
                if flags & ShapeFlags.VISIBLE and not flags & ShapeFlags.COLLIDE_SHAPES:
                    visual_ancestors.update(Sdf.Path(path).GetPrefixes())
            for path, index in static_shapes.items():
                flags = builder.shape_flags[index]
                if flags & ShapeFlags.VISIBLE or not flags & ShapeFlags.COLLIDE_SHAPES:
                    continue
                prim = stage.GetPrimAtPath(path)
                if prim.IsA(UsdGeom.Mesh):
                    continue
                owner, ancestor = prim.GetParent(), prim.GetParent()
                while ancestor and not ancestor.IsPseudoRoot():
                    if ancestor.HasAPI(UsdPhysics.RigidBodyAPI):
                        owner = ancestor
                        break
                    ancestor = ancestor.GetParent()
                if owner.GetPath() in visual_ancestors:
                    continue
                imageable = UsdGeom.Imageable(prim)
                visible = imageable.ComputeVisibility() != UsdGeom.Tokens.invisible
                if visible and imageable.ComputePurpose() in (UsdGeom.Tokens.default_, UsdGeom.Tokens.proxy):
                    builder.shape_flags[index] |= ShapeFlags.VISIBLE
            import_builder_visual_material_paths(builder, stage)
        # Native deferred SDF caching keys by Mesh identity. Reuse identical collision-only sources
        # across slots so their textures are cooked once; visual meshes and prebuilt SDFs stay independent.
        for index, mesh in enumerate(builder.shape_source):
            if (
                isinstance(mesh, Mesh)
                and mesh.sdf is None
                and not mesh.enable_surface_velocity
                and builder.shape_flags[index] & ShapeFlags.COLLIDE_SHAPES
                and not builder.shape_flags[index] & ShapeFlags.VISIBLE
                and (
                    builder.shape_sdf_max_resolution[index] is not None
                    or builder.shape_sdf_target_voxel_size[index] is not None
                )
            ):
                key = (hash(mesh), mesh.maxhullvert)
                builder.shape_source[index] = collision_meshes.setdefault(key, mesh)
        _name_root_joints_after_their_body(builder)
        builders[source] = builder
        if import_results_out is not None:
            import_results_out[source] = import_result
    return builders


def _name_root_joints_after_their_body(builder: ModelBuilder) -> None:
    """Name importer-generated free root joints after their child bodies, in place."""
    for index, label in enumerate(builder.joint_label):
        if not isinstance(label, str) or not label.startswith("joint_") or not label[6:].isdigit():
            continue
        if builder.joint_type[index] != JointType.FREE or builder.joint_parent[index] != -1:
            continue
        body_label = builder.body_label[builder.joint_child[index]]
        if isinstance(body_label, str) and body_label.startswith("/"):
            builder.joint_label[index] = f"{body_label}_free_joint"


def _quat_rotate(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Rotate vectors ``v`` by xyzw quaternions ``q``, broadcast over the leading axes."""
    axis, angle_w = q[..., :3], q[..., 3:4]
    t = 2.0 * np.cross(axis, v)
    return (v + angle_w * t + np.cross(axis, t)).astype(np.float32)


def _rotate_builder_particles(
    builder: ModelBuilder, source: ModelBuilder, particle_start: int, tet_start: int, xform: np.ndarray
) -> None:
    """Apply particle and rest-frame rotations omitted by Newton's builder composition."""
    # Remove when the pinned Newton fixes newton-physics/newton#4115, including tet rest frames.
    if source.particle_count == 0 or np.array_equal(xform[3:], (0.0, 0.0, 0.0, 1.0)):
        return
    particle_slice = slice(particle_start, particle_start + source.particle_count)
    builder.particle_q[particle_slice] = (
        _quat_rotate(xform[3:], np.asarray(source.particle_q, dtype=np.float32)) + xform[:3]
    ).tolist()
    builder.particle_qd[particle_slice] = _quat_rotate(
        xform[3:], np.asarray(source.particle_qd, dtype=np.float32)
    ).tolist()
    if source.tet_count:
        # Dm^-1 rotates on the right: (R Dm)^-1 = Dm^-1 R^T.
        poses = np.asarray(source.tet_poses, dtype=np.float32).reshape(-1, 3, 3)
        builder.tet_poses[tet_start : tet_start + source.tet_count] = _quat_rotate(xform[3:], poses).tolist()


def _label_groups(builder: ModelBuilder) -> dict[str, list]:
    """Return every entity-label container owned by a Newton builder."""
    groups = {
        name: value for name, value in vars(builder).items() if name.endswith("_label") and isinstance(value, list)
    }
    for frequency in builder.custom_frequencies.values():
        if frequency.label_attribute is not None:
            groups[frequency.label_attribute] = builder.custom_attributes[frequency.label_attribute].values
    groups["mujoco:equality_constraint_label"] = builder.custom_attributes["mujoco:equality_constraint_label"].values
    return groups


def _add_asset_builder(
    builder: ModelBuilder,
    asset: ModelBuilder,
    source: str,
    destination: str,
    prefix: str,
    reference_paths: Sequence[tuple[str, str]],
    xform: np.ndarray,
) -> None:
    """Copy one asset into a world prototype without mutating the imported source paths."""
    offsets, tet_start = ModelBuilder._builder_merge_counts(builder), builder.tet_count
    builder.add_builder(asset, xform=xform)
    # Name only the appended copy. The imported asset keeps its labels and references;
    # native replication later adds world prefixes to this composed builder.
    labels, copied_labels = _label_groups(asset), _label_groups(builder)
    target = destination[len(prefix) :]
    for name, values in labels.items():
        copied = copied_labels[name]
        for index, label in enumerate(values, len(copied) - len(values)):
            if not isinstance(label, str) or not label.startswith("/"):
                continue
            suffix = clone_path.relative_to(label, source)
            if suffix is None and label.startswith(source + "_"):
                suffix = label[len(source) :]
            if suffix is None or not target + suffix:
                raise ValueError(f"Newton label {label!r} cannot be cloned from {source!r} to {destination!r}.")
            copied[index] = (target + suffix).lstrip("/") if prefix else target + suffix
    destinations = dict(reference_paths)
    destinations[source] = destination
    roots = sorted(destinations, key=len, reverse=True)
    attrs = asset.custom_attributes
    world_frequencies = {attr.frequency for attr in attrs.values() if attr.references == "world"}
    for name, attr in attrs.items():
        if attr.dtype is not str or any(attr.values is values for values in labels.values()):
            continue
        if attr.frequency not in world_frequencies and name != "isaaclab:visual_material_path":
            continue
        copied = builder.custom_attributes[name].values
        if isinstance(attr.values, dict):
            offset, items = offsets[attr.frequency.name.lower()], attr.values.items()
        else:
            offset, items = len(copied) - len(attr.values), enumerate(attr.values)
        for index, value in items:
            if isinstance(value, str):
                for root in roots:
                    if (suffix := clone_path.relative_to(value, root)) is not None:
                        copied[offset + index] = destinations[root].rstrip("/") + suffix or "/"
                        break
    _rotate_builder_particles(builder, asset, offsets["particle"], tet_start, xform)


def replicate_builder_mapping(
    builder: ModelBuilder,
    plan: ClonePlan,
    positions: np.ndarray,
    quaternions: np.ndarray,
    source_builders: dict[str, ModelBuilder],
    *,
    source_inverse: dict[str, np.ndarray],
    env_ids: np.ndarray,
    source_site_indices: dict[int, dict[str, list[int]]] | None = None,
    per_world_builder_hooks: Sequence[Callable[[ModelBuilder, int, np.ndarray, np.ndarray], None]] = (),
    source_builder_added: Callable[[str, str, int, int], None] | None = None,
) -> tuple[dict[str, list[list[int]]], list[wp.transform]]:
    """Compose sources using their authored inverse frames, then place each world from the plan."""
    topology, env_template = plan.topology, plan.env_template
    layout = topology.world_prototype_layout
    source_site_indices = source_site_indices or {}
    num_worlds = len(layout)
    xforms_np = np.concatenate((positions, quaternions), axis=1).astype(np.float32, copy=False)
    world_xforms = [wp.transform(*xform) for xform in xforms_np]
    initial_sites = source_site_indices.get(id(builder), {})
    local_site_map = {label: [indices.copy() for _ in range(num_worlds)] for label, indices in initial_sites.items()}
    sources = clone_path.get_asset_prototype_paths(plan)
    templates, starts = clone_path.get_world_prototype_asset_templates(plan)
    world_builders = {}
    for prototype_id in (-1, *np.unique(layout)):
        start, end = starts[prototype_id + 1 : prototype_id + 3]
        reference_paths = [(sources[topology.world_prototypes[index]], templates[index]) for index in range(start, end)]
        available = [(source, template) for source, template in reference_paths if source in source_builders]
        # Newton source validation ensures a nested declaration belongs to its parent's subtree.
        parents = clone_path.get_parent_indices([target for _, target in available])
        components = [reference for reference, parent in zip(available, parents, strict=True) if parent == -1]
        prototype = builder if prototype_id == -1 else ModelBuilder(up_axis=builder.up_axis)
        sites, asset_offsets = {}, []
        for source, destination in components:
            asset = source_builders[source]
            asset_offsets.append((prototype.shape_count, prototype.particle_count))
            for label, indices in source_site_indices.get(id(asset), {}).items():
                sites.setdefault(label, []).extend(prototype.shape_count + index for index in indices)
            prefix = "" if prototype_id == -1 else env_template
            xform = np.asarray(wp.transform(), dtype=np.float32) if prototype_id == -1 else source_inverse[source]
            _add_asset_builder(prototype, asset, source, destination, prefix, reference_paths, xform)
        if prototype_id == -1:
            for label, indices in sites.items():
                local_site_map[label] = np.tile(indices, (num_worlds, 1)).tolist()
            if source_builder_added is not None:
                for (source, destination), offsets in zip(components, asset_offsets, strict=True):
                    source_builder_added(source, destination, *offsets)
            continue
        world_builders[prototype_id] = prototype, sites, components, asset_offsets

    # Preserve destination order, batching each contiguous run of an identical world prototype.
    boundaries = np.r_[0, np.flatnonzero(np.diff(layout)) + 1, num_worlds]
    for start, stop in zip(boundaries[:-1], boundaries[1:], strict=True):
        if start == stop:
            continue
        prototype, sites, components, asset_offsets = world_builders[layout[start]]
        base_shape, base_particle, base_tet = builder.shape_count, builder.particle_count, builder.tet_count
        shape_offsets = base_shape + np.arange(stop - start) * prototype.shape_count
        particle_bases = base_particle + np.arange(stop - start) * prototype.particle_count
        if per_world_builder_hooks:
            for world in range(start, stop):
                shape_offsets[world - start] = builder.shape_count
                particle_bases[world - start] = builder.particle_count
                tet_start = builder.tet_count
                builder.begin_world()
                builder.add_builder(prototype, xform=xforms_np[world], label_prefix=env_template.format(env_ids[world]))
                offset = particle_bases[world - start]
                _rotate_builder_particles(builder, prototype, offset, tet_start, xforms_np[world])
                labels = _label_groups(builder)
                label_starts = {name: len(values) for name, values in labels.items()}
                for hook in per_world_builder_hooks:
                    hook(builder, world, positions[world].copy(), quaternions[world].copy())
                for name, values in labels.items():
                    for index in range(label_starts[name], len(values)):
                        for source, destination in components:
                            values[index] = clone_path.rebase(values[index], source, destination.format(env_ids[world]))
                builder.end_world()
        else:
            prefixes = [env_template.format(env_ids[world]) for world in range(start, stop)]
            builder.replicate(prototype, int(stop - start), xforms=xforms_np[start:stop], label_prefixes=prefixes)
            if prototype.particle_count:
                for world in np.flatnonzero(np.any(xforms_np[start:stop, 3:] != (0.0, 0.0, 0.0, 1.0), axis=1)):
                    tet_start = base_tet + world * prototype.tet_count
                    _rotate_builder_particles(
                        builder, prototype, particle_bases[world], tet_start, xforms_np[start + world]
                    )
        for label, indices in sites.items():
            per_world = local_site_map.setdefault(label, [[] for _ in range(num_worlds)])
            per_world[start:stop] = (shape_offsets[:, None] + np.asarray(indices)).tolist()
        if source_builder_added is not None:
            for (source, destination), (shape, particle) in zip(components, asset_offsets, strict=True):
                for index, world in enumerate(range(start, stop)):
                    target = destination.format(env_ids[world])
                    offsets = int(shape_offsets[index]) + shape, int(particle_bases[index]) + particle
                    source_builder_added(source, target, *offsets)
    # Resolve remaining world-slot placeholders using each native element's owning world.
    worlds_by_frequency = {
        attr.frequency: attr.values for attr in builder.custom_attributes.values() if attr.references == "world"
    }
    for attr in builder.custom_attributes.values():
        worlds = (
            builder.shape_world
            if attr.namespace == "isaaclab" and attr.name == "visual_material_path"
            else worlds_by_frequency.get(attr.frequency)
        )
        if attr.dtype is str and worlds is not None:
            for index in attr.values if isinstance(attr.values, dict) else range(len(attr.values)):
                value = attr.values[index]
                if isinstance(value, str) and "{}" in value and worlds[index] is not None:
                    attr.values[index] = value.format(env_ids[worlds[index]])
    return local_site_map, world_xforms
