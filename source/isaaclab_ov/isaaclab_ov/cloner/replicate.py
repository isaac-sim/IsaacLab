# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""OV clone-context dispatch and native replication operations."""

from __future__ import annotations

import logging
from collections.abc import Iterable, Sequence
from functools import cache, partial
from typing import TYPE_CHECKING

import numpy as np

from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics

from isaaclab import cloner
from isaaclab.sim.utils.queries import resolve_prim_path_mapping

from isaaclab_ov._clone import CloneRecipe
from isaaclab_ov.renderers import ovrtx_launch
from isaaclab_ov.renderers.ovrtx_renderer_cfg import OVRTXBackendCfg, OVRTXRendererCfg
from isaaclab_ov.stage import OvstageBackend, OvstageBackendCfg
from isaaclab_ov.stage import ovstage_replicate as ovstage_replicate

if TYPE_CHECKING:
    import ovrtx

    from isaaclab.cloner import ClonePlan
    from isaaclab.physics.collision_filter import CollisionFilter
    from isaaclab.sim import SimulationContext

    from isaaclab_ov.renderers.ovrtx_backend import OVRTXBackend


logger = logging.getLogger(__name__)


def _clone_recipes(
    stage: Usd.Stage,
    copies: Iterable[tuple[tuple[str, str], np.ndarray]],
    env_ids: np.ndarray,
    positions: np.ndarray | None,
    quaternions: np.ndarray | None,
) -> list[CloneRecipe]:
    """Build OvPhysX clone recipes from the selected native instance groups."""
    if positions is not None and positions.shape != (len(env_ids), 3):
        raise ValueError(f"positions must have shape [num_envs, 3], got {list(positions.shape)}.")
    if quaternions is not None and quaternions.shape != (len(env_ids), 4):
        raise ValueError(f"quaternions must have shape [num_envs, 4], got {list(quaternions.shape)}.")

    grouped = {}
    for pair, columns in copies:
        if len(columns) and columns[0] != -1:
            grouped.setdefault(pair, []).append(columns)
    copies = [(pair, np.unique(np.concatenate(columns))) for pair, columns in grouped.items()]

    # OVPhysX's native metatype omits effective D6 axes and tendon layout. Check only variant sources.
    variants, layouts = {}, {}
    for source, template in grouped:
        variants.setdefault(template, []).append(source)
    for sources in variants.values():
        if len(sources) < 2:
            continue
        for source in sources:
            if source not in layouts:
                root = stage.GetPrimAtPath(source)
                if not root:
                    raise ValueError(f"OvPhysX clone source prim is not valid on the stage: {source}")
                layout = layouts[source] = {}
                for prim in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
                    relative = str(prim.GetPath().MakeRelativePath(root.GetPath()))
                    if prim.GetTypeName() == "PhysicsJoint" and UsdPhysics.Joint(prim).GetJointEnabledAttr().Get():
                        # Native articulations always lock translation, regardless of authored limits.
                        axes = []
                        for axis in ("rotX", "rotY", "rotZ"):
                            limit = UsdPhysics.LimitAPI(prim, axis)
                            if not limit or limit.GetLowAttr().Get() <= limit.GetHighAttr().Get():
                                axes.append(axis)
                        layout[relative, "rotation axes"] = tuple(axes)
                    for schema in prim.GetPrimTypeInfo().GetAppliedAPISchemas():
                        if schema.startswith(("PhysxTendonAxisRootAPI:", "PhysxTendonAttachmentRootAPI:")):
                            layout[relative, schema] = None
            if layouts[source] != layouts[sources[0]]:
                raise ValueError(
                    f"OvPhysX variants {sources[0]!r} and {source!r} have incompatible rotation axes or tendon layouts."
                )

    xform_cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    recipes = []
    for (source, template), columns in copies:
        prefix, _, suffix = template.partition("{}")
        env_template = prefix + "{}" + suffix.split("/", 1)[0]
        matched = cloner.path.match(source, env_template)
        self_env_id = int(matched.instance) if matched is not None and matched.instance.isdigit() else None

        source_prim = stage.GetPrimAtPath(source)
        if not source_prim.IsValid():
            raise ValueError(f"OvPhysX clone source prim is not valid on the stage: {source}")
        source_world = xform_cache.GetLocalToWorldTransform(source_prim).RemoveScaleShear()
        if self_env_id is None:
            source_anchor_world = Gf.Matrix4d(1.0)
        else:
            source_anchor_path = env_template.format(self_env_id)
            source_anchor = stage.GetPrimAtPath(source_anchor_path)
            if not source_anchor.IsValid():
                raise ValueError(f"OvPhysX clone source anchor prim is not valid on the stage: {source_anchor_path}")
            source_anchor_world = xform_cache.GetLocalToWorldTransform(source_anchor).RemoveScaleShear()
        source_relative = source_world * source_anchor_world.GetInverse()

        targets, target_transforms, target_env_ids = [], [], []
        for env_id, column in zip(env_ids[columns], columns, strict=True):
            env_id = int(env_id)
            destination = template.format(env_id)
            targets.append(destination)
            target_env_ids.append(env_id)
            target_env_world = Gf.Matrix4d(1.0)
            if positions is not None:
                target_env_world.SetTranslateOnly(Gf.Vec3d(*map(float, positions[column])))
            if quaternions is not None:
                q = quaternions[column]
                target_env_world.SetRotateOnly(Gf.Quatd(float(q[3]), Gf.Vec3d(*map(float, q[:3]))))
            pose = (source_relative * target_env_world).RemoveScaleShear()
            rotation = pose.ExtractRotationQuat()
            target_transforms.append((*pose.ExtractTranslation(), *rotation.GetImaginary(), rotation.GetReal()))
        recipes.append((source, targets, target_transforms, target_env_ids, self_env_id))
    return recipes


class OvPhysxReplicateContext(cloner.ReplicateContext):
    """Apply one clone plan to an OvPhysX simulation."""

    def replicate(self, plan: ClonePlan, asset_prototype_ids: tuple[int, ...]) -> None:
        """Publish clone operations from this context's source declarations.

        Args:
            plan: Replication layout shared by every clone backend.
            asset_prototype_ids: Asset definitions routed to OVPhysX.

        Raises:
            ValueError: If positions are malformed, a source or source anchor is invalid, or variants
                for one destination differ in effective rotation axes or tendon layout.
        """
        sources = cloner.path.get_asset_prototype_paths(plan)
        templates, starts, world_ids, world_starts = cloner.path.get_world_prototype_asset_templates(
            plan, include_world_indices=True
        )
        copies = []
        for group in np.flatnonzero(np.diff(world_starts[1:])) + 1:
            targets = world_ids[world_starts[group] : world_starts[group + 1]]
            for index in range(*starts[group : group + 2]):
                if (asset := plan.topology.world_prototypes[index]) in asset_prototype_ids:
                    copies.append(((sources[asset], templates[index]), targets))
        env_ids = np.arange(len(plan.topology.world_prototype_layout))
        recipes = _clone_recipes(self._sim.stage, copies, env_ids, plan.positions, None)
        self._sim.backend_manager._clone_recipes.extend(recipes)


class OvrtxReplicateContext(cloner.ReplicateContext):
    """Prepare routed copies for OVRTX engines that own their scene internally."""

    replicate_priority = 100

    @staticmethod
    def prepare(sim: SimulationContext, routing: dict[type[cloner.ReplicateContext], set[int]]) -> None:
        """Choose OVRTX's clone route, then delegate resource acquisition to the OVRTX renderer.

        The route is chosen without importing renderer implementations. Each renderer acquires its configured
        stage and native engine before replication begins.

        Args:
            sim: Simulation that owns the configured consumers and native resources.
            routing: Asset routes to merge when physics and rendering share one stage.
        """
        renderers = sim.get_backends(OVRTXRendererCfg)
        if not renderers:
            return
        if engine := next((r.backend for r in renderers if r.backend is not None), None):
            cfg = engine.cfg
            startup = ovrtx_launch.EngineOptions(
                cfg.minimal_only, cfg.use_ovstage, cfg.use_ovstage and cfg.scene_key is None, cfg.read_gpu_transforms
            )
        else:
            startup = ovrtx_launch.options.get() or ovrtx_launch.engine_options(
                minimal_only=False, ovphysx=sim.backend_manager.clone_context_type is OvPhysxReplicateContext
            )
        share_ovstage = startup.share_ovstage
        if share_ovstage and sim.backend_manager.backend is not None and sim.backend_manager.backend.owns_scene:
            raise RuntimeError("Configure OVRTX cameras before the first OVPhysX reset to share its OVStage.")
        if startup.use_ovstage:
            if share_ovstage:
                # Keep the physics route so the existing planner builds native clone recipes.
                routing.setdefault(OvstageReplicateContext, set()).update(routing.get(OvPhysxReplicateContext, ()))
            routing.setdefault(OvstageReplicateContext, set()).update(routing.pop(OvrtxReplicateContext, ()))
            sim.clone_contexts.pop(OvrtxReplicateContext, None)

        for renderer in renderers:
            if renderer.backend is None:
                renderer.prepare_native_resources(startup)

    def replicate(self, plan: ClonePlan, asset_prototype_ids: tuple[int, ...]) -> None:
        """Publish routed copies, environment paths and positions to native OVRTX scene owners.

        Engines borrowing an OVStage receive their copies through that stage's context.

        Args:
            plan: Replication layout shared by every clone backend.
            asset_prototype_ids: Asset definitions routed to native OVRTX scenes.
        """
        backends = [backend for backend in self._sim.get_backends(OVRTXBackendCfg) if not backend.cfg.use_ovstage]
        _prepare_scene_copies(self._sim.stage, plan, asset_prototype_ids, backends)


class OvstageReplicateContext(cloner.ReplicateContext):
    """Prepare routed copies for simulation-owned stages, independently of their consumers."""

    replicate_priority = 100

    def replicate(self, plan: ClonePlan, asset_prototype_ids: tuple[int, ...]) -> None:
        """Publish routed copies, environment paths and positions to simulation-owned stages.

        Args:
            plan: Replication layout shared by every clone backend.
            asset_prototype_ids: Asset definitions routed to OVStage resources.
        """
        _prepare_scene_copies(self._sim.stage, plan, asset_prototype_ids, self._sim.get_backends(OvstageBackendCfg))


def _light_partitions(
    stage: Usd.Stage, partitions: dict[Sdf.Path, str], copies: Sequence[tuple[str, Sequence[str]]]
) -> dict[str, str]:
    """Project environment-owned lights onto the same destinations as their source subtrees."""
    roots: dict[Sdf.Path, list[Sdf.Path]] = {path: [] for path in partitions}
    for source, destinations in copies:
        roots.setdefault(Sdf.Path(source), []).extend(map(Sdf.Path, destinations))

    assignments: dict[str, str] = {}
    has_instance_proxy = False
    # A prototype nested in an environment contributes destinations but needs no second traversal.
    for root in Sdf.Path.RemoveDescendentPaths(list(roots)):
        source = stage.GetPrimAtPath(root)
        if not source:
            continue
        for prim in Usd.PrimRange(source, Usd.TraverseInstanceProxies()):
            if not prim.HasAPI(UsdLux.LightAPI):
                continue
            path = prim.GetPath()
            targets = [path]
            for prefix in path.GetPrefixes():
                targets.extend(path.ReplacePrefix(prefix, dest) for dest in roots.get(prefix, ()))
            for target in targets:
                token = next((partitions[p] for p in target.GetPrefixes() if p in partitions), None)
                if token is None:
                    continue
                if prim.IsInstanceProxy():
                    has_instance_proxy = True
                else:
                    assignments[str(target)] = token

    if has_instance_proxy:
        logger.warning(
            "Lights inside USD instances cannot be assigned to environment scene partitions and may affect other"
            " environments."
        )
    return assignments


def _prepare_scene_copies(
    stage: Usd.Stage,
    plan: ClonePlan,
    asset_prototype_ids: tuple[int, ...],
    backends: Sequence[OVRTXBackend | OvstageBackend],
) -> None:
    """Store prepared subtree copies on their owners; consumers never reinterpret the clone plan."""
    if not backends:
        return
    sources = cloner.path.get_asset_prototype_paths(plan)
    templates, starts, world_ids, world_starts = cloner.path.get_world_prototype_asset_templates(
        plan, include_world_indices=True
    )
    assets = plan.topology.world_prototypes
    copies = {}
    for group in np.flatnonzero(np.diff(world_starts)):
        targets = world_ids[world_starts[group] : world_starts[group + 1]]
        members = [index for index in range(*starts[group : group + 2]) if assets[index] in asset_prototype_ids]
        destinations = [templates[index] for index in members]
        for index, parent in zip(members, cloner.path.get_parent_indices(destinations), strict=True):
            source, template = sources[assets[index]], templates[index]
            if parent != -1:
                ancestor = members[parent]
                suffix = cloner.path.relative_to(template, templates[ancestor])
                if source == sources[assets[ancestor]] + suffix:
                    continue
            for _, source_path, destination in resolve_prim_path_mapping(source, template, stage):
                copies.setdefault((source_path, destination), []).extend(
                    destination.format(int(world)) for world in targets
                )
    # Native clones cannot overwrite existing prims. Keep self-only sources for export,
    # but omit self-copies and children already carried by the same parent copy.
    native_copies = [
        (source, [target for target in copies[source, template] if target != source])
        for source, template in sorted(copies, key=lambda copy: copy[1].count("/"))
    ]
    env_paths = [plan.env_template.format(world) for world in range(len(plan.topology.world_prototype_layout))]
    cloned_paths = {target for _, targets in native_copies for target in targets}
    population_env_paths = [path for path in env_paths if path not in cloned_paths]
    partitions = {Sdf.Path(path): f"env_{i}" for i, path in enumerate(env_paths)}
    lights = _light_partitions(stage, partitions, native_copies)
    writes = (
        (env_paths, "primvars:omni:scenePartition", list(partitions.values())),
        (list(lights), "omni:scenePartition", list(lights.values())),
    )
    for backend in backends:
        backend.clone_partitions = writes
        backend.population_env_paths = population_env_paths
        backend.clone_copies = native_copies
        backend.clone_env_paths = env_paths
        backend.clone_positions = plan.positions


def ovrtx_replicate(
    renderer: ovrtx.Renderer,
    copies: Sequence[tuple[str, Sequence[str]]],
    env_paths: Sequence[str],
    positions: np.ndarray | None = None,
    *,
    partitions: Sequence[tuple[list[str], str, list[str]]] = (),
) -> None:
    """Apply prepared subtree copies and environment placement to a native OVRTX scene.

    Args:
        renderer: Native renderer holding the source prims.
        copies: Source paths paired with destination paths, ordered with parents before children.
            Sources with no destinations are retained prototypes; self-copies must be excluded.
        env_paths: Environment-root paths in placement order.
        positions: Optional environment positions [m], shape ``[len(env_paths), 3]``.
        partitions: Environment and light paths, partition attributes and tokens in clone order.
    """
    from ovrtx import PrimMode, Semantic  # noqa: PLC0415

    for source, targets in copies:
        if targets:
            renderer.clone_usd(source, targets)
    if positions is not None and env_paths:
        xforms = np.tile(np.eye(4, dtype=np.float64), (len(env_paths), 1, 1))
        xforms[:, 3, :3] = positions
        renderer.write_attribute(
            env_paths, "omni:xform", xforms, semantic=Semantic.XFORM_MAT4x4, prim_mode=PrimMode.MUST_EXIST
        )
    for paths, attribute, tokens in partitions:
        if paths:
            renderer.write_attribute(
                paths, attribute, tokens, semantic=Semantic.TOKEN_STRING, prim_mode=PrimMode.CREATE_NEW
            )


def ovphysx_replicate(
    stage: Usd.Stage,
    sources: Sequence[str],
    destinations: Sequence[str],
    env_ids: np.ndarray,
    mapping: np.ndarray,
    positions: np.ndarray | None = None,
    quaternions: np.ndarray | None = None,
) -> None:
    """Publish OvPhysX clone recipes from one raw source-to-environment mapping.

    Args:
        stage: USD stage containing the source prims.
        sources: Source prim paths, one per mapping row.
        destinations: Destination templates containing ``"{}"``, one per mapping row.
        env_ids: Integer environment identifiers, shape ``[num_envs]``.
        mapping: Boolean source-to-environment selection, shape ``[len(sources), num_envs]``.
        positions: Optional environment positions [m], shape ``[num_envs, 3]``.
        quaternions: Optional environment orientations in xyzw order, shape ``[num_envs, 4]``.

    Raises:
        RuntimeError: If ``stage`` belongs to no open simulation.
        ValueError: If source/destination lengths or mapping/transform shapes are inconsistent,
            or an active source or source anchor is invalid.
    """
    if len(sources) != len(destinations):
        raise ValueError(f"Expected one destination per source, got {len(sources)} and {len(destinations)}.")
    if mapping.shape != (len(sources), len(env_ids)):
        raise ValueError(
            f"mapping must have shape [num_sources, num_envs], got {list(mapping.shape)} for "
            f"{len(sources)} sources and {len(env_ids)} environments."
        )
    pairs = zip(sources, destinations, strict=True)
    copies = ((pair, np.flatnonzero(mapping[index])) for index, pair in enumerate(pairs))
    recipes = _clone_recipes(stage, copies, env_ids, positions, quaternions)
    from isaaclab.sim import SimulationContext

    sim = SimulationContext.from_stage(stage)
    if sim is None:
        raise RuntimeError("OvPhysX replication requires the stage of an open SimulationContext.")
    sim.backend_manager._clone_recipes.extend(recipes)


def _convert_legacy_joint_properties(layer: Sdf.Layer) -> None:
    """Translate authored joint properties, including flattened instance prototypes, in place.

    Call only on the temporary export layer. Both namespaces store angular velocity
    in degrees per second and armature in mass times length squared. Existing Newton
    opinions and per-axis PhysX opinions retain precedence. The legacy friction coefficient
    has no effort equivalent and is left for OVPhysX to ignore, as Newton does; articulations
    write friction efforts from their actuator configuration.
    """
    paths = []
    layer.Traverse(Sdf.Path.absoluteRootPath, paths.append)
    for path in paths:
        prim = layer.GetPrimAtPath(path)
        if prim is None or prim.typeName == "PhysicsFixedJoint":
            continue
        for old_name, new_name, default in (
            ("physxJoint:maxJointVelocity", "newton:velocityLimit", float("inf")),
            ("physxJoint:armature", "newton:armature", 0.0),
        ):
            old = prim.attributes.get(old_name)
            if old is None:
                continue
            modern = prim.attributes.get(new_name)
            if modern is not None and (modern.HasDefaultValue() or layer.ListTimeSamplesForPath(modern.path)):
                continue
            if layer.ListTimeSamplesForPath(old.path):
                raise ValueError(f"OVPhysX cannot preserve time-sampled {old_name} on {path}; migrate to {new_name}.")
            if not old.HasDefaultValue() or old.default == Sdf.ValueBlock():
                continue
            if prim.typeName not in (
                "PhysicsRevoluteJoint",
                "PhysicsPrismaticJoint",
                "PhysicsSphericalJoint",
                "PhysicsJoint",
            ):
                if old.default != default:
                    raise ValueError(f"OVPhysX cannot preserve {old_name} on {prim.typeName} at {path}.")
                continue
            schemas = list(prim.GetInfo("apiSchemas").GetAppliedItems()) if prim.HasInfo("apiSchemas") else []
            if "NewtonJointAPI" not in schemas:
                prim.SetInfo("apiSchemas", Sdf.TokenListOp.CreateExplicit([*schemas, "NewtonJointAPI"]))
            attribute = modern or Sdf.AttributeSpec(prim, new_name, old.typeName)
            attribute.default = old.default


def _classify_physics(stage: Usd.Stage, source: str) -> tuple[bool, bool]:
    """Return (has_physics, has_bodies_or_colliders) with one traversal of a source subtree."""
    root = stage.GetPrimAtPath(source)
    if not root:
        return False, False
    has_physics = False
    for prim in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
        if prim.HasAPI(UsdPhysics.RigidBodyAPI) or prim.HasAPI(UsdPhysics.CollisionAPI):
            return True, True
        if not has_physics:
            # Typed schemas, API schemas and authored properties also carry physics.
            has_physics = (
                prim.IsA(UsdPhysics.Joint)
                or prim.GetTypeName().startswith(("Physics", "Physx", "OmniPhysics", "Newton"))
                or any(
                    schema.startswith(("Physics", "Physx", "OmniPhysics", "Newton"))
                    for schema in prim.GetPrimTypeInfo().GetAppliedAPISchemas()
                )
                or any(
                    prop.GetName().startswith(("physics:", "physx", "omniphysics:", "newton:"))
                    for prop in prim.GetAuthoredProperties()
                )
            )
    return has_physics, False


def _serialize_stage(
    stage: Usd.Stage,
    recipes: Sequence[CloneRecipe],
    full_stage: bool,
    plan: ClonePlan | None = None,
    *,
    filter_render_only: bool = False,
    preserve_physics_ancestors: bool = False,
    physics_scene_path: str | None = None,
    collision_filter: CollisionFilter | None = None,
    compile_collision_filter: bool = False,
) -> tuple[str, list[CloneRecipe]]:
    """Export complete original worlds once and compile copies from those originals.

    Parsed bodies have native environment ID zero. An original-bearing world must therefore
    import all its assets together; its copies inherit one collision group and environment ID.
    CPU and features without native cloning import every declared world instead.

    When ``preserve_physics_ancestors`` is enabled, retain empty ancestors with authored
    physics properties even when no API schema is applied.

    Physics-only roots without bodies or colliders cannot use native replication. Route them
    through USD replication so their destinations exist at attachment; standalone joint cloning is unsafe.

    ``filter_render_only`` omits render-only recipes when sharing a stage. Physics classification
    is cached per source for this export only, including original-world selection and native validation.

    Given ``physics_scene_path``, the export groups only the worlds it imports, or with ``compile_collision_filter``
    compiles ``collision_filter`` into the full stage.
    """

    physics_content = cache(partial(_classify_physics, stage))
    if filter_render_only:
        recipes = [recipe for recipe in recipes if physics_content(recipe[0])[0]]

    # Group worlds by their declared asset memberships, not by completed-stage discovery.
    sources = tuple(Sdf.Path(source) for source, _, _, _, _ in recipes)
    memberships = {}
    originals = {world for _, _, _, _, world in recipes if world is not None}
    if plan is not None and not full_stage:
        # USD-only physics keeps native ID zero. Coverage requires the same copy in each destination world.
        asset_sources = cloner.path.get_asset_prototype_paths(plan)
        templates, starts, world_ids, world_starts = cloner.path.get_world_prototype_asset_templates(
            plan, include_world_indices=True
        )
        for group in np.flatnonzero(np.diff(world_starts[1:])) + 1:
            worlds = world_ids[world_starts[group] : world_starts[group + 1]]
            for index in range(*starts[group : group + 2]):
                uncovered = set(worlds) - originals
                if not uncovered:
                    break
                source, template = asset_sources[plan.topology.world_prototypes[index]], templates[index]
                for root, targets, *_ in recipes:
                    suffix = cloner.path.relative_to(source, root)
                    if suffix is not None:
                        copied_paths = {target + suffix for target in targets}
                        uncovered = {world for world in uncovered if template.format(world) not in copied_paths}
                if not uncovered:
                    continue
                if physics_content(source)[0]:
                    originals.update(uncovered)
    for index, (_, _, _, world_ids, _) in enumerate(recipes):
        for world in world_ids or ():
            memberships.setdefault(world, []).append(index)
    prototypes = {tuple(memberships[world]): world for world in sorted(originals) if world in memberships}
    representatives = {
        world: prototypes.setdefault(tuple(members), world) for world, members in sorted(memberships.items())
    }
    originals.update(prototypes.values())

    # Materialize only originals on GPU. Each native destination is absent from the export.
    layer = stage.Flatten()
    _convert_legacy_joint_properties(layer)
    exported = Usd.Stage.Open(layer)
    xforms = UsdGeom.XformCache()
    native = {}
    native_targets = set()
    for recipe in sorted(recipes, key=lambda recipe: recipe[0].count("/")):
        source, targets, transforms, world_ids, source_world = recipe
        target_by_world = dict(zip(world_ids, targets, strict=True)) if world_ids is not None else {}
        source_prim = stage.GetPrimAtPath(source)
        if not full_stage and any(
            target != source and (world_ids is None or world_ids[index] not in originals)
            for index, target in enumerate(targets)
        ):
            # Physics authoring is not itself proof that native replication supports this root.
            has_physics, has_bodies_or_colliders = physics_content(source)
            if has_physics and not has_bodies_or_colliders:
                raise ValueError(
                    f"Cannot natively clone physics source {source!r} without rigid bodies or colliders. "
                    "Materialize these prims through USD replication before physics attachment."
                )
        source_pose = xforms.GetLocalToWorldTransform(source_prim)
        for index, target in enumerate(targets):
            target_path = Sdf.Path(target)
            if target != source and any(path.HasPrefix(target_path) for path in sources):
                raise ValueError(f"OvPhysX clone target {target!r} overlaps a clone source.")
            world = world_ids[index] if world_ids is not None else None
            # Do not recreate native destinations while copying render-only descendants.
            if not physics_content(source)[0] and any(path in native_targets for path in target_path.GetPrefixes()):
                continue
            # Render-only subtrees have no native physics object to clone. Copy them through USD.
            if full_stage or world in originals or target == source or not physics_content(source)[0]:
                # References preserve joint relationships and any authored target opinions.
                prim = exported.GetPrimAtPath(target)
                authored = bool(prim)
                prim = prim or exported.DefinePrim(target)
                if target != source:
                    prim.GetReferences().AddInternalReference(source)
                # Originals also need plan placement; the authoring stage contains only prototypes.
                if transforms and (not authored or target == source):
                    pose = transforms[index]
                    anchor = Gf.Matrix4d().SetRotate(Gf.Quatd(pose[6], Gf.Vec3d(*pose[3:6])))
                    anchor.SetTranslateOnly(Gf.Vec3d(*pose[:3]))
                    world_pose = source_pose * source_pose.RemoveScaleShear().GetInverse() * anchor
                    xform = UsdGeom.Xformable(prim)
                    xform.MakeMatrixXform().Set(world_pose)
                    xform.SetResetXformStack(True)
                continue

            # Clone all members of a world from the same complete original, with one native ID.
            original = representatives[world] if world is not None else source_world
            native_source = target_by_world[original] if world is not None else source
            operation = native.setdefault(
                native_source, (native_source, [], [], [] if world_ids is not None else None, original)
            )
            operation[1].append(target)
            if transforms:
                operation[2].append(transforms[index])
            if world_ids is not None:
                operation[3].append(world)
            native_targets.add(target_path)
            with Sdf.ChangeBlock():
                if (spec := layer.GetPrimAtPath(target_path)) is not None:
                    del spec.nameParent.nameChildren[spec.name]
                # Empty clone ancestors make native literal-path lookup enumerate every world.
                spec = layer.GetPrimAtPath(target_path.GetParentPath())
                while spec and not spec.nameChildren and spec.typeName in ("", "Xform"):
                    if (
                        spec.HasInfo("apiSchemas")
                        or any(source.HasPrefix(spec.path) for source in sources)
                        or (
                            preserve_physics_ancestors
                            and any(prop.name.startswith(("physics:", "physx")) for prop in spec.properties)
                        )
                    ):
                        break
                    parent = spec.nameParent
                    del (parent.nameChildren if parent else layer.rootPrims)[spec.name]
                    spec = parent

    if plan is not None and physics_scene_path is not None:
        from isaaclab.physics import usd_collision_filter  # noqa: PLC0415

        from isaaclab_ov.physics.schemas import PHYSX_INVERT_COLLISION_GROUPS  # noqa: PLC0415

        if compile_collision_filter:
            usd_collision_filter.author_collider_groups(
                exported, physics_scene_path, plan, collision_filter, PHYSX_INVERT_COLLISION_GROUPS
            )
        else:
            usd_collision_filter.author_environment_isolation(
                exported, physics_scene_path, plan, PHYSX_INVERT_COLLISION_GROUPS, None if full_stage else originals
            )
    return layer.ExportToString(), list(native.values())
