# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Compile collision policy into standard USD collision groups.

The compiler reads the declared scene policy, collision groups already authored in USD, and the
clone layout, then authors only standard ``UsdPhysics`` collision groups. Some backends assign a
collider to only the first group that contains it and invert ``physics:filteredGroups`` for the
whole scene instead of per group, so independently authored groups cannot be layered with
environment isolation without changing their meaning. The compiler therefore partitions colliders
into exclusive effective profiles and lowers the resulting allow graph to one group per profile,
with ``physics:filteredGroups`` read as an allow-list.

Backends name the physics-scene attribute that enables that allow-list reading for every group,
for example ``physxScene:invertCollisionGroupFilter`` for PhysX.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from ..cloner import path as clone_path
from .collision_filter import CollisionFilter, collision_memberships, filters_collision

if TYPE_CHECKING:
    from pxr import Usd, UsdPhysics

    from ..cloner import ClonePlan


GENERATED_COLLISION_ROOT = "/World/IsaacLabCollisionFilter"
"""Root-layer namespace of the groups compiled for individual colliders."""

ENVIRONMENT_COLLISION_ROOT = "/World/collisions"
"""Root-layer namespace of the compact groups that only isolate environments."""


@dataclass(frozen=True)
class _Profile:
    world: int | None
    scene_groups: tuple[str, ...]
    authored_groups: tuple[int, ...]


@dataclass(frozen=True)
class _AuthoredPolicy:
    memberships: dict[str, tuple[int, ...]]
    related_groups: dict[int, frozenset[int]]
    scene_inverted: bool
    relevant_groups: tuple[str, ...]

    def allows(self, first: tuple[int, ...], second: tuple[int, ...]) -> bool:
        if not first or not second:
            return True
        relations = (
            second_group in self.related_groups[first_group] or first_group in self.related_groups[second_group]
            for first_group in first
            for second_group in second
        )
        return all(relations) if self.scene_inverted else not any(relations)


def author_environment_isolation(stage: Usd.Stage, physics_scene_path: str, plan: ClonePlan, invert_attr: str) -> None:
    """Isolate cloned worlds with one group per environment root, sharing the plan's shared assets.

    Use this when :func:`requires_collider_groups` is false. A plan with fewer than two worlds needs no groups.

    Args:
        stage: Stage containing the assembled environments.
        physics_scene_path: Path of the active physics scene.
        plan: Completed clone layout.
        invert_attr: Physics-scene attribute that reads every group's filtered groups as an allow-list.
    """
    num_worlds = len(plan.topology.world_prototype_layout)
    if num_worlds < 2:
        return
    env_paths = [plan.env_template.format(env_id) for env_id in range(num_worlds)]
    templates, starts = clone_path.get_world_prototype_asset_templates(plan)
    _author_environment_isolation(stage, physics_scene_path, invert_attr, env_paths, list(templates[: starts[1]]))


def author_collider_groups(
    stage: Usd.Stage, physics_scene_path: str, plan: ClonePlan, policy: CollisionFilter | None, invert_attr: str
) -> None:
    """Compile scene policy, authored groups, and environment isolation into one group per collider profile.

    Destination colliders must already be present in USD. Production clone plans satisfy this by
    running :class:`isaaclab.cloner.UsdReplicateContext` before the manager barrier; see
    :func:`assets_missing_usd_destinations` for destinations that only a native replicator would create.

    Existing collision groups are read before any override is authored. Groups that contain a
    managed collider are then emptied in the stage root layer, preserving referenced asset layers
    and :class:`UsdPhysics.PhysicsFilteredPairsAPI` relationships. If such a group is inside an
    instance, only its enclosing instance root is expanded.

    Args:
        stage: Stage containing assembled collider prims.
        physics_scene_path: Path of the active physics scene.
        plan: Completed clone layout.
        policy: Compiled scene policy, or ``None`` to compose only authored groups and isolation.
        invert_attr: Physics-scene attribute that reads every group's filtered groups as an allow-list.

    Raises:
        RuntimeError: If required scene/destination topology is missing or the generated namespace
            is already occupied.
    """
    # Deferred imports avoid binding usd-core before Kit has initialized its own USD runtime.
    from pxr import Sdf, Usd, UsdGeom, UsdPhysics  # noqa: PLC0415

    scene_prim = stage.GetPrimAtPath(physics_scene_path)
    if not scene_prim.IsValid():
        raise RuntimeError(f"Cannot apply collision filtering: no physics scene at {physics_scene_path!r}.")
    if stage.GetPrimAtPath(GENERATED_COLLISION_ROOT).IsValid():
        raise RuntimeError(f"Collision-filter namespace already exists at {GENERATED_COLLISION_ROOT!r}.")

    colliders = _discover_topology(stage, plan)
    if not colliders:
        return
    scene_policy = policy or {}
    scene_inverted = bool(scene_prim.GetAttribute(invert_attr).Get())
    authored_policy = _snapshot_authored_policy(stage, tuple(colliders), scene_inverted=scene_inverted)

    profiles: dict[_Profile, list[str]] = {}
    for path, world in colliders.items():
        profile = _Profile(
            world,
            collision_memberships(scene_policy, path),
            authored_policy.memberships[path],
        )
        profiles.setdefault(profile, []).append(path)

    profile_list = tuple(profiles)
    profile_indices_by_world: dict[int | None, list[int]] = {}
    for index, profile in enumerate(profile_list):
        profile_indices_by_world.setdefault(profile.world, []).append(index)
    global_indices = profile_indices_by_world.get(None, [])

    root_layer = stage.GetRootLayer()
    with Usd.EditContext(stage, Usd.EditTarget(root_layer)):
        for group_path in authored_policy.relevant_groups:
            group = UsdPhysics.CollisionGroup.Get(stage, group_path)
            if not group or group.GetPrim().IsInstanceProxy():
                raise RuntimeError(
                    f"Cannot override authored collision group at {group_path!r} in the stage root layer."
                )
            group.GetCollidersCollectionAPI().BlockCollection()

        UsdGeom.Scope.Define(stage, GENERATED_COLLISION_ROOT)
        generated_scope = root_layer.GetPrimAtPath(GENERATED_COLLISION_ROOT)
        generated_paths = [Sdf.Path(f"{GENERATED_COLLISION_ROOT}/group_{i:04d}") for i in range(len(profile_list))]
        with Sdf.ChangeBlock():
            for i, profile in enumerate(profile_list):
                group_spec = Sdf.PrimSpec(generated_scope, f"group_{i:04d}", Sdf.SpecifierDef, "PhysicsCollisionGroup")
                group_spec.SetInfo(Usd.Tokens.apiSchemas, Sdf.TokenListOp.Create(["CollectionAPI:colliders"]))
                expansion_rule = Sdf.AttributeSpec(
                    group_spec,
                    "collection:colliders:expansionRule",
                    Sdf.ValueTypeNames.Token,
                    Sdf.VariabilityUniform,
                )
                expansion_rule.default = Usd.Tokens.explicitOnly
                includes = Sdf.RelationshipSpec(group_spec, "collection:colliders:includes", False)
                for path in profiles[profile]:
                    includes.targetPathList.Append(Sdf.Path(path))
                candidates = (
                    range(len(profile_list))
                    if profile.world is None
                    else (*global_indices, *profile_indices_by_world[profile.world])
                )
                allowed = [
                    generated_paths[j]
                    for j in candidates
                    if not filters_collision(scene_policy, profile.scene_groups, profile_list[j].scene_groups)
                    and authored_policy.allows(profile.authored_groups, profile_list[j].authored_groups)
                ]
                filtered_groups = Sdf.RelationshipSpec(group_spec, "physics:filteredGroups", False)
                for path in allowed:
                    filtered_groups.targetPathList.Append(path)

        scene_prim.CreateAttribute(invert_attr, Sdf.ValueTypeNames.Bool, custom=True).Set(True)


def requires_collider_groups(stage: Usd.Stage, plan: ClonePlan, policy: CollisionFilter | None) -> bool:
    """Return whether filtering needs :func:`author_collider_groups` instead of :func:`author_environment_isolation`.

    Scene groups always do. Without them, isolating several worlds does too when the stage already has collision
    groups, whose meaning the environment-root groups would change. A backend that leaves its native replication
    path for per-collider groups decides that from this predicate alone.
    """
    if policy:
        return True
    if len(plan.topology.world_prototype_layout) < 2:
        return False
    return bool(_authored_groups(stage)) or stage.GetPrimAtPath(ENVIRONMENT_COLLISION_ROOT).IsValid()


def assets_missing_usd_destinations(stage: Usd.Stage, plan: ClonePlan) -> tuple[int, ...]:
    """Return the per-world asset prototypes with a destination prim missing from the stage."""
    sources = clone_path.get_asset_prototype_paths(plan)
    templates, starts, world_ids, world_starts = clone_path.get_world_prototype_asset_templates(
        plan, include_world_indices=True
    )
    missing = set()
    for group in range(1, len(starts) - 1):
        worlds = world_ids[world_starts[group] : world_starts[group + 1]]
        for index in range(starts[group], starts[group + 1]):
            asset = int(plan.topology.world_prototypes[index])
            if sources[asset] is not None and any(
                not stage.GetPrimAtPath(templates[index].format(int(world))) for world in worlds
            ):
                missing.add(asset)
    return tuple(sorted(missing))


def _author_environment_isolation(
    stage: Usd.Stage,
    physics_scene_path: str,
    invert_attr: str,
    env_paths: list[str],
    global_paths: list[str],
) -> None:
    """Author the compact environment-root representation used when no other groups exist."""
    from pxr import Sdf, Usd, UsdGeom  # noqa: PLC0415

    scene_prim = stage.GetPrimAtPath(physics_scene_path)
    scene_prim.CreateAttribute(invert_attr, Sdf.ValueTypeNames.Bool).Set(True)
    root_layer = stage.GetRootLayer()
    with Usd.EditContext(stage, Usd.EditTarget(root_layer)):
        UsdGeom.Scope.Define(stage, ENVIRONMENT_COLLISION_ROOT)
    root_spec = root_layer.GetPrimAtPath(ENVIRONMENT_COLLISION_ROOT)

    def author_group(name: str, includes: list[str]) -> tuple[str, Sdf.RelationshipSpec]:
        path = f"{ENVIRONMENT_COLLISION_ROOT}/{name}"
        group = Sdf.PrimSpec(root_spec, name, Sdf.SpecifierDef, "PhysicsCollisionGroup")
        group.SetInfo(Usd.Tokens.apiSchemas, Sdf.TokenListOp.Create(["CollectionAPI:colliders"]))
        expansion = Sdf.AttributeSpec(
            group, "collection:colliders:expansionRule", Sdf.ValueTypeNames.Token, Sdf.VariabilityUniform
        )
        expansion.default = "expandPrims"
        members = Sdf.RelationshipSpec(group, "collection:colliders:includes", False)
        for member in includes:
            members.targetPathList.Append(member)
        return path, Sdf.RelationshipSpec(group, "physics:filteredGroups", False)

    with Sdf.ChangeBlock():
        global_group = author_group("global_group", global_paths) if global_paths else None
        if global_group is not None:
            global_group[1].targetPathList.Append(global_group[0])
        for index, env_path in enumerate(env_paths):
            env_group = author_group(f"group{index}", [env_path])
            env_group[1].targetPathList.Append(env_group[0])
            if global_group is not None:
                env_group[1].targetPathList.Append(global_group[0])
                global_group[1].targetPathList.Append(env_group[0])


def _discover_topology(stage: Usd.Stage, plan: ClonePlan) -> dict[str, int | None]:
    from pxr import Usd, UsdPhysics  # noqa: PLC0415

    paths = {
        str(prim.GetPath())
        for prim in stage.Traverse(Usd.TraverseInstanceProxies())
        if prim.HasAPI(UsdPhysics.CollisionAPI)
    }
    if not paths:
        return {}
    sources = clone_path.get_asset_prototype_paths(plan)
    templates, starts, world_ids, world_starts = clone_path.get_world_prototype_asset_templates(
        plan, include_world_indices=True
    )
    shared = templates[: starts[1]]
    worlds = {}
    for collider in paths:
        matched = clone_path.match(collider, plan.env_template)
        world = int(matched.instance) if matched is not None and matched.instance.isdigit() else None
        if any(_is_at_or_below(collider, root) for root in shared):
            world = None
        elif len(plan.topology.world_prototype_layout) > 1:
            if world is None or world >= len(plan.topology.world_prototype_layout):
                raise RuntimeError(
                    f"Collider {collider!r} is outside the planned worlds; declare it as a shared asset."
                )
        worlds[collider] = world

    for group in range(1, len(starts) - 1):
        for index in range(starts[group], starts[group + 1]):
            source = sources[plan.topology.world_prototypes[index]]
            if source is None:
                continue
            source_colliders = [collider for collider in paths if _is_at_or_below(collider, source)]
            for world in world_ids[world_starts[group] : world_starts[group + 1]]:
                destination = templates[index].format(int(world))
                for collider in source_colliders:
                    target = clone_path.rebase(collider, source, destination)
                    if target not in paths:
                        raise RuntimeError(
                            f"Collider collision groups require USD destination collider topology; missing {target!r}."
                        )
    return {collider: worlds[collider] for collider in sorted(paths)}


def _snapshot_authored_policy(
    stage: Usd.Stage, collider_paths: tuple[str, ...], *, scene_inverted: bool
) -> _AuthoredPolicy:
    groups = _authored_groups(stage)
    group_memberships = _group_collider_memberships(stage, groups, collider_paths)
    _deinstance_groups(stage, tuple(group_memberships))
    groups = _authored_groups(stage)
    group_memberships = _group_collider_memberships(stage, groups, collider_paths)
    relevant = tuple(group_memberships)

    effective_keys = {}
    for path, group in groups.items():
        merge_name = group.GetMergeGroupNameAttr().Get()
        effective_keys[path] = ("merge", merge_name) if merge_name else ("path", path)
    key_ids = {key: index for index, key in enumerate(sorted(set(effective_keys.values())))}
    group_ids = {path: key_ids[key] for path, key in effective_keys.items()}

    memberships: dict[str, set[int]] = {path: set() for path in collider_paths}
    for group_path, member_paths in group_memberships.items():
        group_id = group_ids[group_path]
        for collider_path in member_paths:
            memberships[collider_path].add(group_id)

    related_groups: dict[int, set[int]] = {group_id: set() for group_id in key_ids.values()}
    for group_path, group in groups.items():
        source_id = group_ids[group_path]
        for target_path in map(str, group.GetFilteredGroupsRel().GetTargets()):
            if target_path in group_ids:
                related_groups[source_id].add(group_ids[target_path])

    return _AuthoredPolicy(
        {path: tuple(sorted(member_ids)) for path, member_ids in memberships.items()},
        {group_id: frozenset(targets) for group_id, targets in related_groups.items()},
        scene_inverted,
        relevant,
    )


def _authored_groups(stage: Usd.Stage) -> dict[str, UsdPhysics.CollisionGroup]:
    from pxr import Usd, UsdPhysics  # noqa: PLC0415

    return {
        str(prim.GetPath()): UsdPhysics.CollisionGroup(prim)
        for prim in stage.Traverse(Usd.TraverseInstanceProxies())
        if prim.IsA(UsdPhysics.CollisionGroup) and not _is_at_or_below(str(prim.GetPath()), GENERATED_COLLISION_ROOT)
    }


def _group_collider_memberships(
    stage: Usd.Stage,
    groups: dict[str, UsdPhysics.CollisionGroup],
    collider_paths: tuple[str, ...],
) -> dict[str, tuple[str, ...]]:
    from pxr import Usd  # noqa: PLC0415

    collider_path_set = set(collider_paths)
    result = {}
    for group_path, group in groups.items():
        query = group.GetCollidersCollectionAPI().ComputeMembershipQuery()
        included = Usd.CollectionAPI.ComputeIncludedPaths(query, stage, Usd.TraverseInstanceProxies())
        members = tuple(sorted(collider_path_set.intersection(map(str, included))))
        if members:
            result[group_path] = members
    return result


def _deinstance_groups(stage: Usd.Stage, group_paths: tuple[str, ...]) -> None:
    """Expand only instance roots containing collision groups that must be overridden."""
    from pxr import Usd  # noqa: PLC0415

    root_layer = stage.GetRootLayer()
    while True:
        instance_roots = {}
        for group_path in group_paths:
            proxy = stage.GetPrimAtPath(group_path)
            if not proxy.IsInstanceProxy():
                continue
            instance_root = proxy.GetParent()
            while instance_root and (not instance_root.IsInstance() or instance_root.IsInstanceProxy()):
                instance_root = instance_root.GetParent()
            if not instance_root:
                raise RuntimeError(f"Cannot deinstance the enclosing root for collision group {proxy.GetPath()}.")
            instance_roots[str(instance_root.GetPath())] = group_path
        if not instance_roots:
            return
        with Usd.EditContext(stage, Usd.EditTarget(root_layer)):
            for instance_root_path, group_path in instance_roots.items():
                instance_root = stage.GetPrimAtPath(instance_root_path)
                if not instance_root.SetInstanceable(False):
                    raise RuntimeError(
                        f"Cannot deinstance {instance_root_path} for collision group {group_path!r} "
                        "in the stage root layer."
                    )


def _is_at_or_below(path: str, root: str) -> bool:
    root = root.rstrip("/")
    return path == root or path.startswith(root + "/")
