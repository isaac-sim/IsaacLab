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

from typing import TYPE_CHECKING, NamedTuple

from ..cloner import path as clone_path
from .collision_filter import CollisionFilter, collision_memberships, filters_collision

if TYPE_CHECKING:
    from pxr import Sdf, Usd, UsdPhysics

    from ..cloner import ClonePlan


GENERATED_COLLISION_ROOT = "/World/IsaacLabCollisionFilter"
"""Root-layer namespace of the groups compiled for individual colliders."""

ENVIRONMENT_COLLISION_ROOT = "/World/collisions"
"""Root-layer namespace of the compact groups that only isolate environments."""


class _Profile(NamedTuple):
    world: int | None
    scene_groups: tuple[str, ...]
    authored_groups: tuple[str, ...]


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
    return stage.GetPrimAtPath(ENVIRONMENT_COLLISION_ROOT).IsValid() or any(_discover(stage)[1])


def assets_missing_usd_destinations(stage: Usd.Stage, plan: ClonePlan) -> tuple[int, ...]:
    """Return the replicated asset prototypes with a destination prim missing from the stage."""
    templates, starts, world_ids, world_starts = clone_path.get_world_prototype_asset_templates(
        plan, include_world_indices=True
    )
    assets = plan.topology.world_prototypes
    return tuple(
        sorted(
            {
                int(assets[index])
                for group in range(1, len(starts) - 1)
                for index in range(starts[group], starts[group + 1])
                if any(
                    not stage.GetPrimAtPath(templates[index].format(int(world)))
                    for world in world_ids[world_starts[group] : world_starts[group + 1]]
                )
            }
        )
    )


def author_environment_isolation(stage: Usd.Stage, physics_scene_path: str, plan: ClonePlan, invert_attr: str) -> None:
    """Isolate cloned worlds with one group per environment root, sharing the plan's shared assets.

    Use this when :func:`requires_collider_groups` is false. A plan with fewer than two worlds needs no groups.

    Args:
        stage: Stage containing the assembled environments.
        physics_scene_path: Path of the active physics scene.
        plan: Completed clone layout.
        invert_attr: Physics-scene attribute that reads every group's filtered groups as an allow-list.
    """
    from pxr import Sdf  # noqa: PLC0415

    num_worlds = len(plan.topology.world_prototype_layout)
    if num_worlds < 2:
        return
    shared = _shared_templates(plan)
    scope = _define_scope(stage, physics_scene_path, invert_attr, ENVIRONMENT_COLLISION_ROOT)
    with Sdf.ChangeBlock():
        shared_group = _define_group(scope, "global_group", shared, "expandPrims") if shared else None
        if shared_group is not None:
            shared_group[1].targetPathList.Append(shared_group[0])
        for env_id in range(num_worlds):
            env_path, env_filtered = _define_group(scope, f"group{env_id}", [plan.env_template.format(env_id)])
            env_filtered.targetPathList.Append(env_path)
            if shared_group is not None:
                env_filtered.targetPathList.Append(shared_group[0])
                shared_group[1].targetPathList.Append(env_path)


def author_collider_groups(
    stage: Usd.Stage, physics_scene_path: str, plan: ClonePlan, policy: CollisionFilter | None, invert_attr: str
) -> None:
    """Compile scene policy, authored groups, and environment isolation into one group per collider profile.

    Destination colliders must already be present in USD. Production clone plans satisfy this by
    running :class:`isaaclab.cloner.UsdReplicateContext` before the manager barrier; see
    :func:`assets_missing_usd_destinations` for destinations that only a native replicator would create.

    Authored groups follow standard ``UsdPhysics`` semantics, including merge groups and
    ``physics:invertFilteredGroups``. Groups that contain a managed collider are emptied in the stage
    root layer, preserving referenced asset layers and :class:`UsdPhysics.PhysicsFilteredPairsAPI`
    relationships; enclosing instances are expanded only for those groups. A previous
    :func:`author_environment_isolation` namespace is deactivated and recompiled.

    Args:
        stage: Stage containing assembled collider prims.
        physics_scene_path: Path of the active physics scene.
        plan: Completed clone layout.
        policy: Compiled scene policy, or ``None`` to compose only authored groups and isolation.
        invert_attr: Physics-scene attribute that reads every group's filtered groups as an allow-list.

    Raises:
        RuntimeError: If the physics scene is missing, the generated namespace is occupied, a collider
            lies outside the planned worlds, or authored groups are already read through ``invert_attr``.
    """
    from pxr import Sdf, Usd, UsdPhysics  # noqa: PLC0415

    from ..sim.utils.prims import make_ancestors_uninstanceable  # noqa: PLC0415

    scene_prim = stage.GetPrimAtPath(physics_scene_path)
    if not scene_prim.IsValid():
        raise RuntimeError(f"Cannot apply collision filtering: no physics scene at {physics_scene_path!r}.")
    if stage.GetPrimAtPath(GENERATED_COLLISION_ROOT).IsValid():
        raise RuntimeError(f"Collision-filter namespace already exists at {GENERATED_COLLISION_ROOT!r}.")

    collider_paths, groups = _discover(stage)
    if not collider_paths:
        return
    memberships = _authored_memberships(groups, collider_paths)
    held = sorted({group for members in memberships.values() for group in members})
    with Usd.EditContext(stage, Usd.EditTarget(stage.GetRootLayer())):
        # An earlier isolation-only pass is recompiled here, so retire its groups and its scene inversion.
        if (previous := stage.GetPrimAtPath(ENVIRONMENT_COLLISION_ROOT)).IsValid():
            previous.SetActive(False)
            scene_prim.GetAttribute(invert_attr).Clear()
        if held and scene_prim.GetAttribute(invert_attr).Get():
            raise RuntimeError(f"Cannot compose authored collision groups that {invert_attr!r} already inverts.")
        # Groups inside instances are read-only proxies that the rule table does not see; expand them.
        for path in held:
            make_ancestors_uninstanceable(path, stage)
        rules = _AuthoredRules(stage)
        # The generated groups replace the authored ones that hold a collider.
        for path in held:
            UsdPhysics.CollisionGroup.Get(stage, path).GetCollidersCollectionAPI().BlockCollection()

    colliders = _collider_worlds(plan, collider_paths)
    profiles: dict[_Profile, list[str]] = {}
    for path, world in colliders.items():
        profile = _Profile(world, collision_memberships(policy or {}, path), memberships.get(path, ()))
        profiles.setdefault(profile, []).append(path)
    profile_list = tuple(profiles)
    by_world: dict[int | None, list[int]] = {}
    for index, profile in enumerate(profile_list):
        by_world.setdefault(profile.world, []).append(index)

    scope = _define_scope(stage, physics_scene_path, invert_attr, GENERATED_COLLISION_ROOT)
    paths = [Sdf.Path(f"{GENERATED_COLLISION_ROOT}/group_{i:04d}") for i in range(len(profile_list))]
    with Sdf.ChangeBlock():
        for i, profile in enumerate(profile_list):
            _, filtered = _define_group(scope, paths[i].name, profiles[profile], Usd.Tokens.explicitOnly)
            candidates = (
                range(len(profile_list))
                if profile.world is None
                else (*by_world.get(None, ()), *by_world[profile.world])
            )
            for j in candidates:
                other = profile_list[j]
                if not filters_collision(policy or {}, profile.scene_groups, other.scene_groups) and rules.collide(
                    profile.authored_groups, other.authored_groups
                ):
                    filtered.targetPathList.Append(paths[j])


def _discover(stage: Usd.Stage) -> tuple[tuple[str, ...], dict[str, UsdPhysics.CollisionGroup]]:
    """Return every collider path and every authored collision group, in one traversal through instances."""
    from pxr import Usd, UsdPhysics  # noqa: PLC0415

    colliders, groups = [], {}
    for prim in stage.Traverse(Usd.TraverseInstanceProxies()):
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            colliders.append(str(prim.GetPath()))
        elif prim.IsA(UsdPhysics.CollisionGroup):
            path = str(prim.GetPath())
            if not any(clone_path.relative_to(path, root) is not None for root in _OWNED_ROOTS):
                groups[path] = UsdPhysics.CollisionGroup(prim)
    return tuple(colliders), groups


_OWNED_ROOTS = (GENERATED_COLLISION_ROOT, ENVIRONMENT_COLLISION_ROOT)


def _shared_templates(plan: ClonePlan) -> tuple[str, ...]:
    templates, starts = clone_path.get_world_prototype_asset_templates(plan)
    return templates[: starts[1]]


def _collider_worlds(plan: ClonePlan, collider_paths: tuple[str, ...]) -> dict[str, int | None]:
    """Assign each collider its world; colliders of shared assets belong to every world (``None``)."""
    num_worlds = len(plan.topology.world_prototype_layout)
    shared = _shared_templates(plan)
    worlds = {}
    for collider in sorted(collider_paths):
        matched = clone_path.match(collider, plan.env_template)
        world = int(matched.instance) if matched is not None and matched.instance.isdigit() else None
        if any(clone_path.relative_to(collider, root) is not None for root in shared):
            world = None
        elif num_worlds > 1 and (world is None or world >= num_worlds):
            raise RuntimeError(f"Collider {collider!r} is outside the planned worlds; declare it as a shared asset.")
        worlds[collider] = world
    return worlds


def _authored_memberships(
    groups: dict[str, UsdPhysics.CollisionGroup], collider_paths: tuple[str, ...]
) -> dict[str, tuple[str, ...]]:
    """Map each collider that belongs to an authored group to the paths of all its groups."""
    queries = {path: group.GetCollidersCollectionAPI().ComputeMembershipQuery() for path, group in groups.items()}
    memberships = {}
    for collider in collider_paths:
        members = tuple(path for path, query in queries.items() if query.IsPathIncluded(collider))
        if members:
            memberships[collider] = members
    return memberships


class _AuthoredRules:
    """Whether colliders in two sets of authored groups collide, by standard ``UsdPhysics`` rules.

    OpenUSD's group table decides a pair of groups, including merge groups and inverted groups. A collider
    in no group collides with any group except an inverted one, which collides only with the groups it names.
    Like the table, the rules read only groups that are not inside instances.
    """

    def __init__(self, stage: Usd.Stage):
        from pxr import UsdPhysics  # noqa: PLC0415

        self._table = UsdPhysics.CollisionGroup.ComputeCollisionGroupTable(stage)
        groups = [UsdPhysics.CollisionGroup(prim) for prim in stage.Traverse() if prim.IsA(UsdPhysics.CollisionGroup)]
        inverted_merges = {g.GetMergeGroupNameAttr().Get() for g in groups if g.GetInvertFilteredGroupsAttr().Get()}
        self._inverted = {
            str(g.GetPath())
            for g in groups
            if g.GetInvertFilteredGroupsAttr().Get() or g.GetMergeGroupNameAttr().Get() in inverted_merges - {None, ""}
        }

    def collide(self, first: tuple[str, ...], second: tuple[str, ...]) -> bool:
        """Return whether colliders whose authored groups are *first* and *second* collide."""
        from pxr import Sdf  # noqa: PLC0415

        if first and second:
            return all(self._table.IsCollisionEnabled(Sdf.Path(a), Sdf.Path(b)) for a in first for b in second)
        return not any(group in self._inverted for group in first or second)


def _define_scope(stage: Usd.Stage, physics_scene_path: str, invert_attr: str, root: str) -> Sdf.PrimSpec:
    """Define a root-layer scope for generated groups and read every group's filtered groups as an allow-list."""
    from pxr import Sdf, Usd, UsdGeom  # noqa: PLC0415

    stage.GetPrimAtPath(physics_scene_path).CreateAttribute(invert_attr, Sdf.ValueTypeNames.Bool, custom=True).Set(True)
    with Usd.EditContext(stage, Usd.EditTarget(stage.GetRootLayer())):
        UsdGeom.Scope.Define(stage, root)
    return stage.GetRootLayer().GetPrimAtPath(root)


def _define_group(
    scope: Sdf.PrimSpec, name: str, includes: list[str], expansion_rule: str = "expandPrims"
) -> tuple[Sdf.Path, Sdf.RelationshipSpec]:
    """Author one collision group spec and return its path and its filtered-groups relationship."""
    from pxr import Sdf, Usd  # noqa: PLC0415

    group = Sdf.PrimSpec(scope, name, Sdf.SpecifierDef, "PhysicsCollisionGroup")
    group.SetInfo(Usd.Tokens.apiSchemas, Sdf.TokenListOp.Create(["CollectionAPI:colliders"]))
    rule = Sdf.AttributeSpec(
        group, "collection:colliders:expansionRule", Sdf.ValueTypeNames.Token, Sdf.VariabilityUniform
    )
    rule.default = expansion_rule
    members = Sdf.RelationshipSpec(group, "collection:colliders:includes", False)
    for member in includes:
        members.targetPathList.Append(Sdf.Path(member))
    return group.path, Sdf.RelationshipSpec(group, "physics:filteredGroups", False)
