# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Compile backend-neutral collision groups into Newton shape filter pairs and particle contact flags."""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence

from newton import ModelBuilder, ShapeFlags

from isaaclab.cloner import ClonePlan
from isaaclab.cloner import path as clone_path
from isaaclab.physics.collision_filter import CollisionFilter, collision_memberships, filters_collision

# Newton's USD importer returns only the first shape per collider path and labels the other convex-decomposition
# pieces ``<label>_convex_N``. This mirrors that naming; replace it once the importer maps every shape to its path.
# TODO(newton#5261): named shape groups carry membership through approximation and replication, which removes this
# reconstruction for environment-independent selectors; pairs stay explicit until group pair eligibility (newton#3713).
_CONVEX_PART_SUFFIX = re.compile(r"^(?P<label>.+)_convex_[1-9][0-9]*$")


def collider_shape_map(builder: ModelBuilder, path_shape_map: Mapping[str, int]) -> dict[str, tuple[int, ...]]:
    """Map authored collider paths to all colliding shapes created by one USD import.

    Newton's USD importer maps an authored path only to the first generated shape.
    Convex decomposition pieces use ``<primary-label>_convex_N`` labels, so they
    are folded back into their authored collider. Absolute labels produced by
    schema resolvers are retained as independent collider paths.
    """
    candidates = set(_colliding_shape_indices(builder))
    result: dict[str, list[int]] = defaultdict(list)
    claimed: set[int] = set()
    primary_paths: dict[str, str] = {}
    for path, index in path_shape_map.items():
        if index not in candidates:
            continue
        result[path].append(index)
        claimed.add(index)
        label = builder.shape_label[index]
        if isinstance(label, str):
            primary_paths[label] = path

    for index in sorted(candidates - claimed):
        label = builder.shape_label[index]
        if not isinstance(label, str) or not label.startswith("/"):
            continue
        match = _CONVEX_PART_SUFFIX.fullmatch(label)
        path = primary_paths.get(match.group("label")) if match is not None else None
        if path is not None and builder.shape_body[index] == builder.shape_body[result[path][0]]:
            result[path].append(index)
        else:
            result[label].append(index)
    return {path: tuple(indices) for path, indices in result.items()}


def _memberships_by_shape(
    policy: CollisionFilter,
    collider_shapes: Mapping[str, Sequence[int]],
    universe: set[int],
) -> dict[int, set[str]]:
    memberships_by_shape: dict[int, set[str]] = defaultdict(set)
    for path, shape_indices in collider_shapes.items():
        memberships = collision_memberships(policy, path)
        for shape_index in shape_indices:
            if shape_index in universe:
                memberships_by_shape[shape_index].update(memberships)
    return memberships_by_shape


def _collision_filter_pairs(
    policy: CollisionFilter,
    collider_shapes: Mapping[str, Sequence[int]],
    universe: Iterable[int],
    shape_worlds: Sequence[int] | None = None,
    shape_owners: Mapping[int, int] | None = None,
) -> frozenset[tuple[int, int]]:
    """Expand path memberships into exact deny pairs within each collision world.

    Shapes of one owner, a source copy whose local pairs were already added, need no pairs among themselves.
    """
    universe = set(universe)
    memberships_by_shape = _memberships_by_shape(policy, collider_shapes, universe)
    profiles: dict[tuple[int | None, tuple[str, ...], int | None], set[int]] = defaultdict(set)
    for shape_index in sorted(universe):
        memberships = memberships_by_shape[shape_index]
        group_profile = tuple(name for name in policy if name in memberships)
        collision_world = None
        if shape_worlds is not None and int(shape_worlds[shape_index]) >= 0:
            collision_world = int(shape_worlds[shape_index])
        owner = None if shape_owners is None else shape_owners.get(shape_index)
        profiles[collision_world, group_profile, owner].add(shape_index)

    pairs: set[tuple[int, int]] = set()
    profile_items = tuple(profiles.items())
    indices_by_world: dict[int | None, list[int]] = defaultdict(list)
    for index, ((world, _, _), _) in enumerate(profile_items):
        indices_by_world[world].append(index)
    global_indices = indices_by_world.get(None, [])
    for index, ((world, first_groups, first_owner), first_shapes) in enumerate(profile_items):
        candidates = range(index, len(profile_items)) if world is None else (*global_indices, *indices_by_world[world])
        for second_index in candidates:
            if second_index < index:
                continue
            (_, second_groups, second_owner), second_shapes = profile_items[second_index]
            if first_owner is not None and first_owner == second_owner:
                continue
            if not filters_collision(policy, first_groups, second_groups):
                continue
            pairs.update(
                (min(first, second), max(first, second))
                for first in first_shapes
                for second in second_shapes
                if first != second
            )
    return frozenset(pairs)


class NewtonCollisionFilter:
    """Apply declarative collision policy before Newton model finalization.

    Replication-invariant source-local pairs are added to prototype builders so
    Newton retains its compact replicated filter blocks. Cross-source, global,
    and environment-specific pairs are added after builder assembly.

    Args:
        policy: Compiled scene collision policy.
        plan: Completed clone layout.
        builder: Builder holding the global shapes, before sources are replicated into it.
        source_builders: Prototype builders keyed by source path.
        source_shapes: Collider shapes of each source builder, keyed by source path and collider path.
        uniform_worlds: Whether the solver applies the first world's filter pairs to every world, as MuJoCo
            contacts do. A source whose selected groups differ between worlds is then rejected.
    """

    def __init__(
        self,
        policy: CollisionFilter,
        plan: ClonePlan,
        builder: ModelBuilder,
        source_builders,
        source_shapes,
        uniform_worlds: bool = False,
    ):
        self._policy = policy
        self._source_shapes = source_shapes
        self._source_builders = source_builders
        self._preapplied_sources = set()
        self._copies = []
        self._global_shapes = collider_shape_map(builder, {})
        self._global_shape_indices = frozenset(_colliding_shape_indices(builder))
        _add_pairs(builder, _collision_filter_pairs(self._policy, self._global_shapes, self._global_shape_indices))

        sources = clone_path.get_asset_prototype_paths(plan)
        templates, starts, worlds, world_starts = clone_path.get_world_prototype_asset_templates(
            plan, include_world_indices=True
        )
        destinations = defaultdict(set)
        for group in range(len(starts) - 1):
            group_worlds = worlds[world_starts[group] : world_starts[group + 1]]
            for index in range(starts[group], starts[group + 1]):
                source = sources[plan.topology.world_prototypes[index]]
                destinations[source].update(templates[index].format(int(world)) for world in group_worlds)
        for source, source_builder in source_builders.items():
            universe = _colliding_shape_indices(source_builder)
            cache = {}
            for destination in destinations[source]:
                shapes = {
                    clone_path.rebase(path, source, destination): indices
                    for path, indices in source_shapes[source].items()
                }
                memberships = _memberships_by_shape(self._policy, shapes, set(universe))
                signature = tuple((shape, tuple(sorted(memberships[shape]))) for shape in universe)
                if signature not in cache:
                    cache[signature] = _collision_filter_pairs(self._policy, shapes, universe)
            if uniform_worlds and len(cache) > 1:
                raise ValueError(
                    f"Collision groups select {source!r} differently across worlds, but MuJoCo contacts apply the"
                    " first world's filters to all worlds. Use environment-independent selectors or"
                    " MJWarpSolverCfg(use_mujoco_contacts=False)."
                )
            pairs = set(cache.values())
            if len(pairs) == 1:
                _add_pairs(source_builder, next(iter(pairs)))
                self._preapplied_sources.add(source)

    def record_copy(self, source: str, destination: str, shape_offset: int) -> None:
        """Record the offsets already computed by native builder assembly."""
        self._copies.append((source, destination, shape_offset))

    def apply_to_replicated_builder(
        self, builder: ModelBuilder, particle_ranges: Mapping[str, tuple[int, int]] | None = None
    ) -> None:
        """Add cross-source, global, and path-dependent pairs after native assembly.

        Args:
            builder: The assembled builder.
            particle_ranges: Particle prim paths mapped to their ``(start, count)`` in the builder.
        """
        final_shapes = dict(self._global_shapes)
        owners = {}
        for owner, (source, destination, offset) in enumerate(self._copies):
            if source in self._preapplied_sources:
                owners.update(
                    (offset + index, owner) for index in _colliding_shape_indices(self._source_builders[source])
                )
            for path, indices in self._source_shapes[source].items():
                concrete = clone_path.rebase(path, source, destination)
                final_shapes[concrete] = (*final_shapes.get(concrete, ()), *(offset + index for index in indices))
        mapped = {index for indices in final_shapes.values() for index in indices}
        for path, indices in collider_shape_map(builder, {}).items():
            extra = tuple(index for index in indices if index not in mapped)
            if extra:
                final_shapes[path] = (*final_shapes.get(path, ()), *extra)
        pairs = _collision_filter_pairs(
            self._policy, final_shapes, _colliding_shape_indices(builder), builder.shape_world, owners
        )
        _add_pairs(
            builder,
            (
                pair
                for pair in pairs
                if not (pair[0] in self._global_shape_indices and pair[1] in self._global_shape_indices)
            ),
        )
        if particle_ranges:
            self._filter_particle_contact(builder, final_shapes, particle_ranges)

    def _filter_particle_contact(
        self,
        builder: ModelBuilder,
        collider_shapes: Mapping[str, Sequence[int]],
        particle_ranges: Mapping[str, tuple[int, int]],
    ) -> None:
        """Clear particle contact on shapes whose groups filter the grouped particle prims they can reach.

        Newton enables particle contact per shape, so a shape must filter all or none of those particle prims.
        Particle prims in no group collide with every particle collider.
        """
        particles = [
            (builder.particle_world[start], groups)
            for path, (start, count) in particle_ranges.items()
            if count and (groups := collision_memberships(self._policy, path))
        ]
        if not particles:
            return
        paths = {index: path for path, indices in collider_shapes.items() for index in indices}
        collide_particles = int(ShapeFlags.COLLIDE_PARTICLES)
        for index, flags in enumerate(builder.shape_flags):
            if not flags & collide_particles:
                continue
            world = builder.shape_world[index]
            path = paths.get(index, str(builder.shape_label[index]))
            groups = collision_memberships(self._policy, path)
            filtered = {
                filters_collision(self._policy, groups, particle_groups)
                for particle_world, particle_groups in particles
                if world < 0 or particle_world < 0 or particle_world == world
            }
            if filtered == {True}:
                builder.shape_flags[index] = flags & ~collide_particles
            elif len(filtered) > 1:
                raise ValueError(
                    f"Collision groups filter {path!r} from some particle prims but not others; Newton enables"
                    " particle contact per shape."
                )


def _colliding_shape_indices(builder: ModelBuilder) -> tuple[int, ...]:
    return tuple(index for index, flags in enumerate(builder.shape_flags) if flags & ShapeFlags.COLLIDE_SHAPES)


def _add_pairs(builder: ModelBuilder, pairs: Iterable[tuple[int, int]]) -> None:
    for first, second in sorted(pairs):
        builder.add_shape_collision_filter_pair(first, second)
