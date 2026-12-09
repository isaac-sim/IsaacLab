# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Prototype topology and placement shared by every clone backend."""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from fnmatch import fnmatchcase
from typing import Any, NamedTuple

import numpy as np
import warp as wp

from .cloner_cfg import DEFAULT_ENV_TEMPLATE
from .cloner_strategies import sequential


@dataclass(frozen=True, eq=False)
class PrototypeWorldTopology:
    """Numeric asset-prototype and world relationships.

    Arrays use NumPy storage for planning or Warp storage on one device for runtime queries.
    Treat the topology as read-only after planning; :func:`to_warp` explicitly materializes
    its numeric arrays on a device. Host declarations and naming belong to :class:`ClonePlan`.
    """

    num_asset_prototypes: int
    """Number of asset definitions, including unused prototypes."""

    world_prototypes: np.ndarray | wp.array
    """Flat int32 asset-prototype indices. Repeated indices represent distinct instances."""

    world_prototype_starts: np.ndarray | wp.array
    """Offsets into :attr:`world_prototypes`, starting with the shared world `-1`.

    Shared assets occupy ``world_prototypes[world_prototype_starts[0]:world_prototype_starts[1]]``.
    World prototype ``i`` occupies ``world_prototypes[world_prototype_starts[i + 1]:world_prototype_starts[i + 2]]``.
    An empty shared world starts with ``[0, 0]``. Offsets have dtype int64.
    """

    world_prototype_layout: np.ndarray | wp.array
    """Int32 world-prototype index per world, indexed by world ID; shared assets are not sampled."""


@dataclass(frozen=True, eq=False)
class ClonePlan:
    """Prototype topology and placement used to instantiate a scene."""

    topology: PrototypeWorldTopology
    """Numeric asset-prototype and world membership, independent of naming and placement."""

    asset_cfgs: tuple[Any, ...]
    """Host declarations indexed by asset-prototype ID, retained once by reference."""

    env_template: str = DEFAULT_ENV_TEMPLATE
    """Destination-world path template, with one ``{}`` slot for the world ID."""

    positions: np.ndarray | None = None
    """Destination-world origins [m], shape [num_worlds, 3]; None preserves authored placement."""


def to_warp(topology: PrototypeWorldTopology, device: str) -> PrototypeWorldTopology:
    """Materialize numeric topology on an explicitly selected device.

    Args:
        topology: Host topology. Contiguous arrays with matching dtypes are borrowed on CPU and copied on CUDA.
        device: Warp device, such as ``"cpu"`` or ``"cuda:0"``.

    Returns:
        A new topology holding its arrays alive independently of the host topology. Call once during
        initialization and share the result; this function does not cache, synchronize later
        host edits, or transfer cfgs. Queries never call it implicitly.
    """
    return PrototypeWorldTopology(
        num_asset_prototypes=topology.num_asset_prototypes,
        world_prototypes=wp.array(topology.world_prototypes, dtype=wp.int32, device=device, copy=False),
        world_prototype_starts=wp.array(topology.world_prototype_starts, dtype=wp.int64, device=device, copy=False),
        world_prototype_layout=wp.array(topology.world_prototype_layout, dtype=wp.int32, device=device, copy=False),
    )


def make_clone_plan(
    asset_cfgs: Sequence[Any],
    world_prototypes: Sequence[Sequence[int | Sequence]],
    num_worlds: int,
    *,
    weights: Sequence[float] | None = None,
    shared_assets: Sequence[int] = (),
    clone_strategy: Callable[[np.ndarray, int], np.ndarray] = sequential,
    env_template: str = DEFAULT_ENV_TEMPLATE,
    positions: np.ndarray | None = None,
) -> ClonePlan:
    """Select world compositions and retain their optional placement without creating native resources.

    Args:
        asset_cfgs: Asset prototype definitions, retained by reference.
        world_prototypes: Asset indices in each world prototype, including repeated instances.
            A slot may instead contain candidate indices. Such factorized groups are selected
            before their individual slots, without enumerating the Cartesian product. Nested candidate
            groups choose a group uniformly before choosing its member. Only selected
            concrete worlds are materialized and identical selections reuse one prototype.
        num_worlds: Number of destination worlds.
        weights: Relative world-prototype weights; ``None`` gives every prototype equal weight.
        shared_assets: Asset indices instantiated once in the shared world ``-1``.
        clone_strategy: Function selecting world-prototype indices from weights. For factorized
            groups, also selects each slot's concrete candidates with uniform candidate weights.
            The same strategy owns both decisions and any randomness they require.
        env_template: Destination-world path template with one ``{}`` slot for the world ID.
        positions: Destination-world origins [m], shape [num_worlds, 3]; None preserves authored placement.

    Returns:
        A plan holding the topology and placement. Topology starts with a shared-world slice.
    """
    asset_cfgs = tuple(asset_cfgs)
    compositions = (shared_assets, *world_prototypes)
    if len(compositions) == 1:
        raise ValueError("At least one world prototype is required; an empty world is ().")
    weights = np.ones(len(compositions) - 1) if weights is None else np.asarray(weights, dtype=np.float64)
    if weights.shape != (len(compositions) - 1,) or not np.isfinite(weights).all() or (weights < 0).any():
        raise ValueError("Each world prototype requires one finite, non-negative weight.")
    if weights.sum() <= 0 or num_worlds < 0:
        raise ValueError("Weights must have positive total mass and num_worlds must be non-negative.")
    layout = np.asarray(clone_strategy(weights, num_worlds))
    is_world_layout = layout.shape == (num_worlds,) and np.issubdtype(layout.dtype, np.integer)
    has_valid_ids = is_world_layout and (layout >= 0).all() and (layout < len(weights)).all()
    if not has_valid_ids:
        raise ValueError("clone_strategy must select one valid world-prototype index per destination.")
    if any(not isinstance(slot, (int, np.integer)) for world in compositions[1:] for slot in world):

        def normalize(choices):
            if isinstance(choices, (int, np.integer)):
                if not 0 <= choices < len(asset_cfgs):
                    raise ValueError("World choices must be integer indices into asset_cfgs.")
                return int(choices)
            if isinstance(choices, np.ndarray) and (choices.ndim != 1 or not np.issubdtype(choices.dtype, np.integer)):
                raise ValueError("World choices arrays must contain one-dimensional integer indices.")
            if isinstance(choices, (str, bytes)) or not isinstance(choices, (Sequence, np.ndarray)) or not len(choices):
                raise ValueError("World choices must contain nonempty groups of integer indices into asset_cfgs.")
            return tuple(normalize(choice) for choice in choices)

        def sample(choices, count):
            if isinstance(choices, int):
                return np.full(count, choices, dtype=np.int64)
            ids = np.asarray(clone_strategy(np.ones(len(choices)), count))
            valid = ids.shape == (count,) and np.issubdtype(ids.dtype, np.integer)
            if not valid or (ids < 0).any() or (ids >= len(choices)).any():
                raise ValueError("clone_strategy must select one valid candidate index per destination.")
            selected = np.empty(count, dtype=np.int64)
            for index in np.unique(ids):
                mask = ids == index
                selected[mask] = sample(choices[index], int(mask.sum()))
            return selected

        groups = [tuple(normalize(slot) for slot in world) for world in compositions[1:]]
        selected = [None] * num_worlds
        for group_id in np.unique(layout):
            env_ids = np.flatnonzero(layout == group_id)
            columns = []
            for choices in groups[group_id]:
                columns.append(sample(choices, len(env_ids)))
            rows = zip(*columns, strict=True) if columns else [()] * len(env_ids)
            for env_id, row in zip(env_ids, rows, strict=True):
                selected[env_id] = tuple(int(member) for member in row)
        prototype_ids = {world: index for index, world in enumerate(dict.fromkeys(selected))}
        layout = np.asarray([prototype_ids[world] for world in selected], dtype=np.int32)
        compositions = (shared_assets, *prototype_ids)
    members = np.asarray([asset for world in compositions for asset in world])
    if members.size and (
        not np.issubdtype(members.dtype, np.integer) or (members < 0).any() or (members >= len(asset_cfgs)).any()
    ):
        raise ValueError("World members must be integer indices into asset_cfgs.")
    topology = PrototypeWorldTopology(
        num_asset_prototypes=len(asset_cfgs),
        world_prototypes=np.ascontiguousarray(members, dtype=np.int32),
        world_prototype_starts=np.cumsum([0, *(len(world) for world in compositions)], dtype=np.int64),
        world_prototype_layout=np.ascontiguousarray(layout, dtype=np.int32),
    )
    return ClonePlan(topology, asset_cfgs=asset_cfgs, env_template=env_template, positions=positions)


def grid_transforms(N: int, spacing: float = 1.0, up_axis: str = "z") -> tuple[np.ndarray, np.ndarray]:
    """Create centered grid transforms as host arrays.

    Args:
        N: Number of instances.
        spacing: Distance between neighboring grid positions [m].
        up_axis: Up axis for positions (``"z"``, ``"y"``, or ``"x"``).

    Returns:
        Positions [m], shape ``[N, 3]``, and identity xyzw orientations, shape ``[N, 4]``.
    """
    num_rows = int(math.ceil(N / math.sqrt(N)))
    num_cols = int(math.ceil(N / num_rows))
    ii, jj = np.meshgrid(np.arange(num_rows, dtype=np.float32), np.arange(num_cols, dtype=np.float32), indexing="ij")
    x = -(ii.ravel()[:N] - (num_rows - 1) / 2) * spacing
    y = (jj.ravel()[:N] - (num_cols - 1) / 2) * spacing
    zero = np.zeros(N, dtype=np.float32)
    if up_axis.lower() == "z":
        positions = np.stack((x, y, zero), axis=1)
    elif up_axis.lower() == "y":
        positions = np.stack((x, zero, y), axis=1)
    else:
        positions = np.stack((zero, x, y), axis=1)
    orientations = np.zeros((N, 4), dtype=np.float32)
    orientations[:, 3] = 1.0
    return positions.astype(np.float32, copy=False), orientations


class TemplateMatch(NamedTuple):
    """The ``"{}"`` text a template captured (``"3"``, or a wildcard ``".*"``), and the path below it."""

    instance: str
    suffix: str


class AssetOccurrence(NamedTuple):
    """One asset occurrence in a world prototype and the destination worlds that contain it."""

    group: int
    """World-prototype group: ``0`` is the shared world, ``g > 0`` is world prototype ``g - 1``."""

    asset: int
    """Asset-prototype ID of the occurrence."""

    source: str | None
    """Authored source path of the asset, as :meth:`path.get_asset_prototype_paths` returns it."""

    template: str
    """Destination template of the occurrence, with one ``"{}"`` instance slot outside the shared world."""

    worlds: np.ndarray
    """Destination world IDs, dtype int32: ``[-1]`` in the shared world, empty for an unused world prototype."""


class path:
    """Stateless prim-path operations for clone plans.

    Concrete roots are matched on segment boundaries; templates carry one ``"{}"`` instance slot.
    Call these functions through ``cloner.path`` without constructing an instance.
    """

    @staticmethod
    def expand_env_pattern(
        pattern: str, plan: ClonePlan | None, *, world_order: dict[str, int] | None = None
    ) -> list[str]:
        """Expand planned instances in numeric or supplied world order; leave other globs unchanged."""
        if plan is None:
            return [pattern]
        templates, starts, worlds, world_starts = path.get_world_prototype_asset_templates(
            plan, include_world_indices=True
        )
        paths = []
        for group in range(1, len(starts) - 1):
            env_ids = worlds[world_starts[group] : world_starts[group + 1]]
            for template in templates[starts[group] : starts[group + 1]]:
                matched = path.match(pattern, template)
                if matched is not None:
                    paths.extend(
                        (int(env_id), template.format(env_id) + matched.suffix)
                        for env_id in env_ids
                        if fnmatchcase(str(env_id), matched.instance)
                    )
        paths.sort(key=None if world_order is None else lambda item: (world_order[str(item[0])], item[1]))
        return list(dict.fromkeys(path for _, path in paths)) if paths else [pattern]

    @staticmethod
    def get_asset_prototypes(plan: ClonePlan, path_expr: str | None = None) -> np.ndarray:
        """Select asset-prototype IDs by their declared cfg paths, without expanding instances.

        Args:
            plan: Host asset declarations and their numeric topology.
            path_expr: Exact cfg ``prim_path`` or a regular expression matching the complete declared
                path string. None selects all definitions, including unused prototypes.

        Returns:
            Ascending asset-prototype IDs, shape [num_matches], dtype int32, each included once.
            Generated native paths are not matched.
        """
        if path_expr is None:
            return np.arange(len(plan.asset_cfgs), dtype=np.int32)
        pattern = re.compile(path_expr)
        paths = (cfg.prim_path for cfg in plan.asset_cfgs)
        indices = (index for index, path in enumerate(paths) if path == path_expr or pattern.fullmatch(path))
        return np.fromiter(indices, dtype=np.int32)

    @staticmethod
    def get_world_prototypes(plan: ClonePlan, path_expr: str | None = None) -> np.ndarray:
        """Select world-prototype IDs containing assets matched by their declared cfg paths.

        Args:
            plan: Host asset declarations and their numeric topology.
            path_expr: Asset-path filter interpreted by :meth:`path.get_asset_prototypes`. None selects
                all world definitions, including empty and unused prototypes and shared world -1.

        Returns:
            Ascending world-prototype IDs, shape [num_matches], dtype int32, not destination world IDs.
            Filtering selects complete compositions; repeated asset memberships remain in the topology.
        """
        topology = plan.topology
        prototype_ids = np.arange(-1, len(topology.world_prototype_starts) - 2, dtype=np.int32)
        if path_expr is None:
            return prototype_ids
        matched_assets = np.isin(topology.world_prototypes, path.get_asset_prototypes(plan, path_expr))
        match_counts = np.r_[0, np.cumsum(matched_assets)]
        return prototype_ids[np.diff(match_counts[topology.world_prototype_starts]) > 0]

    @staticmethod
    def get_asset_prototype_paths(plan: ClonePlan) -> tuple[str | None, ...]:
        """Return authored source paths indexed by asset-prototype ID, without reading a stage.

        Args:
            plan: Host declarations, topology, and naming template.

        Returns:
            One source path per asset definition, or None for an unused definition. Explicit
            spawner paths take precedence; otherwise the first participating prototype/world
            supplies the source. Shared world -1 precedes replicated worlds.
        """
        templates, starts = path.get_world_prototype_asset_templates(plan)
        first_worlds = np.full(len(starts) - 1, -2, dtype=np.int32)
        first_worlds[0] = -1
        prototypes, first = np.unique(plan.topology.world_prototype_layout, return_index=True)
        first_worlds[prototypes + 1] = first
        sources = [None] * len(plan.asset_cfgs)
        for asset, template, world in zip(
            plan.topology.world_prototypes, templates, np.repeat(first_worlds, np.diff(starts)), strict=True
        ):
            if world < -1 or sources[asset] is not None:
                continue
            spawn = getattr(plan.asset_cfgs[asset], "spawn", None)
            source = getattr(spawn, "spawn_path", None)
            sources[asset] = source if source is not None else template.format(int(world))
        return tuple(sources)

    @staticmethod
    def get_world_prototype_asset_templates(
        plan: ClonePlan, *, include_world_indices: bool = False
    ) -> tuple[tuple[str, ...], np.ndarray] | tuple[tuple[str, ...], np.ndarray, np.ndarray, np.ndarray]:
        """Name every asset occurrence in each world prototype.

        Args:
            plan: Host declarations, topology, and naming template.
            include_world_indices: Also return destination world IDs and their per-prototype starts.

        Returns:
            Flat templates aligned with ``topology.world_prototypes``, and the existing
            ``world_prototype_starts`` array by reference. Shared templates have no instance slot;
            repeated memberships receive distinct sibling names. Unused prototypes retain templates.

            When requested, two additional arrays group destination world IDs by world prototype,
            including shared world -1 first. For group g (prototype g-1), template starts select its
            members and world-index starts select its destinations. These are different boundaries;
            world IDs are not duplicated for every member. Both starts arrays include the final end.
        """
        topology = plan.topology
        starts = topology.world_prototype_starts
        templates = []
        for group, (start, end) in enumerate(zip(starts[:-1], starts[1:], strict=True)):
            names = set()
            for asset in topology.world_prototypes[start:end]:
                declared = plan.asset_cfgs[asset].prim_path
                matched = path.match(declared, plan.env_template)
                template = plan.env_template + matched.suffix if matched is not None else declared
                if group == 0:
                    template = template.format("shared")
                elif matched is None:
                    template = plan.env_template + "/" + declared.rsplit("/", 1)[-1]
                name, occurrence = template, 0
                while template in names:
                    occurrence += 1
                    template = f"{name}_{occurrence}"
                names.add(template)
                templates.append(template)
        if not include_world_indices:
            return tuple(templates), starts
        indices = np.r_[-1, np.argsort(topology.world_prototype_layout, kind="stable")].astype(np.int32)
        counts = np.bincount(topology.world_prototype_layout, minlength=len(starts) - 2)
        return tuple(templates), starts, indices, np.cumsum(np.r_[0, 1, counts], dtype=np.int64)

    @staticmethod
    def get_world_prototype_asset_occurrences(plan: ClonePlan) -> tuple[AssetOccurrence, ...]:
        """Join every asset occurrence with the destination worlds that contain it.

        :meth:`get_world_prototype_asset_templates` returns occurrence boundaries and world boundaries
        separately; this returns their join, one entry per occurrence.

        Args:
            plan: Host declarations, topology, and naming template.

        Returns:
            One occurrence per entry of ``topology.world_prototypes``, in the same order. Shared
            occurrences come first with world ``-1``; occurrences of unused world prototypes have no worlds.
        """
        sources = path.get_asset_prototype_paths(plan)
        templates, starts, worlds, world_starts = path.get_world_prototype_asset_templates(
            plan, include_world_indices=True
        )
        assets = plan.topology.world_prototypes
        groups = np.repeat(np.arange(len(starts) - 1), np.diff(starts))
        return tuple(
            AssetOccurrence(
                int(group),
                int(asset),
                sources[asset],
                template,
                worlds[world_starts[group] : world_starts[group + 1]],
            )
            for group, asset, template in zip(groups, assets, templates, strict=True)
        )

    @staticmethod
    def get_parent_indices(paths: Sequence[str]) -> np.ndarray:
        """Return the nearest strict ancestor in a path collection, independent of input order.

        Args:
            paths: Concrete paths or templates. Equal paths are peers, not parents.

        Returns:
            Parent index per input, dtype int32; -1 when no ancestor occurs in the collection.
            For duplicate ancestors the first occurrence is used. No stage is read.
        """
        indices = {}
        for index, value in enumerate(paths):
            indices.setdefault(value.rstrip("/") or "/", index)
        parents = np.full(len(paths), -1, dtype=np.int32)
        for index, value in enumerate(paths):
            parent = value.rstrip("/")
            while parent:
                parent = parent.rpartition("/")[0]
                if (parent or "/") in indices:
                    parents[index] = indices[parent or "/"]
                    break
        return parents

    @staticmethod
    def match(path_expr: str, template: str) -> TemplateMatch | None:
        """Match ``path_expr`` against a destination template, capturing the instance slot.

        The ``"{}"`` slot matches one path segment's worth of text: a concrete id (``3``) or a
        wildcard standing for one segment (``.*``, ``[^/]+``). The captured text identifies
        the instance without slicing the path by hand.

        Args:
            path_expr: Path or path expression on the clone (destination) side.
            template: Destination path template with ``"{}"`` for the instance id.

        Returns:
            A :class:`TemplateMatch` with the captured instance text and the asset-relative
            suffix, or ``None`` when ``path_expr`` is not under the template's instance root.

        Example:
            >>> path.match("/World/envs/env_3/Robot/base", "/World/envs/env_{}/Robot")
            TemplateMatch(instance='3', suffix='/base')
        """
        template = template.rstrip("/") or "/"
        if template.count("{}") != 1:
            raise ValueError(f"Clone destination template must contain exactly one '{{}}': {template!r}.")
        prefix, _, template_suffix = template.partition("{}")
        # the slot holds one segment's worth of text: a concrete id, or a wildcard standing for one.
        # A segment-safe wildcard is written as a character class, whose text contains a '/' that is
        # not a separator, so it is matched as a class rather than by the one-segment alternative.
        pattern = re.compile(re.escape(prefix) + r"(\[\^?[^]]*\][*+?]?|[^/]+)" + re.escape(template_suffix))
        matched = pattern.match(path_expr)
        if matched is None:
            return None
        suffix = path_expr[matched.end() :]
        if suffix and not suffix.startswith("/"):
            return None
        return TemplateMatch(matched.group(1), suffix)

    @staticmethod
    def get_root_worlds(plan: ClonePlan, path_expr: str) -> np.ndarray | None:
        """Return the destination worlds whose roots ``path_expr`` names.

        Args:
            plan: Host topology and naming template.
            path_expr: Destination path or expression, such as ``"/World/envs/env_.*"`` or ``"/World/envs/env_3"``.

        Returns:
            Ascending destination world IDs, dtype int32, or ``None`` when ``path_expr`` is not a world root
            of :attr:`ClonePlan.env_template` (for example a path below a root, or outside the template).

        Raises:
            ValueError: If ``path_expr`` has the form of a world root but names no world of the plan, such as
                ``env_99`` in a plan of four worlds.
        """
        matched = path.match(path_expr, plan.env_template)
        if matched is None or matched.suffix:
            return None
        num_worlds = len(plan.topology.world_prototype_layout)
        pattern = re.compile(matched.instance)
        worlds = np.fromiter((world for world in range(num_worlds) if pattern.fullmatch(str(world))), dtype=np.int32)
        if not len(worlds):
            raise ValueError(
                f"'{path_expr}' names environment '{matched.instance}', but the scene clones environments"
                f" 0 to {num_worlds - 1} ('{plan.env_template}')."
            )
        return worlds

    @staticmethod
    def relative_to(path: str, root: str) -> str | None:
        """Strip a concrete ``root`` prefix off ``path`` on a segment boundary.

        Unlike slicing or :meth:`str.removeprefix`, this returns ``None`` rather than a
        mid-segment remainder when ``path`` is not under ``root``.

        Args:
            path: Path to make relative.
            root: Concrete subtree root. A trailing slash is insignificant, and ``"/"`` is the
                root of every path.

        Returns:
            The suffix below ``root`` (starting with ``/``, or ``""`` when ``path`` equals
            ``root``), or ``None`` when ``path`` is not under ``root``.

        """
        root = root.rstrip("/") or "/"
        if path == root:
            return ""
        # "/" prefixes every path but contributes no segment of its own.
        prefix = "" if root == "/" else root
        if not path.startswith(prefix):
            return None
        suffix = path[len(prefix) :]
        return suffix if suffix.startswith("/") else None

    @classmethod
    def rebase(cls, path: str, src_root: str, dst_root: str) -> str:
        """Rebase ``path`` from one concrete root prefix onto another on a segment boundary.

        Unlike :meth:`str.replace`, this swaps only a boundary-aligned prefix and touches only
        the leading occurrence.

        Args:
            path: Path to rebase.
            src_root: Concrete source root prefix.
            dst_root: Concrete destination root prefix.

        Returns:
            The rebased path, or ``path`` unchanged when it is not under ``src_root``.
        """
        suffix = cls.relative_to(path, src_root)
        return path if suffix is None else (dst_root.rstrip("/") + suffix) or "/"


class query:
    """Batched numeric topology queries. Resolve declared paths separately with :class:`path`.

    All queries return ``(world_indices, world_starts)``. Indices are flat int32 values;
    starts are int64 offsets with shape [num_queries, num_worlds + 2], including shared world -1.
    For query q and world w, ``world_starts[q, w + 1 : w + 3]`` bounds its selected instances.
    Each row's first/last offset bounds the entire query. Repeated IDs retain separate results.

    NumPy queries allocate exact-sized results. Warp queries require resident int32 query IDs
    and preallocated ``out`` arrays on the topology's device; no upload or readback is implicit.
    Warm up before CUDA graph capture. For nonempty batches, the valid prefix ends at ``world_starts[-1, -1]``.
    If that required size exceeds capacity, starts are still reported but indices are left untouched:
    the caller must provide enough capacity for its selection domain, not consume a partial result.
    """

    @staticmethod
    def get_asset_prototype_world_index(
        topology: PrototypeWorldTopology,
        asset_prototype: int | np.ndarray | wp.array,
        *,
        out: tuple[np.ndarray, np.ndarray] | tuple[wp.array, wp.array] | None = None,
    ) -> tuple[np.ndarray, np.ndarray] | tuple[wp.array, wp.array]:
        """Return one world index per asset instance, retaining repeated memberships.

        Args:
            topology: Numeric topology with NumPy or Warp storage.
            asset_prototype: One integer (NumPy only), or a 1-D integer array of asset-prototype IDs.
            out: Optional NumPy outputs, required Warp outputs. See the namespace's result/capacity contract.

        Returns:
            Flat world indices and per-query world boundaries. A scalar is a batch of length one.
            Missing or unused asset IDs produce empty slices; shared instances use world -1.
        """
        return query._world_index(topology, asset_prototype, by_asset=True, unique=False, out=out)

    @staticmethod
    def get_asset_prototype_unique_world_index(
        topology: PrototypeWorldTopology,
        asset_prototype: int | np.ndarray | wp.array,
        *,
        out: tuple[np.ndarray, np.ndarray] | tuple[wp.array, wp.array] | None = None,
    ) -> tuple[np.ndarray, np.ndarray] | tuple[wp.array, wp.array]:
        """Return each world containing an asset once, independently for every requested asset.

        Args:
            topology: Numeric topology with NumPy or Warp storage.
            asset_prototype: One integer (NumPy only), or a 1-D integer array of asset-prototype IDs.
            out: Optional NumPy outputs, required Warp outputs. See the namespace's result/capacity contract.

        Returns:
            Flat world indices and per-query world boundaries, as in :meth:`query.get_asset_prototype_world_index`.
            Every world slice has length zero or one. Separate queries are not deduplicated together.
        """
        return query._world_index(topology, asset_prototype, by_asset=True, unique=True, out=out)

    @staticmethod
    def get_world_prototype_world_index(
        topology: PrototypeWorldTopology,
        world_prototype: int | np.ndarray | wp.array,
        *,
        out: tuple[np.ndarray, np.ndarray] | tuple[wp.array, wp.array] | None = None,
    ) -> tuple[np.ndarray, np.ndarray] | tuple[wp.array, wp.array]:
        """Return the destination worlds using each requested world prototype.

        Args:
            topology: Numeric topology with NumPy or Warp storage.
            world_prototype: One integer (NumPy only), or a 1-D integer array of world-prototype IDs.
                Index -1 selects the shared world, even when empty.
            out: Optional NumPy outputs, required Warp outputs. See the namespace's result/capacity contract.

        Returns:
            Flat world indices and per-query world boundaries, as in :meth:`query.get_asset_prototype_world_index`.
            Unused world prototypes produce empty slices.
        """
        return query._world_index(topology, world_prototype, by_asset=False, unique=True, out=out)

    @staticmethod
    def _world_index(
        topology: PrototypeWorldTopology,
        prototype_ids: int | np.ndarray | wp.array,
        *,
        by_asset: bool,
        unique: bool,
        out: tuple[np.ndarray, np.ndarray] | tuple[wp.array, wp.array] | None,
    ) -> tuple[np.ndarray, np.ndarray] | tuple[wp.array, wp.array]:
        num_worlds = len(topology.world_prototype_layout)
        if isinstance(topology.world_prototypes, np.ndarray):
            if isinstance(prototype_ids, wp.array):
                raise TypeError("Warp query IDs require to_warp(topology, device); queries do not transfer arrays.")
            prototype_ids = np.atleast_1d(prototype_ids)
            if prototype_ids.ndim != 1 or prototype_ids.dtype.kind not in "iu":
                raise TypeError("Topology queries require integer IDs; resolve expressions with cloner.path.")
            layout = np.r_[-1, topology.world_prototype_layout]
            if by_asset:
                prefix = np.zeros((len(prototype_ids), len(topology.world_prototypes) + 1), dtype=np.int64)
                np.cumsum(prototype_ids[:, None] == topology.world_prototypes, axis=1, out=prefix[:, 1:])
                counts = np.diff(prefix[:, topology.world_prototype_starts], axis=1)[:, layout + 1]
                if unique:
                    counts = counts > 0
            else:
                counts = prototype_ids[:, None] == layout
            starts = np.zeros((len(prototype_ids), num_worlds + 2), dtype=np.int64)
            starts[:, 1:] = counts
            np.cumsum(starts.ravel(), out=starts.ravel())
            indices = np.repeat(np.tile(np.arange(-1, num_worlds, dtype=np.int32), len(prototype_ids)), counts.ravel())
            if out is None:
                return indices, starts
            out[1][:] = starts
            if len(indices) <= len(out[0]):
                out[0][: len(indices)] = indices
        else:
            if out is None:
                raise ValueError("Warp queries require preallocated out=(world_indices, world_starts).")
            indices, starts = out
            if starts.shape != (len(prototype_ids), num_worlds + 2) or not starts.is_contiguous:
                raise ValueError("world_starts must be contiguous with shape [num_queries, num_worlds + 2].")
            arrays = topology.world_prototypes, topology.world_prototype_starts, topology.world_prototype_layout
            inputs = [*arrays, prototype_ids, by_asset, unique]
            wp.launch(_count_world_instances, starts.shape, inputs, [starts], device=starts.device)
            wp.utils.array_scan(starts.flatten(), starts.flatten())
            wp.launch(
                _fill_world_indices, (len(prototype_ids), num_worlds + 1), [starts, indices], device=starts.device
            )
        return out


@wp.kernel
def _count_world_instances(
    world_prototypes: wp.array(dtype=wp.int32),
    world_prototype_starts: wp.array(dtype=wp.int64),
    world_prototype_layout: wp.array(dtype=wp.int32),
    prototype_ids: wp.array(dtype=wp.int32),
    by_asset: bool,
    unique: bool,
    starts: wp.array2d(dtype=wp.int64),
):
    query, column = wp.tid()
    count = wp.int64(0)
    if column > 0:
        world_prototype = -1
        if column > 1:
            world_prototype = world_prototype_layout[column - 2]
        if by_asset:
            member = world_prototype_starts[world_prototype + 1]
            end = world_prototype_starts[world_prototype + 2]
            while member < end:
                if world_prototypes[member] == prototype_ids[query]:
                    count += wp.int64(1)
                member += wp.int64(1)
            if unique:
                count = wp.min(count, wp.int64(1))
        elif world_prototype == prototype_ids[query]:
            count = wp.int64(1)
    starts[query, column] = count


@wp.kernel
def _fill_world_indices(starts: wp.array2d(dtype=wp.int64), indices: wp.array(dtype=wp.int32)):
    query, world = wp.tid()
    # Never write a partial result or past capacity, including during graph replay.
    if starts[starts.shape[0] - 1, starts.shape[1] - 1] <= wp.int64(indices.shape[0]):
        index = starts[query, world]
        while index < starts[query, world + 1]:
            indices[index] = world - 1
            index += wp.int64(1)
