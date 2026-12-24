# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Resolve symbolic articulation ordering conventions to names."""

from __future__ import annotations

import logging
import re
from collections import Counter
from collections.abc import Sequence
from typing import TYPE_CHECKING, Literal

from .ordering import (
    ArticulationOrderingConvention,
    _validate_articulation_names,
    parse_articulation_ordering_convention,
)

if TYPE_CHECKING:
    from pxr import Usd

    from .base_articulation import BaseArticulation

logger = logging.getLogger(__name__)


def _relative_body_paths(asset_expr: str, labels: Sequence[str]) -> tuple[str, ...]:
    """Resolve one concrete asset prefix for all links of the view's first instance."""
    root = labels[0]
    while root and not re.fullmatch(asset_expr, root):
        root = root.rpartition("/")[0]
    if not root or any(label != root and not label.startswith(root + "/") for label in labels):
        raise ValueError(f"Body labels {labels} do not share an asset root matching {asset_expr!r}")
    return tuple("." + label[len(root) :] for label in labels)


def _body_ordering_keys(paths: Sequence[str], native: Sequence[str] | None = None) -> tuple[str, ...]:
    """Use a path wherever a leaf alone cannot identify a body."""
    leaves = [path.rsplit("/", 1)[-1] for path in paths]
    counts = Counter(leaves)
    names = native if native is not None else leaves
    return tuple(path if counts[leaf] > 1 else name for path, leaf, name in zip(paths, leaves, names, strict=True))


def _schema_name(prim: Usd.Prim, kind: Literal["joint", "body"]) -> str:
    """Respect robot-schema override precedence on each axis."""
    attrs = ("isaac:NameOverride", "isaac:nameOverride")
    for attr in attrs if kind == "joint" else reversed(attrs):
        if value := prim.GetAttribute(attr).Get():
            return str(value)
    return prim.GetName()


def _backend_names(articulation: BaseArticulation, kind: Literal["joint", "body"]) -> tuple[str, ...]:
    """Return the unique keys for one solver axis, qualifying only ambiguous body names."""
    if kind == "joint":
        names = articulation.backend_joint_names
    elif kind == "body":
        names = articulation.backend_body_names
        if (paths := getattr(articulation, "_body_paths", None)) is not None:
            return _body_ordering_keys(paths, names)
    else:
        raise ValueError(f"kind must be 'joint' or 'body'; got {kind!r}.")
    return _validate_articulation_names(names, parameter_name=f"Articulation backend_{kind}_names")


def _robot_schema_names(
    articulation: BaseArticulation, kind: Literal["joint", "body"], backend_names: tuple[str, ...]
) -> tuple[str, ...]:
    """Expand nested robot relationships in authored order, ignoring non-articulation targets."""
    from ...sim.utils.queries import resolve_matching_prims_from_source  # noqa: PLC0415

    cfg = articulation.cfg
    matches = resolve_matching_prims_from_source(cfg.prim_path, expected_num_matches=1)
    if not matches:
        raise NotImplementedError("source asset prim is unavailable")
    asset = matches[0][0]
    stage = asset.GetStage()
    root = str(asset.GetPath())
    candidates = [asset]
    if cfg.articulation_root_prim_path:
        if prim := stage.GetPrimAtPath(root + cfg.articulation_root_prim_path):
            candidates.append(prim)

    relationship = "isaac:physics:robotJoints" if kind == "joint" else "isaac:physics:robotLinks"
    qualified = {root + key[1:]: key for key in backend_names if key.startswith("./")}
    unresolved = []
    visited = set()

    def expand(prim: Usd.Prim):
        for path in prim.GetRelationship(relationship).GetTargets():
            target = stage.GetPrimAtPath(path)
            if not target:
                logger.warning("Ignoring unresolvable '%s' target '%s' on '%s'.", relationship, path, prim.GetPath())
                unresolved.append(str(path))
                continue
            if path in visited:
                raise ValueError(f"Duplicate '{relationship}' target '{path}' authored on '{prim.GetPath()}'.")
            visited.add(path)
            if target.GetRelationship(relationship).GetTargets():
                yield from expand(target)
            else:
                yield qualified.get(str(path)) or _schema_name(target, kind)

    expected = set(backend_names)
    best = ()
    for prim in candidates:
        visited.clear()
        names = tuple(expand(prim))
        filtered = tuple(name for name in names if name in expected)
        if len(filtered) == len(expected) and set(filtered) == expected:
            return filtered
        if len(names) > len(best):
            best = names
    if unresolved:
        raise NotImplementedError(f"Unresolved relationship targets: {unresolved}")
    if not best:
        raise NotImplementedError(f"no '{relationship}' relationship authored")
    missing, extra = sorted(expected - set(best)), sorted(set(best) - expected)
    raise NotImplementedError(f"incomplete permutation (missing={missing}, extra={extra})")


def _match_backend_joint_name_spellings(names: Sequence[str], backend_names: Sequence[str]) -> tuple[str, ...]:
    """Translate Newton multi-DoF separators only when the mapping is one-to-one."""
    if set(names) == set(backend_names):
        return tuple(names)
    by_dof = {name.replace(":", "_"): name for name in backend_names}
    if len(by_dof) != len(backend_names):
        return tuple(names)
    matched = tuple(by_dof.get(name.replace(":", "_"), name) for name in names)
    return matched if len(matched) == len(by_dof) and set(matched) == set(backend_names) else tuple(names)


def _usd_ordering(
    articulation: BaseArticulation, convention: ArticulationOrderingConvention
) -> dict[str, tuple[str, ...]]:
    """Build one prototype for both axes. Newton uses DFS, PhysX visits the joint tree breadth first."""
    physx = convention is ArticulationOrderingConvention.PHYSX
    cfg = articulation.cfg
    prim_path = cfg.prim_path

    try:
        from newton import JointType, ModelBuilder, solvers  # noqa: PLC0415
        from newton._src.usd.schemas import SchemaResolverNewton, SchemaResolverPhysx  # noqa: PLC0415
        from newton.selection import ArticulationView  # noqa: PLC0415

        from pxr import UsdGeom, UsdPhysics  # noqa: PLC0415

        from ...sim.utils.queries import path_expr_to_glob, resolve_matching_prims_from_source  # noqa: PLC0415
        from ...sim.utils.stage import get_current_stage  # noqa: PLC0415
    except ModuleNotFoundError as exc:
        missing_module = exc.name or ""
        if missing_module not in {"newton", "pxr"} and not missing_module.startswith(("newton.", "pxr.")):
            raise
        raise NotImplementedError(f"'{missing_module}' module is not installed") from exc

    stage = get_current_stage()
    if stage is None:
        raise NotImplementedError("no current USD stage is available")

    source_asset_matches = resolve_matching_prims_from_source(prim_path, expected_num_matches=1)
    if not source_asset_matches:
        raise NotImplementedError(f"source asset prim matching '{prim_path}' was not found")
    source_asset_path = str(source_asset_matches[0][0].GetPath())

    articulation_root_prim_path = cfg.articulation_root_prim_path
    if articulation_root_prim_path is not None:
        source_articulation_path = path_expr_to_glob(source_asset_path + articulation_root_prim_path)
    else:

        def has_articulation_root_api(prim) -> bool:
            return bool(prim.HasAPI(UsdPhysics.ArticulationRootAPI))

        source_root_matches = resolve_matching_prims_from_source(
            prim_path,
            predicate=has_articulation_root_api,
            expected_num_matches=1,
        )
        if not source_root_matches:
            raise NotImplementedError("no prim with ArticulationRootAPI was found under the source asset")
        source_articulation_path = str(source_root_matches[0][0].GetPath())

    builder = ModelBuilder(up_axis=UsdGeom.GetStageUpAxis(stage))
    solvers.SolverMuJoCo.register_custom_attributes(builder)
    builder.add_usd(
        stage,
        root_path=source_asset_path,
        load_visual_shapes=False,
        skip_mesh_approximation=True,
        schema_resolvers=[SchemaResolverNewton(), SchemaResolverPhysx()],
        joint_ordering="bfs" if physx else "dfs",
        bodies_follow_joint_ordering=True,
        allow_unsafe_torch_checkpoints=True,
    )
    model = builder.finalize(device="cpu")
    view = ArticulationView(
        model,
        source_articulation_path,
        verbose=False,
        exclude_joint_types=[JointType.FREE, JointType.FIXED],
    )
    if not physx:
        return {"joint": tuple(view.joint_dof_names), "body": _relative_body_paths(source_asset_path, view.link_labels)}

    # Newton's "bfs" starts at the joint-direction root and visits child links by joint prim path. PhysX roots the
    # tree at the root-API body, else at the body jointed to the world, else at the graph center, and visits the
    # links next to each link by joint type, then joint prim path. The center is not emulated for ties, nested
    # bodies or loops.
    rank = {JointType.FIXED: 0, JointType.REVOLUTE: 1, JointType.PRISMATIC: 2, JointType.BALL: 3}
    parent, child, joint_type = (a.numpy().tolist() for a in (model.joint_parent, model.joint_child, model.joint_type))
    index = int(view.articulation_ids.numpy().flat[0])
    start, end = (int(a.numpy()[index]) for a in (model.articulation_start, model.articulation_end))
    joints = sorted(
        (joint for joint in range(start, end) if joint_type[joint] != JointType.FREE),
        key=lambda joint: (rank.get(joint_type[joint], len(rank)), model.joint_label[joint]),
    )
    world_joints = {child[joint]: joint for joint in joints if parent[joint] < 0}
    links: dict[int, list[tuple[int, int]]] = {}
    for joint in joints:
        if parent[joint] >= 0:
            links.setdefault(parent[joint], []).append((joint, child[joint]))
            links.setdefault(child[joint], []).append((joint, parent[joint]))

    def breadth_first(root: int) -> list[tuple[int, int, int | None]]:
        """Return ``(body, depth, joint to its parent)`` in PhysX visit order."""
        visits, visited = [(root, 0, world_joints.get(root))], {root}
        for body, depth, _ in visits:
            for joint, other in links.get(body, ()):
                if other not in visited:
                    visited.add(other)
                    visits.append((other, depth + 1, joint))
        return visits

    def unsupported(reason: str) -> NotImplementedError:
        return NotImplementedError(
            f"Cannot resolve the \"physx\" order of '{source_articulation_path}' on this backend: {reason}, which"
            " the OVPhysX emulation does not cover. Set joint_ordering and body_ordering to explicit name lists"
            " instead."
        )

    if model.articulation_label[index] in model.body_label:
        root = model.body_label.index(model.articulation_label[index])
    elif world_joints:
        root = next(iter(world_joints))
    else:
        bodies = list(dict.fromkeys(b for joint in joints for b in (parent[joint], child[joint]) if b >= 0))
        radius = {body: breadth_first(body)[-1][1] for body in bodies or [child[start]]}
        centers = [body for body in radius if radius[body] == min(radius.values())]
        labels = [model.body_label[body] for body in radius]
        if len(centers) > 1:
            raise unsupported("two bodies tie as its graph center")
        if any(other.startswith(f"{label}/") for label in labels for other in labels):
            raise unsupported("its bodies are nested in each other")
        if any(parent[j] in radius and child[j] in radius for j in range(len(parent)) if not start <= j < end):
            raise unsupported("it has loop-closing joints")
        root = centers[0]
    visits = breadth_first(root)
    joint_rank = {model.joint_label[j].rsplit("/", 1)[-1]: i for i, (_, _, j) in enumerate(visits) if j is not None}
    labels = [model.body_label[body] for body, _, _ in visits]
    joint_names = articulation.backend_joint_names
    missing_joints = {name.split(":")[0] for name in joint_names} - joint_rank.keys()
    if missing_joints or len(labels) != len(articulation.backend_body_names):
        raise unsupported("some of its joints or bodies are not reached from its root")
    return {
        "joint": tuple(sorted(joint_names, key=lambda name: joint_rank[name.split(":")[0]])),
        "body": _relative_body_paths(source_asset_path, labels),
    }


def get_articulation_name_ordering(
    articulation: BaseArticulation,
    convention: str | ArticulationOrderingConvention,
    kind: Literal["joint", "body"],
) -> tuple[str, ...]:
    """Return joint or body keys in PhysX, MJWarp or authored robot-schema order.

    Repeated body names use their asset-relative paths. Native conventions reuse the
    solver order. Cross-backend discovery validates both axes before caching the result.
    """
    native = _backend_names(articulation, kind)
    order = parse_articulation_ordering_convention(convention)
    if order is None or order.value in getattr(articulation, "__backend_native_orderings__", ()):
        return native

    cache = articulation._ordering_convention_name_cache
    cached = cache.get((order, kind))
    if cached is not None and len(cached) == len(native) and set(cached) == set(native):
        return cached

    schema = order is ArticulationOrderingConvention.ROBOT_SCHEMA
    try:
        if schema:
            cache[order, kind] = _robot_schema_names(articulation, kind, native)
            return cache[order, kind]

        resolved = _usd_ordering(articulation, order)
        joints = _backend_names(articulation, "joint")
        bodies = _backend_names(articulation, "body")
        resolved["joint"] = _match_backend_joint_name_spellings(resolved["joint"], joints)
        resolved["body"] = _body_ordering_keys(resolved["body"])
        valid = {}
        for label, expected in (("joint", joints), ("body", bodies)):
            names = resolved[label]
            if len(names) == len(expected) and set(names) == set(expected):
                valid[label] = names
            elif label == kind:
                missing, extra = sorted(set(expected) - set(names)), sorted(set(names) - set(expected))
                raise NotImplementedError(
                    f"{kind} names are not a complete permutation (missing={missing}, extra={extra})"
                )
        if len(valid) == 2:
            cache.update(((order, label), names) for label, names in valid.items())
        return valid[kind]
    except NotImplementedError as exc:
        source = "robot_schema" if schema else f"{order.value}_usd_builder"
        raise NotImplementedError(
            f"Unable to resolve '{order.value}' {kind} ordering for active backend '{articulation.__backend_name__}'. "
            f"Set ArticulationCfg.{kind}_ordering to an explicit {kind}-name permutation or None. {source}: {exc}"
        ) from exc
