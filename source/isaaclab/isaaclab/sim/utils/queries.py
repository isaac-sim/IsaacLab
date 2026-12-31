# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Utilities for querying the USD stage."""

from __future__ import annotations

import logging
import re
from collections.abc import Callable, Iterator
from typing import TYPE_CHECKING

from ... import cloner
from ...cloner.cloner_cfg import DEFAULT_ENV_TEMPLATE
from ..simulation_context import SimulationContext
from .stage import get_current_stage

if TYPE_CHECKING:
    from pxr import Sdf, Usd, UsdPhysics  # noqa: F401

logger = logging.getLogger(__name__)

_CHARACTER_CLASS = re.compile(r"\[\^?[^]]*\]")
"""Matches a regex character class, whose text may hold a ``/`` that is not a path separator."""

_SEGMENT_WILDCARD = re.compile(r"\[\^/\][*+]|\.\*")
"""Matches the ways an expression spells "anything within one path segment"."""


def path_expr_to_glob(path_expr: str) -> str:
    """Convert a prim path expression to the glob syntax the physics engines accept.

    Physics views take a glob, where ``*`` spans one path segment. The spellings supported by
    Isaac Lab's adapters -- ``.*`` and the segment-safe ``[^/]*`` / ``[^/]+`` -- map onto it.
    Other regular-expression constructs pass through unchanged; this function does not attempt
    to translate arbitrary Python regular expressions into globs.

    Args:
        path_expr: The prim path expression to convert.

    Returns:
        The equivalent glob.
    """
    return _SEGMENT_WILDCARD.sub("*", path_expr)


def get_next_free_prim_path(path: str, stage: Usd.Stage | None = None) -> str:
    """Gets a new prim path that doesn't exist in the stage given a base path.

    If the given path doesn't exist in the stage already, it returns the given path. Otherwise,
    it appends a suffix with an incrementing number to the given path.

    Args:
        path: The base prim path to check.
        stage: The stage to check. Defaults to the current stage.

    Returns:
        A new path that is guaranteed to not exist on the current stage

    Raises:
        ValueError: If the path is not a valid prim path string.

    Example:
        >>> import isaaclab.sim as sim_utils
        >>>
        >>> # given the stage: /World/Cube, /World/Cube_01.
        >>> # Get the next available path for /World/Cube
        >>> sim_utils.get_next_free_prim_path("/World/Cube")
        /World/Cube_02
    """
    from pxr import Sdf  # noqa: PLC0415

    # get current stage
    stage = get_current_stage() if stage is None else stage

    # validate and convert path
    if not Sdf.Path.IsValidPathString(path):
        raise ValueError(f"'{path}' is not a valid prim path")
    sdf_path = Sdf.Path(path)

    # ensure path is absolute
    corrected_path = sdf_path.MakeAbsolutePath(Sdf.Path.absoluteRootPath)
    if sdf_path != corrected_path:
        logger.warning(f"Path '{sdf_path}' auto-corrected to '{corrected_path}'.")
        sdf_path = corrected_path

    # prepend default prim if needed
    if stage.HasDefaultPrim():
        default_prim = stage.GetDefaultPrim()
        if default_prim and not (sdf_path.HasPrefix(default_prim.GetPath()) and sdf_path != default_prim.GetPath()):
            sdf_path = sdf_path.ReplacePrefix(Sdf.Path.absoluteRootPath, default_prim.GetPath())

    def _increment_path(path_str: str) -> str:
        match = re.search(r"_(\d+)$", path_str)
        if match:
            new_num = int(match.group(1)) + 1
            return re.sub(r"_(\d+)$", f"_{new_num:02d}", path_str)
        return path_str + "_01"

    path_string = sdf_path.pathString
    while stage.GetPrimAtPath(path_string).IsValid():
        path_string = _increment_path(path_string)

    return path_string


def get_first_matching_ancestor_prim(
    prim_path: str | Sdf.Path,
    predicate: Callable[[Usd.Prim], bool],
    stage: Usd.Stage | None = None,
) -> Usd.Prim | None:
    """Gets the first ancestor prim that passes the predicate function.

    This function walks up the prim hierarchy starting from the target prim and returns the first ancestor prim
    that passes the predicate function. This includes the prim itself if it passes the predicate.

    Args:
        prim_path: The path of the prim in the stage.
        predicate: The function to test the prims against. It takes a prim as input and returns a boolean.
        stage: The stage where the prim exists. Defaults to None, in which case the current stage is used.

    Returns:
        The first ancestor prim that passes the predicate. If no ancestor prim passes the predicate, it returns None.

    Raises:
        ValueError: If the prim path is not global (i.e: does not start with '/').
    """
    if stage is None:
        stage = get_current_stage()

    prim_path = str(prim_path)
    if not prim_path.startswith("/"):
        raise ValueError(f"Prim path '{prim_path}' is not global. It must start with '/'.")
    prim = stage.GetPrimAtPath(prim_path)
    if not prim.IsValid():
        raise ValueError(f"Prim at path '{prim_path}' is not valid.")

    ancestor_prim = prim
    while ancestor_prim and ancestor_prim.IsValid():
        if predicate(ancestor_prim):
            return ancestor_prim
        ancestor_prim = ancestor_prim.GetParent()
    return None


def get_first_matching_child_prim(
    prim_path: str | Sdf.Path,
    predicate: Callable[[Usd.Prim], bool],
    stage: Usd.Stage | None = None,
    traverse_instance_prims: bool = True,
) -> Usd.Prim | None:
    """Recursively get the first USD Prim at the path string that passes the predicate function.

    This function performs a breadth-first traversal of the prim hierarchy starting from
    :attr:`prim_path`, returning the first prim that satisfies the provided :attr:`predicate`.
    It optionally supports traversal through instance prims, which are normally skipped in standard USD
    traversals.

    USD instance prims are lightweight copies of prototype scene structures and are not included
    in default traversals unless explicitly handled. This function allows traversing into instances
    when :attr:`traverse_instance_prims` is set to :attr:`True`.

    .. versionchanged:: 2.3.0

        Added :attr:`traverse_instance_prims` to control whether to traverse instance prims.
        By default, instance prims are now traversed.

    Args:
        prim_path: The path of the prim in the stage.
        predicate: The function to test the prims against. It takes a prim as input and returns a boolean.
        stage: The stage where the prim exists. Defaults to None, in which case the current stage is used.
        traverse_instance_prims: Whether to traverse instance prims. Defaults to True.

    Returns:
        The first prim on the path that passes the predicate. If no prim passes the predicate, it returns None.

    Raises:
        ValueError: If the prim path is not global (i.e: does not start with '/').
    """
    from pxr import Usd  # noqa: PLC0415

    if stage is None:
        stage = get_current_stage()

    prim_path = str(prim_path)
    if not prim_path.startswith("/"):
        raise ValueError(f"Prim path '{prim_path}' is not global. It must start with '/'.")
    prim = stage.GetPrimAtPath(prim_path)
    if not prim.IsValid():
        raise ValueError(f"Prim at path '{prim_path}' is not valid.")

    # breadth-first search
    all_prims = [prim]
    while all_prims:
        child_prim = all_prims.pop(0)
        if predicate(child_prim):
            return child_prim
        if traverse_instance_prims:
            all_prims += child_prim.GetFilteredChildren(Usd.TraverseInstanceProxies())
        else:
            all_prims += child_prim.GetChildren()
    return None


def get_all_matching_child_prims(
    prim_path: str | Sdf.Path,
    predicate: Callable[[Usd.Prim], bool] = lambda _: True,
    depth: int | None = None,
    stage: Usd.Stage | None = None,
    traverse_instance_prims: bool = True,
    expected_num_matches: int | None = None,
) -> list[Usd.Prim]:
    """Performs a search starting from the root and returns all the prims matching the predicate.

    This function performs a breadth-first traversal of the prim hierarchy starting from
    :attr:`prim_path`, returning all prims that satisfy the provided :attr:`predicate`. It optionally
    supports traversal through instance prims, which are normally skipped in standard USD traversals.

    USD instance prims are lightweight copies of prototype scene structures and are not included
    in default traversals unless explicitly handled. This function allows traversing into instances
    when :attr:`traverse_instance_prims` is set to :attr:`True`.

    .. versionchanged:: 2.3.0

        Added :attr:`traverse_instance_prims` to control whether to traverse instance prims.
        By default, instance prims are now traversed.

    Args:
        prim_path: The root prim path to start the search from.
        predicate: The predicate that checks if the prim matches the desired criteria. It takes a prim as input
            and returns a boolean. Defaults to a function that always returns True.
        depth: The maximum depth for traversal, should be bigger than zero if specified.
            Defaults to None (i.e: traversal happens till the end of the tree).
        stage: The stage where the prim exists. Defaults to None, in which case the current stage is used.
        traverse_instance_prims: Whether to traverse instance prims. Defaults to True.
        expected_num_matches: Expected number of matching prims. If specified, a :class:`RuntimeError` is raised when
            the number of matches differs. Defaults to None, which disables count validation.

    Returns:
        A list containing all the prims matching the predicate.

    Raises:
        ValueError: If the prim path is not global (i.e: does not start with '/').
        ValueError: If :attr:`expected_num_matches` is negative.
        RuntimeError: If :attr:`expected_num_matches` is specified and the number of matches differs.
    """
    from pxr import Usd  # noqa: PLC0415

    if stage is None:
        stage = get_current_stage()

    prim_path = str(prim_path)
    if not prim_path.startswith("/"):
        raise ValueError(f"Prim path '{prim_path}' is not global. It must start with '/'.")
    prim = stage.GetPrimAtPath(prim_path)
    if not prim.IsValid():
        raise ValueError(f"Prim at path '{prim_path}' is not valid.")
    if depth is not None and depth <= 0:
        raise ValueError(f"Depth must be bigger than zero, got {depth}.")
    if expected_num_matches is not None and expected_num_matches < 0:
        raise ValueError(f"Expected number of matches must be non-negative, got {expected_num_matches}.")

    # breadth-first search over (prim, depth) pairs
    all_prims_queue = [(prim, 0)]
    output_prims = []
    while all_prims_queue:
        child_prim, current_depth = all_prims_queue.pop(0)
        if predicate(child_prim):
            output_prims.append(child_prim)
        if depth is None or current_depth < depth:
            if traverse_instance_prims:
                children = child_prim.GetFilteredChildren(Usd.TraverseInstanceProxies())
            else:
                children = child_prim.GetChildren()
            all_prims_queue += [(child, current_depth + 1) for child in children]

    if expected_num_matches is not None and len(output_prims) != expected_num_matches:
        matched = [prim.GetPath().pathString for prim in output_prims]
        predicate_name = getattr(predicate, "__name__", None)
        predicate_msg = ""
        if predicate_name is not None and predicate_name != "<lambda>":
            predicate_msg = f" matching predicate '{predicate_name}'"
        actual_num_matches = len(output_prims)
        raise RuntimeError(
            f"Expected {expected_num_matches} prims under '{prim_path}'{predicate_msg}, "
            f"found {actual_num_matches}: {matched}."
        )
    return output_prims


def find_first_matching_prim(prim_path_regex: str, stage: Usd.Stage | None = None) -> Usd.Prim | None:
    """Find the first matching prim in the stage based on input regex expression.

    The candidate set is identical to :func:`find_matching_prims`: all authored prims exposed by
    the stage, including inactive and undefined prims as well as instance proxies.

    Args:
        prim_path_regex: The regex expression for prim path.
        stage: The stage where the prim exists. Defaults to None, in which case the current stage is used.

    Returns:
        The first prim that matches input expression. If no prim matches, returns None.

    Raises:
        ValueError: If the prim path is not global (i.e: does not start with '/').
    """
    stage = get_current_stage() if stage is None else stage
    return next(_iter_matching_prims_in_subtree(prim_path_regex, stage.GetPseudoRoot()), None)


def split_path_expr(path_expr: str) -> list[str]:
    """Split a path expression on its separators, ignoring any inside a character class.

    ``str.split("/")`` cannot be used on an expression: a segment-safe wildcard is written
    ``[^/]``, whose text holds a ``/`` that is not a separator and would split the class in two.

    Args:
        path_expr: The path expression to split.

    Returns:
        The segments, as :meth:`str.split` would return them for a plain path.
    """
    # blank out classes at equal length so the separator offsets carry back to the original
    masked = _CHARACTER_CLASS.sub(lambda match: "\x00" * len(match.group()), path_expr)
    segments, start = [], 0
    for index, character in enumerate(masked):
        if character == "/":
            segments.append(path_expr[start:index])
            start = index + 1
    segments.append(path_expr[start:])
    return segments


def matches_path_expr_prefix(path_expr: str, prim_path: str) -> bool:
    """Return whether ``prim_path`` matches ``path_expr`` up to ``prim_path`` depth."""
    prefix_expr = "/".join(split_path_expr(path_expr)[: prim_path.count("/") + 1])
    return re.fullmatch(prefix_expr, prim_path) is not None


def _iter_matching_prims_in_subtree(prim_path_regex: str | re.Pattern[str], root_prim: Usd.Prim) -> Iterator[Usd.Prim]:
    """Yield full-path regex matches from an explicitly supplied subtree."""
    from pxr import Usd  # noqa: PLC0415

    if isinstance(prim_path_regex, str) and not prim_path_regex.startswith("/"):
        raise ValueError(f"Prim path '{prim_path_regex}' is not global. It must start with '/'.")
    pattern = re.compile(prim_path_regex)
    if not root_prim.IsValid():
        return
    predicate = Usd.TraverseInstanceProxies(Usd.PrimAllPrimsPredicate)
    for prim in Usd.PrimRange(root_prim, predicate):
        if pattern.fullmatch(prim.GetPath().pathString) is not None:
            yield prim


def find_matching_prims(prim_path_regex: str, stage: Usd.Stage | None = None) -> list[Usd.Prim]:
    """Find all the matching prims in the stage based on input regex expression.

    The expression is a plain Python regular expression matched against the *whole* prim path.
    Standard regex semantics apply: ``.`` matches any character including ``/``, so
    ``/World/Robot/.*`` selects every descendant at any depth, while ``[^/]+`` confines a
    wildcard to a single path segment. Every prim on the stage is tested; the expression does not
    imply a traversal root or depth limit. The traversal includes inactive and undefined prims
    as well as instance proxies.

    Args:
        prim_path_regex: The regex expression for prim path.
        stage: The stage where the prim exists. Defaults to None, in which case the current stage is used.

    Returns:
        A list of prims that match input expression.

    Raises:
        ValueError: If the prim path is not global (i.e: does not start with '/').
    """
    stage = get_current_stage() if stage is None else stage
    if prim_path_regex.startswith("/") and re.escape(prim_path_regex) == prim_path_regex:
        # a literal path names at most one prim; look it up instead of walking the stage
        prim = stage.GetPrimAtPath(prim_path_regex)
        return [prim] if prim.IsValid() else []
    return list(_iter_matching_prims_in_subtree(prim_path_regex, stage.GetPseudoRoot()))


def resolve_prim_path_mapping(
    source_path_regex: str,
    destination_path_expr: str,
    stage: Usd.Stage | None = None,
    *,
    suffix_regex: str = "",
) -> list[tuple[Usd.Prim, str, str]]:
    """Resolve matching prims and their source-to-destination root mapping.

    Source and destination share the relative hierarchy expression; the destination can
    additionally carry an environment selector or occurrence suffix. This is not an arbitrary
    regex-replacement API. Matching uses the whole-path Python regex semantics of
    :func:`find_matching_prims`. No clone plan is selected.

    Args:
        source_path_regex: Absolute source-root expression to match against the stage.
        destination_path_expr: Destination-root expression containing the same hierarchy expression.
        stage: Stage containing the source prims. Defaults to the current stage.
        suffix_regex: Descendant expression appended to the source expression, including its leading
            slash. May reference captures in ``source_path_regex``. Empty selects the source roots.

    Returns:
        A list of ``(matched_prim, concrete_source_root, resolved_destination_root)`` triples.
        Destination roots preserve their environment selector or ``{}`` slot. Duplicate
        source-prim/destination-path pairs are returned once, in first-match order.
        Returns an empty list when no prims match.
    """
    stage = get_current_stage() if stage is None else stage
    prefix = source_path_regex
    while re.escape(prefix) != prefix:
        prefix = prefix.rpartition("/")[0] or "/"
    expression = source_path_regex[len(prefix) :]
    sources = find_matching_prims(source_path_regex, stage)
    matches = {}
    for source in sources:
        source_path = source.GetPath().pathString
        target = destination_path_expr.replace(expression, source_path[len(prefix) :], 1)
        prims = (source,)
        if suffix_regex:
            # Keep source captures for suffix backreferences, but pin the source/descendant boundary.
            pattern = re.compile(f"(?:{source_path_regex})(?<=\\A{re.escape(source_path)}){suffix_regex}")
            prims = _iter_matching_prims_in_subtree(pattern, source)
        for prim in prims:
            path = prim.GetPath().pathString
            matches.setdefault((path, target + path[len(source_path) :]), (prim, source_path, target))
    return list(matches.values())


def resolve_matching_prims_from_source(
    path_expr: str,
    predicate: Callable[[Usd.Prim], bool] | None = None,
    expected_num_matches: int | None = None,
    env_regex_ns: str = DEFAULT_ENV_TEMPLATE.format("[^/]+"),
    raise_if_no_matches: bool = True,
    traverse_instance_prims: bool = True,
) -> list[tuple[Usd.Prim, str]]:
    """Resolve matching prims from a single(source) instance when multiple instances are present.

    The returned prims come from the stage source instance, while each destination expression
    keeps the multi-instance pattern that callers can pass to simulation views. Each source
    prim appears once, in first-match order, even when matching ancestor subtrees overlap.
    Uniqueness is resolved here before counting matches, rather than by individual callers.

    Args:
        path_expr: Prim path expression to resolve. It may contain regex wildcards.
        predicate: Optional descendant filter; returned expressions include the matching descendant suffix.
        expected_num_matches: Optional exact count of unique source prims.
        env_regex_ns: Namespace pattern that marks one instance root when no clone plan applies.
        raise_if_no_matches: Whether to raise if no prim matches ``path_expr``. Defaults to True.
        traverse_instance_prims: Whether to traverse instance prims when applying ``predicate``.

    Returns:
        A list of ``(source_prim, destination_expr)`` pairs. Empty only when
        ``raise_if_no_matches`` is False.

    Raises:
        RuntimeError: If no prim matches ``path_expr`` and ``raise_if_no_matches`` is True.
    """
    stage = get_current_stage()
    sim = SimulationContext.from_stage(stage)
    plan = sim.get_clone_plan() if sim is not None else None
    matches = []
    # Only replicated memberships can remap a path. The first slice contains shared assets.
    if plan is not None and plan.topology.world_prototype_starts[-1] > plan.topology.world_prototype_starts[1]:
        sources = cloner.path.get_asset_prototype_paths(plan)
        templates, starts, worlds, world_starts = cloner.path.get_world_prototype_asset_templates(
            plan, include_world_indices=True
        )
        for group in range(1, len(starts) - 1):
            targets = worlds[world_starts[group] : world_starts[group + 1]]
            for index in range(starts[group], starts[group + 1]):
                matched = cloner.path.match(path_expr, templates[index])
                if matched is not None and any(re.fullmatch(matched.instance, str(world)) for world in targets):
                    matches.append((index, matched))
    if matches:
        index, matched = min(matches, key=lambda item: len(item[1].suffix))
        source_path, destination = sources[plan.topology.world_prototypes[index]], templates[index]
        # Keep a literal instance; normalize wildcards to the segment form the glob conversion handles.
        literal = re.escape(matched.instance) == matched.instance
        dest_expr = destination.format(matched.instance if literal else "[^/]+")
        results = [
            (prim, destination + prim.GetPath().pathString[len(root) :])
            for prim, root, destination in resolve_prim_path_mapping(
                source_path, dest_expr, stage, suffix_regex=matched.suffix
            )
        ]
    else:
        # No clone plan, or ``path_expr`` is not owned by any plan row. Resolve from the stage
        # in two phases (mirroring the clone-plan branch above): (1) locate ONE instance root to
        # search from, (2) collect the bodies of interest within just that instance and map each
        # back to the multi-instance pattern. Phase 1 stops at the first match and phase 2 walks
        # under a concrete instance prefix, so only a single instance subtree is traversed.
        segments = split_path_expr(path_expr.strip("/"))
        ns_segments = split_path_expr(env_regex_ns.strip("/"))
        # Instance ("env") boundary. Assume the standard namespace ``env_regex_ns`` and put the
        # boundary at its depth when ``path_expr`` sits under it -- literal ns segments must
        # match, wildcard ns segments (e.g. ``env_.*``) accept any segment. Otherwise fall back
        # to the first regex segment of ``path_expr`` (treat the first ``.*`` as the env id),
        # covering ad-hoc roots like ``/World/Table_.*/Object``. A layout the fallback would
        # mis-split (e.g. multiple wildcard levels) must pass ``env_regex_ns``.
        under_ns = len(segments) >= len(ns_segments) and all(
            ns_seg == seg or not ns_seg.isidentifier() for ns_seg, seg in zip(ns_segments, segments)
        )
        if under_ns:
            instance_seg = len(ns_segments) - 1
        else:
            instance_seg = next((i for i, seg in enumerate(segments) if not seg.isidentifier()), None)
        if instance_seg is None:
            # a concrete path names its single prim, mapped to itself; do not scan the stage for it
            prim = stage.GetPrimAtPath(path_expr)
            results = [(prim, prim.GetPath().pathString)] if prim.IsValid() else []
        elif (first := find_first_matching_prim(path_expr, stage)) is None:
            results = []
        else:
            instance_expr = "/" + "/".join(segments[: instance_seg + 1])
            match_segments = first.GetPath().pathString.strip("/").split("/")
            instance_root = "/" + "/".join(match_segments[: instance_seg + 1])
            trailing = segments[instance_seg + 1 :]
            walk_root = instance_root + ("/" + "/".join(trailing) if trailing else "")
            prims = _iter_matching_prims_in_subtree(walk_root, first.GetStage().GetPrimAtPath(instance_root))
            results = [(prim, instance_expr + prim.GetPath().pathString[len(instance_root) :]) for prim in prims]
    if predicate is not None:
        # Whole-path regexes can select both a prim and its ancestors; their descendant sets overlap.
        unique_matches = {}
        for source, dest in results:
            source_path = source.GetPath().pathString
            children = get_all_matching_child_prims(
                source_path, predicate, traverse_instance_prims=traverse_instance_prims
            )
            for child in children:
                child_path = child.GetPath().pathString
                unique_matches.setdefault(child_path, (child, dest + child_path[len(source_path) :]))
        results = list(unique_matches.values())

    if expected_num_matches is not None and len(results) != expected_num_matches:
        raise RuntimeError(f"Expected {expected_num_matches} prims at '{path_expr}', found {len(results)}.")
    if raise_if_no_matches and not results:
        raise RuntimeError(f"No prim found at '{path_expr}'.")
    return results


def find_matching_prim_paths(prim_path_regex: str, stage: Usd.Stage | None = None) -> list[str]:
    """Find all the matching prim paths in the stage based on input regex expression.

    Args:
        prim_path_regex: The regex expression for prim path.
        stage: The stage where the prim exists. Defaults to None, in which case the current stage is used.

    Returns:
        A list of prim paths that match input expression.

    Raises:
        ValueError: If the prim path is not global (i.e: does not start with '/').
    """
    return [prim.GetPath().pathString for prim in find_matching_prims(prim_path_regex, stage)]


def find_global_fixed_joint_prim(
    prim_path: str | Sdf.Path, check_enabled_only: bool = False, stage: Usd.Stage | None = None
) -> UsdPhysics.Joint | None:
    """Find the fixed joint prim under the specified prim path that connects the target to the simulation world.

    A joint is a connection between two bodies. A fixed joint is a joint that does not allow relative motion
    between the two bodies. When a fixed joint has only one target body, it is considered to attach the body
    to the simulation world.

    Fixed joints on the prim itself or below it are recognized as world attachments using
    :func:`_is_world_fixed_joint`, including joints whose world endpoint targets a non-rigid Xform.
    For compatibility with assets using generic joint schemas, joints at or below the prim with an empty body
    target are also returned. If no such joint prim exists, this function returns None.

    Args:
        prim_path: The prim path to search for the fixed joint prim.
        check_enabled_only: Whether to consider only enabled fixed joints. Defaults to False.
            If False, then all joints (enabled or disabled) are considered.
        stage: The stage where the prim exists. Defaults to None, in which case the current stage is used.

    Returns:
        The fixed joint prim that attaches the prim to the world. If no such joint prim exists, it returns None.

    Raises:
        ValueError: If the prim path is not global (i.e: does not start with '/').
        ValueError: If the prim path does not exist on the stage.
    """
    from pxr import Usd, UsdPhysics  # noqa: PLC0415

    if stage is None:
        stage = get_current_stage()

    prim_path = str(prim_path)
    # check prim path is global
    if not prim_path.startswith("/"):
        raise ValueError(f"Prim path '{prim_path}' is not global. It must start with '/'.")
    prim = stage.GetPrimAtPath(prim_path)
    if not prim.IsValid():
        raise ValueError(f"Prim at path '{prim_path}' is not valid.")

    # note: some assets author fixed joints with the generic "Joint" schema, so every joint is checked
    # and a joint missing one of its two body targets is taken to attach the asset to the world.
    for child_prim in Usd.PrimRange(prim):
        joint_prim = UsdPhysics.Joint(child_prim)
        if not joint_prim:
            continue
        if check_enabled_only and not joint_prim.GetJointEnabledAttr().Get():
            continue
        if (
            not joint_prim.GetBody0Rel().GetTargets()
            or not joint_prim.GetBody1Rel().GetTargets()
            or _is_world_fixed_joint(child_prim)
        ):
            return joint_prim
    return None


def _is_world_fixed_joint(prim: Usd.Prim) -> bool:
    """Check whether a prim is a fixed joint that attaches a rigid body to the simulation world.

    One body target of the joint must be a rigid body or a prim under one. The other side counts as the world when
    its body target is empty or names no prim, or when neither the target nor an ancestor is a rigid body or a
    collider. A collider without a rigid-body ancestor is a static body, not the world.

    Args:
        prim: The USD prim to check.

    Returns:
        True if the prim is a fixed joint between a rigid body and the world.
    """
    from pxr import UsdPhysics  # noqa: PLC0415

    # a plain UsdPhysics.Joint is a free D6 joint, so it is excluded on purpose, unlike in the subtree search
    if not prim.IsA(UsdPhysics.FixedJoint):
        return False
    joint = UsdPhysics.FixedJoint(prim)
    stage = prim.GetStage()

    def resolve(rel: Usd.Relationship) -> str:
        """Resolve a body relationship of the joint to ``"body"``, ``"static"`` or ``"world"``."""
        targets = rel.GetTargets()
        if not targets or not stage.GetPrimAtPath(targets[0]):
            return "world"
        if get_first_matching_ancestor_prim(targets[0], lambda p: p.HasAPI(UsdPhysics.RigidBodyAPI), stage=stage):
            return "body"
        if get_first_matching_ancestor_prim(targets[0], lambda p: p.HasAPI(UsdPhysics.CollisionAPI), stage=stage):
            return "static"
        return "world"

    return sorted((resolve(joint.GetBody0Rel()), resolve(joint.GetBody1Rel()))) == ["body", "world"]


def get_body_colliders(body: Usd.Prim) -> list[Usd.Prim]:
    """Get the colliders a rigid body owns, excluding those of the rigid bodies nested below it.

    Args:
        body: The rigid body prim.

    Returns:
        The prims with a collision API in the body's subtree, in traversal order.
    """
    from pxr import Usd, UsdPhysics  # noqa: PLC0415

    colliders = []
    prims = iter(Usd.PrimRange(body, Usd.TraverseInstanceProxies()))
    for prim in prims:
        if prim != body and prim.HasAPI(UsdPhysics.RigidBodyAPI):
            prims.PruneChildren()
        elif prim.HasAPI(UsdPhysics.CollisionAPI):
            colliders.append(prim)
    return colliders


def has_deformable_body_api(prim: Usd.Prim) -> bool:
    """Check whether a deformable body API schema is applied on the prim.

    Uses :meth:`Usd.PrimTypeInfo.GetAppliedAPISchemas` so that token-authored schemas
    (e.g. Newton's unregistered ``PhysicsDeformableBodyAPI``) are detected in addition
    to registered applied schemas.

    Args:
        prim: The USD prim to check.

    Returns:
        True if a deformable body API is applied.
    """
    applied_schemas = prim.GetPrimTypeInfo().GetAppliedAPISchemas()
    return "OmniPhysicsDeformableBodyAPI" in applied_schemas or "PhysicsDeformableBodyAPI" in applied_schemas


def has_deformable_curve_api(prim: Usd.Prim) -> bool:
    """Check whether a deformable curve (cable) API schema is applied on the prim.

    Uses :meth:`Usd.PrimTypeInfo.GetAppliedAPISchemas` so that token-authored schemas
    (e.g. Newton's unregistered ``PhysicsCurvesDeformableSimAPI``) are detected in addition
    to registered applied schemas.

    Args:
        prim: The USD prim to check.

    Returns:
        True if a deformable curve API is applied.
    """
    return "PhysicsCurvesDeformableSimAPI" in prim.GetPrimTypeInfo().GetAppliedAPISchemas()
