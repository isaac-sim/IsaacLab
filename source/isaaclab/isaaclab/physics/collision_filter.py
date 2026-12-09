# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Backend-neutral declaration and compilation of collision-filter semantics."""

from __future__ import annotations

import re
from dataclasses import MISSING
from typing import NamedTuple

from ..utils import configclass


@configclass
class CollisionGroupCfg:
    """Declarative membership and filtering rules for one collision group.

    Prim selectors are regular expressions matched against the entire prim path. A group filters
    collisions with the groups named by :attr:`filtered_groups`. When
    :attr:`invert_filtered_groups` is set, it instead filters collisions with every group not
    named by :attr:`filtered_groups`.
    """

    prim_path_exprs: tuple[str, ...] = MISSING
    """Whole-path regular expressions selecting collider prims in this group."""

    filtered_groups: tuple[str, ...] = ()
    """Names of collision groups used by this group's filtering rule."""

    invert_filtered_groups: bool = False
    """Whether :attr:`filtered_groups` is the allow-list rather than the deny-list."""

    def validate_config(self) -> None:
        """Reject a bare string, which would otherwise be read as a sequence of one-character names."""
        if isinstance(self.prim_path_exprs, str):
            raise TypeError("CollisionGroupCfg.prim_path_exprs must be a list or tuple of strings.")
        if isinstance(self.filtered_groups, str):
            raise TypeError("CollisionGroupCfg.filtered_groups must be a list or tuple of strings.")


class CompiledCollisionGroup(NamedTuple):
    """One collision group with compiled selectors and explicit exclusions."""

    selectors: tuple[re.Pattern[str], ...]
    """Whole-path selectors of the group's colliders."""

    filtered: frozenset[str | None]
    """Group names whose colliders this group does not collide with; ``None`` denotes an ungrouped collider."""


CollisionFilter = dict[str, CompiledCollisionGroup]
"""Compiled collision groups keyed by their declared names."""


def compile_collision_filter(groups: dict[str, CollisionGroupCfg], env_template: str) -> CollisionFilter:
    """Compile selectors and resolve inverted groups to explicit exclusions once.

    Args:
        groups: Declared collision groups keyed by name.
        env_template: Environment path template with one ``{}`` placeholder, substituted for ``{ENV_REGEX_NS}``.

    Returns:
        The compiled groups, in declaration order.

    Raises:
        ValueError: If a group filters a group that is not declared.
    """
    unknown = sorted({name for group in groups.values() for name in group.filtered_groups} - groups.keys())
    if unknown:
        raise ValueError(f"Collision filter references unknown groups: {', '.join(unknown)}.")
    env_regex_ns = env_template.format("[^/]+")
    policy = {}
    for name, group in groups.items():
        filtered = frozenset(group.filtered_groups)
        if group.invert_filtered_groups:
            filtered = frozenset((*groups, None)) - filtered
        selectors = tuple(re.compile(expr.replace("{ENV_REGEX_NS}", env_regex_ns)) for expr in group.prim_path_exprs)
        policy[name] = CompiledCollisionGroup(selectors, filtered)
    return policy


def collision_memberships(policy: CollisionFilter, prim_path: str) -> tuple[str, ...]:
    """Return every group whose selector fully matches *prim_path*."""
    return tuple(name for name, group in policy.items() if any(s.fullmatch(prim_path) for s in group.selectors))


def filters_collision(policy: CollisionFilter, first: tuple[str, ...], second: tuple[str, ...]) -> bool:
    """Return whether either membership set denies the symmetric pair."""
    return any(
        not policy[name].filtered.isdisjoint(others or (None,))
        for members, others in ((first, second), (second, first))
        for name in members
    )
