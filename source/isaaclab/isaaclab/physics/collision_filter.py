# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Backend-neutral compilation of declarative collision-filter semantics."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..scene import CollisionGroupCfg


CollisionFilter = dict[str, tuple[tuple[re.Pattern[str], ...], frozenset[str | None]]]
"""Group selectors and excluded group names; None denotes an ungrouped collider."""


def compile_collision_filter(groups: dict[str, CollisionGroupCfg], env_template: str) -> CollisionFilter:
    """Compile selectors and resolve inverted groups to explicit exclusions once."""
    env_regex_ns = env_template.format("[^/]+")
    return {
        name: (
            tuple(re.compile(selector.replace("{ENV_REGEX_NS}", env_regex_ns)) for selector in group.prim_path_exprs),
            frozenset(groups.keys() | {None}) - frozenset(group.filtered_groups)
            if group.invert_filtered_groups
            else frozenset(group.filtered_groups),
        )
        for name, group in groups.items()
    }


def collision_memberships(policy: CollisionFilter, prim_path: str) -> tuple[str, ...]:
    """Return every group whose selector fully matches *prim_path*."""
    return tuple(
        name
        for name, (selectors, _) in policy.items()
        if any(selector.fullmatch(prim_path) is not None for selector in selectors)
    )


def filters_collision(policy: CollisionFilter, first: tuple[str, ...], second: tuple[str, ...]) -> bool:
    """Return whether either membership set denies the symmetric pair."""
    for members, others in ((first, second), (second, first)):
        for name in members:
            _, excluded = policy[name]
            if not excluded.isdisjoint(others or (None,)):
                return True
    return False
