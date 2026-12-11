# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Deprecated post-cloning collision filtering."""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pxr import Usd


def filter_collisions(
    stage: Usd.Stage,
    physicsscene_path: str,
    collision_root_path: str,
    prim_paths: list[str],
    global_paths: list[str] = [],
) -> None:
    """Deprecated and ignored.

    .. deprecated::
        Cloned worlds are isolated during replication.

    :func:`~isaaclab.cloner.replicate` isolates cloned worlds while assembling them; assets declared
    outside the environment namespace in the clone plan collide with every world. Declare other
    collider relationships with :attr:`~isaaclab.scene.InteractiveSceneCfg.collision_filter`, or
    pass them to :class:`~isaaclab.cloner.ReplicateSession`.
    """
    warnings.warn(
        "isaaclab.cloner.filter_collisions() is deprecated and ignored; cloned worlds are isolated during replication.",
        DeprecationWarning,
        stacklevel=2,
    )
