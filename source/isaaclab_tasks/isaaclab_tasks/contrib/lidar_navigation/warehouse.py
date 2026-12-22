# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Procedural warehouse and mobile base for scan-driven navigation."""

from __future__ import annotations

from collections import defaultdict
from typing import TYPE_CHECKING

import isaaclab.sim as sim_utils

if TYPE_CHECKING:
    from pxr import Usd


# Environment-local footprints [m]: center x, center y, length, width. The aisle runs along +X.
RACKS = ((10.0, -2.6, 22.0, 1.0), (10.0, 2.6, 22.0, 1.0))
AISLE_START_X = min(x - length / 2 for x, _, length, _ in RACKS)
AISLE_HALF_WIDTH = min(abs(y) - width / 2 for _, y, _, width in RACKS)
BLOCKERS = (
    (3.0, -1.0, 0.8, 2.2),
    (6.4, 1.0, 0.6, 2.2),
    (9.8, -1.0, 0.9, 2.2),
    (13.2, 1.0, 0.8, 2.2),
    (16.6, -1.0, 0.6, 2.2),
    (20.0, 0.8, 0.9, 2.6),
)
EXIT_X = 22.0
"""Distance from the starting pose to the loading bay [m]."""

_BLUE = (0.018, 0.085, 0.25)
_YELLOW = (0.95, 0.52, 0.012)
_DARK = (0.014, 0.018, 0.03)
_WHITE = (0.88, 0.91, 0.94)
_KRAFT = (0.48, 0.245, 0.095)
_WOOD = (0.24, 0.105, 0.035)
_ORANGE = (0.8, 0.14, 0.015)


@sim_utils.clone
def spawn_warehouse(
    prim_path: str, cfg: sim_utils.SpawnerCfg, translation=None, orientation=None, **kwargs
) -> Usd.Prim:
    """Batch static boxes by material before cloning so rack detail adds no physics bodies."""
    # Trimesh imports SciPy, which must stay out of pre-launch task discovery.
    import trimesh

    root = sim_utils.create_prim(prim_path, translation=translation, orientation=orientation)
    parts = defaultdict(list)

    def box(color, center, size):
        parts[color].append(trimesh.creation.box(extents=size).apply_translation(center))

    box((0.105, 0.13, 0.155), (11, 0, -0.06), (38, 28, 0.12))
    for joint in range(-7, 30, 3):
        box(_DARK, (joint, 0, 0.0005), (0.014, 28, 0.001))
    for sign in (-1, 1):
        box(_YELLOW, (10, sign * 1.92, 0.002), (23, 0.08, 0.004))
        box(_YELLOW, (10, sign * 3.28, 0.002), (23, 0.08, 0.004))
        for x in range(-2, 25, 3):
            box(_WHITE, (x, sign * 4.8, 0.002), (0.07, 2.8, 0.004))
        box(_WHITE, (23.5, sign * 1.96, 0.002), (3, 0.08, 0.004))
    box((0.012, 0.31, 0.21), (23.5, 0, 0.001), (3, 3.84, 0.002))
    box(_WHITE, (EXIT_X, 0, 0.003), (0.1, 4, 0.004))

    for x, y, length, width in RACKS:
        # Continuous blue kick plates close off the shelves at scan height.
        box(_BLUE, (x, y, 0.31), (length, width, 0.62))
        for level in (0.62, 1.27):
            box(_ORANGE, (x, y, level), (length, width, 0.08))
        # Keep the outer faces of the end posts inside the collision footprint.
        post_size = 0.08
        num_bays = 11
        pitch = (length - post_size) / num_bays
        first_post = x - (length - post_size) / 2
        edges = (y - (width - post_size) / 2, y + (width - post_size) / 2)
        for edge in edges:
            for index in range(num_bays + 1):
                post = first_post + pitch * index
                box(_BLUE, (post, edge, 1.0), (post_size, post_size, 2.0))
        for bay in range(num_bays):
            bay_center = first_post + (bay + 0.5) * pitch
            for edge in edges:
                box(_ORANGE, (bay_center, edge, 1.92), (pitch - post_size, post_size, post_size))
            for slot in range(3):
                center = bay_center + (slot - 1) * 0.6
                box(_KRAFT, (center, y, 0.92), (0.56, 0.85, 0.52))
                if (bay + slot) % 3:
                    color = _WOOD if slot == 1 else _KRAFT
                    box(color, (center, y, 1.53), (0.56, 0.8, 0.44))
                    box(_WHITE, (center, y, 1.752), (0.07, 0.8, 0.006))

    for index, (x, y, length, width) in enumerate(BLOCKERS):
        if index in (1, 4):
            box(_YELLOW, (x, y, 0.4), (length, width, 0.8))
            for stripe in range(5):
                box(_DARK, (x, y + (stripe - 2) * 0.44, 0.61), (length + 0.01, 0.2, 0.4))
        else:
            box(_WOOD, (x, y, 0.075), (length, width, 0.15))
            box(_KRAFT, (x, y, 0.54), (length, width, 0.78))
            for side in (-1, 1):
                box(_DARK, (x, y + side * width * 0.3, 0.54), (length + 0.01, 0.045, 0.79))
                box(_DARK, (x, y + side * width * 0.24, 0.067), (length + 0.01, 0.42, 0.085))
            box(_WHITE, (x - length / 2, y, 0.7), (0.01, 0.36, 0.22))
            box(_WHITE, (x, y, 0.932), (0.18, 0.28, 0.005))

    for index, (color, meshes) in enumerate(parts.items()):
        mesh = sim_utils.MeshFileCfg(
            mesh=sim_utils.MeshFileCfg.TrimeshObjectCfg(mesh=trimesh.util.concatenate(meshes)),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=color),
        )
        mesh.func(f"{prim_path}/Section_{index}", mesh)
    return root


def spawn_base(prim_path: str, cfg: sim_utils.CuboidCfg, translation=None, orientation=None, **kwargs) -> Usd.Prim:
    """Add a bumper, deck and scanner housing to the single kinematic body."""
    base = sim_utils.spawn_cuboid(prim_path, cfg, translation, orientation, **kwargs)
    path = str(base.GetPath())
    for name, color, size, offset in (
        ("Bumper", _DARK, (0.07, 0.49, 0.12), (0.30, 0, -0.035)),
        ("Skirt", _DARK, (0.58, 0.48, 0.09), (0, 0, -0.105)),
        ("Deck", _DARK, (0.47, 0.37, 0.07), (0, 0, 0.15)),
        ("Front", _WHITE, (0.04, 0.38, 0.02), (0.265, 0, 0.12)),
        ("Rear", _YELLOW, (0.03, 0.38, 0.06), (-0.30, 0, 0.05)),
    ):
        part = sim_utils.CuboidCfg(size=size, visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=color))
        part.func(f"{path}/{name}", part, translation=offset)
    for name, color, height, z in (("Puck", _DARK, 0.08, 0.225), ("Cap", _WHITE, 0.02, 0.275)):
        part = sim_utils.CylinderCfg(
            radius=0.105, height=height, visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=color)
        )
        part.func(f"{path}/{name}", part, translation=(0, 0, z))
    return base
