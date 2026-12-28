# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

# Copyright (c) 2024-2026 Robotics and AI Institute LLC dba RAI Institute. All rights reserved.

"""Decorations placed beside a trail."""

from __future__ import annotations

import functools
from collections import defaultdict
from typing import TYPE_CHECKING

import numpy as np
import torch
import trimesh
from matplotlib.colors import hsv_to_rgb, rgb_to_hsv
from scipy.spatial import cKDTree

from isaaclab.utils.assets import retrieve_file_path
from isaaclab.utils.warp import convert_to_warp_mesh, raycast_mesh

if TYPE_CHECKING:
    from .trail_terrains import Sampler
    from .trail_terrains_cfg import TrailDecorationsCfg


def decorate(
    cfg: TrailDecorationsCfg,
    sample: Sampler,
    terrain: trimesh.Trimesh,
    path: np.ndarray,
    clearance: float,
    bounds: np.ndarray,
) -> list[trimesh.Trimesh]:
    """Place decorations along both sides of a trail, resting on the terrain.

    Args:
        cfg: The decoration configuration.
        sample: Sampler of the terrain.
        terrain: Terrain the decorations rest on.
        path: Trail path [m], shape (N, 3).
        clearance: Distance kept between the trail center line and the decorations [m].
        bounds: Lower and upper xy corners that bound the decoration locations [m], shape (2, 2).

    Returns:
        The placed decorations.
    """
    rng = sample.rng
    library = _library(f"{cfg.asset_dir}/decorations{'_detailed' if cfg.detailed else ''}.glb")
    palette = cfg.palettes[rng.choice(len(cfg.palettes), p=np.divide(cfg.palette_weights, sum(cfg.palette_weights)))]
    spacing = sample(cfg.spacing)
    clearance += sample(cfg.clearance)
    trail = cKDTree(path[:, :2])

    placed, locations, last_knot = [], np.zeros((0, 2)), path[0]
    for knot in path[1:]:
        heading = (knot - last_knot)[:2]
        if np.linalg.norm(heading) < max(spacing, 1e-2):
            continue
        lateral = np.array([heading[1], -heading[0], 0.0]) / np.linalg.norm(heading)
        for layer in range(cfg.layers):
            for side in (-1.0, 1.0):
                category, template, vertices = _sample_pose(sample, library, palette)
                footprint = vertices[vertices[:, 2] <= vertices[:, 2].min() + cfg.overhang_clearance, :2]
                center = 0.5 * (footprint.min(0) + footprint.max(0))
                radius = np.linalg.norm(footprint - center, axis=1).max()
                location = knot + side * lateral * (clearance + layer * spacing + radius)
                location[:2] -= center
                extent = vertices[:, :2] + location[:2]
                if (
                    np.any(extent < bounds[0])
                    or np.any(extent > bounds[1])
                    or np.any(np.linalg.norm(locations - location[:2], axis=1) < spacing)
                    or trail.query(location[:2])[0] < clearance - 1e-2
                    or trail.query(footprint + location[:2])[0].min() < clearance
                ):
                    continue
                placed.append((_finish(cfg, rng, category, template, vertices), location))
                locations = np.vstack([locations, location[:2]])
                last_knot = knot
    return _rest_on(placed, terrain)


@functools.cache
def _library(path: str) -> dict[str, list[trimesh.Trimesh]]:
    scene = trimesh.load(retrieve_file_path(path), force="scene")
    library = defaultdict(list)
    for name, mesh in scene.geometry.items():
        library[name.split("/")[0]].append(mesh)
    return dict(library)


def _sample_pose(
    sample: Sampler, library: dict[str, list[trimesh.Trimesh]], palette: dict[str, float]
) -> tuple[str, trimesh.Trimesh, np.ndarray]:
    """Draw a decoration, its category, and its scaled and rotated vertices [m]: rocks tumble, others only turn."""
    rng = sample.rng
    category = sample.choice(palette)
    template = library[category][rng.integers(len(library[category]))]
    if category == "rocks":
        rotation = trimesh.transformations.quaternion_matrix(rng.normal(size=4))
    else:
        rotation = trimesh.transformations.rotation_matrix(rng.uniform(0.0, 2.0 * np.pi), [0.0, 0.0, 1.0])
    scale = rng.uniform(0.4, 1.0) * rng.uniform(0.9, 1.1, 3)
    return category, template, template.vertices @ rotation[:3, :3].T * scale


def _finish(
    cfg: TrailDecorationsCfg, rng: np.random.Generator, category: str, template: trimesh.Trimesh, vertices: np.ndarray
):
    """Build a placed decoration with jittered colors, trimmed above :attr:`~TrailDecorationsCfg.max_height`."""
    hsv = rgb_to_hsv(template.visual.vertex_colors[:, :3] / 255.0)
    hsv[:, 0] = (hsv[:, 0] + rng.uniform(-0.05, 0.05)) % 1.0
    hsv[:, 1] = np.clip(hsv[:, 1] * rng.uniform(0.9, 1.1), 0.0, 1.0)
    hsv[:, 2] *= rng.uniform(0.4, 1.0)
    if category == "rocks":
        # The asset's pale gray stands out against the ground; tint the rocks a warmer, darker stone.
        hsv[:, 0], hsv[:, 1], hsv[:, 2] = rng.uniform(0.06, 0.1), np.maximum(hsv[:, 1], 0.15), 0.6 * hsv[:, 2]
    faces = template.faces
    if cfg.max_height is not None:
        faces = faces[(vertices[faces, 2] <= cfg.max_height).any(axis=1)]
    mesh = trimesh.Trimesh(vertices, faces, vertex_colors=(hsv_to_rgb(hsv) * 255.0).astype(np.uint8), process=False)
    mesh.remove_unreferenced_vertices()
    if cfg.convex:
        median = np.median(mesh.visual.vertex_colors, axis=0).astype(np.uint8)
        mesh = mesh.convex_hull
        mesh.visual.vertex_colors = median
    return mesh


def _rest_on(placed: list[tuple[trimesh.Trimesh, np.ndarray]], terrain: trimesh.Trimesh) -> list[trimesh.Trimesh]:
    """Move decorations onto the terrain below the extremes of their bases, sinking the bases slightly."""
    if not placed:
        return []
    bases, corners = [], []
    for decoration, location in placed:
        z = decoration.vertices[:, 2]
        base = z <= z.min() + 0.01 * np.ptp(z)
        (x_min, y_min), (x_max, y_max) = decoration.vertices[base, :2].min(0), decoration.vertices[base, :2].max(0)
        bases.append(base)
        corners.append(location[:2] + [[x_max, 0.0], [x_min, 0.0], [0.0, y_max], [0.0, y_min]])
    starts = np.column_stack([np.concatenate(corners), np.full(4 * len(placed), terrain.bounds[1, 2] + 1.0)])
    hits = raycast_mesh(
        torch.tensor(starts, dtype=torch.float32),
        torch.tensor([0.0, 0.0, -1.0]).expand(len(starts), 3),
        convert_to_warp_mesh(terrain.vertices, terrain.faces, device="cpu"),
    )[0]
    ground = hits[:, 2].reshape(-1, 4).min(dim=1).values.numpy()

    decorations = []
    for (decoration, location), base, z in zip(placed, bases, ground):
        if np.isfinite(z):
            decoration.vertices[base, 2] -= 0.2
            decoration.apply_translation([location[0], location[1], z])
            decorations.append(decoration)
    return decorations
