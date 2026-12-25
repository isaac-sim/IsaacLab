# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Ground sheet that stands in for the sand a cached streaming pool has not generated yet."""

from __future__ import annotations

import numpy as np
import warp as wp

_CELLS_PER_TILE = 4
"""Quads along each side of a tile in a sheet over a surface that is not a plane."""
_MAX_SHEET_VERTICES = 1025
"""Largest number of vertices of a sheet along one axis. A larger surface is covered around the pools only."""


@wp.kernel
def _sample_mesh_heights(
    mesh: wp.uint64,
    ray_z: float,
    ray_length: float,
    offset: float,
    reach: float,
    samples: int,
    points: wp.array(dtype=wp.vec3f),
    hit: wp.array(dtype=wp.int32),
):
    """Set each point's height [m] to the mesh surface below its XY position plus an offset.

    A step of the mesh between two points would stick out of a sheet drawn through them. The mesh is therefore
    also sampled on ``samples`` by ``samples`` rays within ``reach`` [m] of the point along X and Y, and where
    the highest of them lies more than the offset above the point's own height, the point takes that height.
    """
    i = wp.tid()
    p = points[i]
    down = wp.vec3f(0.0, 0.0, -1.0)
    query = wp.mesh_query_ray(mesh, wp.vec3f(p[0], p[1], ray_z), down, ray_length)
    hit[i] = wp.where(query.result, 1, 0)
    if not query.result:
        return
    height = ray_z - query.t
    highest = height
    if samples > 1:
        spacing = 2.0 * reach / float(samples - 1)
        for a in range(samples):
            for b in range(samples):
                x = p[0] - reach + spacing * float(a)
                y = p[1] - reach + spacing * float(b)
                around = wp.mesh_query_ray(mesh, wp.vec3f(x, y, ray_z), down, ray_length)
                if around.result:
                    highest = wp.max(highest, ray_z - around.t)
    if highest - height > offset:
        height = highest
    points[i] = wp.vec3f(p[0], p[1], height + offset)


@wp.kernel
def _blend_surface_to_ground(
    points: wp.array(dtype=wp.vec3f),
    normals: wp.array(dtype=wp.vec3f),
    covered: wp.array2d(dtype=wp.int32),
    origin: wp.vec2f,
    tile_size: float,
    cells_per_tile: int,
    blend_width: float,
    ground_points: wp.array2d(dtype=wp.vec3f),
    ground_normals: wp.array2d(dtype=wp.vec3f),
):
    """Pull the rim of a sand surface toward the ground sheet that continues it, so the two join without a step.

    Only vertices within ``blend_width`` [m] of a tile that the sheet draws are moved; the rest of the surface
    is untouched. ``covered`` marks the tiles that hold drawn sand. The sheet has ``cells_per_tile`` quads along
    each side of a tile.
    """
    vertex = wp.tid()
    p = points[vertex]
    cell_x = int(wp.floor((p[0] - origin[0]) / tile_size))
    cell_y = int(wp.floor((p[1] - origin[1]) / tile_size))
    distance = blend_width
    # the band is no wider than a tile, so the surrounding tiles are enough
    for dx in range(-1, 2):
        for dy in range(-1, 2):
            x, y = cell_x + dx, cell_y + dy
            if x >= 0 and y >= 0 and x < covered.shape[0] and y < covered.shape[1]:
                if covered[x, y] != 0:
                    continue
            lo = origin + wp.vec2f(float(x), float(y)) * tile_size
            gap = wp.vec2f(
                wp.max(wp.max(lo[0] - p[0], p[0] - lo[0] - tile_size), 0.0),
                wp.max(wp.max(lo[1] - p[1], p[1] - lo[1] - tile_size), 0.0),
            )
            distance = wp.min(distance, wp.length(gap))
    if distance >= blend_width:
        return

    # the height and normal of the sheet at this position, from the triangle the sheet draws there
    cell_size = tile_size / float(cells_per_tile)
    u = (p[0] - origin[0]) / cell_size
    v = (p[1] - origin[1]) / cell_size
    x = wp.clamp(int(wp.floor(u)), 0, ground_points.shape[0] - 2)
    y = wp.clamp(int(wp.floor(v)), 0, ground_points.shape[1] - 2)
    fx, fy = wp.clamp(u - float(x), 0.0, 1.0), wp.clamp(v - float(y), 0.0, 1.0)
    ax, ay, bx, by, cx, cy = x, y, x + 1, y, x, y + 1
    weights = wp.vec3f(1.0 - fx - fy, fx, fy)
    if fx + fy > 1.0:
        ax, ay, bx, by, cx, cy = x + 1, y + 1, x, y + 1, x + 1, y
        weights = wp.vec3f(fx + fy - 1.0, 1.0 - fx, 1.0 - fy)
    height = (
        weights[0] * ground_points[ax, ay][2]
        + weights[1] * ground_points[bx, by][2]
        + weights[2] * ground_points[cx, cy][2]
    )
    # the underside of the sand must not be lifted into its upper surface
    if p[2] < height - 2.0 * blend_width:
        return
    normal = wp.normalize(
        weights[0] * ground_normals[ax, ay] + weights[1] * ground_normals[bx, by] + weights[2] * ground_normals[cx, cy]
    )
    t = distance / blend_width
    weight = t * t * t * (t * (6.0 * t - 15.0) + 10.0)
    # The rim ends a little under the sheet, which draws the outermost sand tiles too, so that the closed edge
    # of the surface does not show through it.
    points[vertex] = wp.vec3f(p[0], p[1], wp.lerp(height - 0.25 * blend_width, p[2], weight))
    normals[vertex] = wp.normalize(wp.lerp(normal, normals[vertex], weight))


@wp.kernel
def _cut_surface_at_pools(
    points: wp.array(dtype=wp.vec3f),
    centers: wp.array2d(dtype=wp.vec2f),
    half_size: wp.vec2f,
    world: int,
    keep_inside: int,
    indices: wp.array(dtype=wp.int32),
):
    """Keep the triangles of a surface on one side of the rectangles around the streaming pools.

    A triangle whose center lies inside a rectangle of ``half_size`` [m] around a pool center is kept when
    ``keep_inside`` is nonzero and removed otherwise; outside all rectangles it is the reverse. A removed
    triangle is collapsed onto its first vertex, which draws nothing. ``world`` selects the pools of one world,
    or of all worlds when negative.
    """
    triangle = wp.tid()
    a, b, c = indices[3 * triangle], indices[3 * triangle + 1], indices[3 * triangle + 2]
    center = (points[a] + points[b] + points[c]) / 3.0
    inside = int(0)
    first, last = world, world + 1
    if world < 0:
        first, last = 0, centers.shape[0]
    for w in range(first, last):
        for anchor in range(centers.shape[1]):
            offset = wp.vec2f(center[0], center[1]) - centers[w, anchor]
            if wp.abs(offset[0]) < half_size[0] and wp.abs(offset[1]) < half_size[1]:
                inside = 1
    if inside != keep_inside:
        indices[3 * triangle + 1] = a
        indices[3 * triangle + 2] = a


class SandGround:
    """Draw untouched sand as a sheet over the surface a cached streaming pool is placed on.

    A cached pool generates the sand of a tile when a pool first reaches it, so the ground beyond has no
    particles to reconstruct a surface from. The sheet follows the surface mesh at the height of untouched sand
    and leaves out the tiles that hold drawn sand. Over a plane it has one quad per tile. Over any other surface
    it has several, and next to a step that is higher than the sand is deep it rises to the step's top, so that
    the step does not show through it.
    :meth:`blend` pulls the rim of a sand surface toward the sheet so the two join without a step.

    Environments that share one surface mesh share one sheet.
    """

    def __init__(
        self,
        pool,
        visualizers,
        *,
        path: str,
        blend_width: float,
        color,
        opacity: float,
        roughness: float,
        draw_ground: bool = True,
    ):
        """Sample one sheet per surface mesh.

        Args:
            pool: Newton's cached streaming pool.
            visualizers: Visualizers that accept meshes through ``log_mesh``.
            path: Viewer path prefix of the sheets.
            blend_width: Width [m] of the band over which a sand surface is pulled toward the sheet.
            color: RGB color of the sheets.
            opacity: Opacity of the sheets.
            roughness: Roughness of the sheets.
            draw_ground: Draw untouched sand beyond the live and cached tiles.
        """
        self._pool = pool
        self._visualizers = [visualizer for visualizer in visualizers if hasattr(visualizer, "log_mesh")]
        self._path = path
        self._material = dict(color=tuple(color), opacity=opacity, roughness=roughness, metallic=0.0)
        self._tile = float(pool.tile_size)
        # Independent meshes need a small overlap in the stationary ring to avoid cracks between triangles.
        # Keep a single cut for translucent material so the overlap does not darken it.
        self._cut_half_size = wp.vec2f(*(0.5 * size + 0.5 * pool.margin for size in pool.size))
        overlap = min(0.25 * pool.margin, blend_width / 3.0) if opacity == 1.0 else 0.0
        self._live_half_size = wp.vec2f(*(extent + overlap for extent in self._cut_half_size))
        self._blend_width = min(self._tile, blend_width)
        self._sheets = []
        self._sheet_of_world = {}
        if not draw_ground:
            return
        device = pool.model.device
        level = pool.untouched_sand_height
        origins = pool.origins.numpy()[:, :2]
        mesh_ids = pool.surface_ids.numpy()
        for mesh_id in dict.fromkeys(mesh_ids.tolist()):
            worlds = np.flatnonzero(mesh_ids == mesh_id)
            bounds = pool.surface_bounds[worlds[0]]
            # The cache keys are local to each world. Align the shared sheet with the first world's tile grid.
            origin = origins[worlds[0]]
            offsets = np.rint((origins[worlds] - origin) / self._tile).astype(int)

            def sample(x, y, reach=0.0, samples=1):
                """Return the sheet's vertices on a grid of X and Y positions and which of them lie on the mesh."""
                xx, yy = np.meshgrid(x, y, indexing="ij")
                positions = np.stack((xx, yy, np.zeros_like(xx)), axis=-1).reshape(-1, 3).astype(np.float32)
                positions[:, :2] += origin
                # a ray on the outermost edge of the mesh is numerically ambiguous
                positions[:, :2] = np.clip(positions[:, :2], bounds[0, :2] + 1.0e-4, bounds[1, :2] - 1.0e-4)
                points = wp.array(positions, dtype=wp.vec3f, device=device)
                hit = wp.zeros(len(positions), dtype=wp.int32, device=device)
                wp.launch(
                    _sample_mesh_heights,
                    dim=len(positions),
                    inputs=[wp.uint64(mesh_id), pool.ray_z, pool.ray_length, level, reach, samples],
                    outputs=[points, hit],
                    device=device,
                )
                return points, hit.numpy().reshape(len(x), len(y)) != 0

            def tiles(cells):
                """Return the tile range of the sheet: the surface's, or the part of it around the pools."""
                lower = np.floor((bounds[0, :2] - origin) / self._tile).astype(int)
                upper = np.ceil((bounds[1, :2] - origin) / self._tile).astype(int)
                center = np.rint(offsets.mean(axis=0)).astype(int)
                reach = (_MAX_SHEET_VERTICES - 1) // (2 * cells)
                return np.maximum(lower, center - reach), np.minimum(upper, center + reach)

            # A plane is drawn exactly by one quad per tile: the middle of every tile then lies at the mean
            # height of its corners.
            lower, upper = tiles(1)
            corners, _ = sample(
                np.arange(lower[0], upper[0] + 1) * self._tile, np.arange(lower[1], upper[1] + 1) * self._tile
            )
            middles, on_mesh = sample(
                (np.arange(lower[0], upper[0]) + 0.5) * self._tile, (np.arange(lower[1], upper[1]) + 0.5) * self._tile
            )
            heights = corners.numpy()[:, 2].reshape(upper[0] - lower[0] + 1, upper[1] - lower[1] + 1)
            mean = 0.25 * (heights[:-1, :-1] + heights[1:, :-1] + heights[:-1, 1:] + heights[1:, 1:])
            bend = np.abs(middles.numpy()[:, 2].reshape(mean.shape) - mean)
            cells = 1 if not on_mesh.any() or bend[on_mesh].max() < 1.0e-3 else _CELLS_PER_TILE
            lower, upper = tiles(cells)
            cell = self._tile / cells
            x = np.arange(lower[0] * cells, upper[0] * cells + 1) * cell
            y = np.arange(lower[1] * cells, upper[1] * cells + 1) * cell
            # Over a surface with steps a vertex also looks one quad around itself, over all the quads it belongs
            # to, so that no step inside them sticks out of the sheet.
            points, on_mesh = sample(x, y, reach=cell, samples=3) if cells > 1 else sample(x, y)
            shape = (len(x), len(y))
            heights = points.numpy()[:, 2].reshape(shape)
            slope_x = np.gradient(heights, cell, axis=0) if shape[0] > 1 else np.zeros_like(heights)
            slope_y = np.gradient(heights, cell, axis=1) if shape[1] > 1 else np.zeros_like(heights)
            normals = np.stack((-slope_x, -slope_y, np.ones_like(heights)), axis=-1)
            normals /= np.linalg.norm(normals, axis=-1, keepdims=True)
            ii, jj = np.meshgrid(np.arange(shape[0] - 1), np.arange(shape[1] - 1), indexing="ij")
            a = (ii * shape[1] + jj).reshape(-1)
            faces = np.stack((a, a + shape[1], a + 1, a + 1, a + shape[1], a + shape[1] + 1), axis=1)
            # a tile with a vertex off the mesh has no surface to follow
            quads = on_mesh[:-1, :-1] & on_mesh[1:, :-1] & on_mesh[:-1, 1:] & on_mesh[1:, 1:]
            tile_shape = (shape[0] - 1) // cells, (shape[1] - 1) // cells
            drawable = quads.reshape(tile_shape[0], cells, tile_shape[1], cells).all(axis=(1, 3))
            sheet = dict(
                tile_offsets=dict(zip(worlds.tolist(), offsets - lower, strict=True)),
                cells=cells,
                points=points,
                grid_points=points.reshape(shape),
                normals=wp.array(normals.reshape(-1, 3).astype(np.float32), dtype=wp.vec3f, device=device),
                faces=faces,
                drawable=drawable,
                covered=wp.zeros(tile_shape, dtype=wp.int32, device=device),
                origin=wp.vec2f(*(origin + lower * self._tile)),
            )
            sheet["grid_normals"] = sheet["normals"].reshape(shape)
            for world in worlds.tolist():
                self._sheet_of_world[world] = len(self._sheets)
            self._sheets.append(sheet)

    def update(self) -> None:
        """Keep visited areas open, including tiles that were excavated down to the base."""
        for index, sheet in enumerate(self._sheets):
            covered = np.zeros(sheet["drawable"].shape, dtype=np.int32)
            for world, offset in sheet["tile_offsets"].items():
                tiles = self._pool.visited_tiles(world) + offset
                inside = np.all((tiles >= 0) & (tiles < covered.shape), axis=1)
                covered[tiles[inside, 0], tiles[inside, 1]] = 1
            sheet["covered"].assign(covered)
            # The sheet also draws the outermost tiles that hold sand. A reconstructed surface ends a little
            # inside its last tile, which would leave a gap; those tiles were only ever in a pool's kinematic
            # ring, so their sand is untouched and lies at the sheet's height.
            padded = np.pad(covered, 1, constant_values=1)
            interior = np.ones_like(covered)
            for dx in range(3):
                for dy in range(3):
                    interior &= padded[dx : dx + covered.shape[0], dy : dy + covered.shape[1]]
            keep = sheet["drawable"] & (interior == 0)
            # every quad of a kept tile is drawn
            keep = np.repeat(np.repeat(keep, sheet["cells"], axis=0), sheet["cells"], axis=1).reshape(-1)
            hidden = not keep.any()
            # an empty mesh cannot be submitted: hide the sheet when sand covers all of it
            faces = sheet["faces"] if hidden else sheet["faces"][keep]
            indices = wp.array(faces.reshape(-1), dtype=wp.int32, device=sheet["points"].device)
            for visualizer in self._visualizers:
                visualizer.log_mesh(
                    f"{self._path}_{index}",
                    sheet["points"],
                    indices,
                    normals=sheet["normals"],
                    hidden=hidden,
                    backface_culling=False,
                    dynamic=True,
                    **self._material,
                )

    def cut(self, world: int, vertices: wp.array, indices: wp.array, keep_inside: bool) -> None:
        """Keep the part of a sand surface inside or outside the pools, in place.

        Args:
            world: World whose pools bound the cut; negative for the pools of all worlds.
            vertices: Vertex positions [m] of the surface.
            indices: Triangle vertex indices of the surface.
            keep_inside: Keep the part inside the pools (the simulated sand) or outside them (the sand at rest).
        """
        if indices.shape[0] == 0:
            return
        half_size = self._live_half_size if keep_inside else self._cut_half_size
        wp.launch(
            _cut_surface_at_pools,
            dim=indices.shape[0] // 3,
            inputs=[vertices, self._pool.patch_centers, half_size, world, int(keep_inside)],
            outputs=[indices],
            device=vertices.device,
        )

    def blend(self, world: int, vertices: wp.array, normals: wp.array) -> None:
        """Pull the rim of a world's sand surface toward the sheet, in place.

        Args:
            world: World the surface belongs to.
            vertices: Vertex positions [m] of the surface.
            normals: Vertex normals of the surface.
        """
        if not self._sheets or vertices.shape[0] == 0:
            return
        sheet = self._sheets[self._sheet_of_world[world]]
        wp.launch(
            _blend_surface_to_ground,
            dim=vertices.shape[0],
            inputs=[
                vertices,
                normals,
                sheet["covered"],
                sheet["origin"],
                self._tile,
                sheet["cells"],
                self._blend_width,
                sheet["grid_points"],
                sheet["grid_normals"],
            ],
            device=vertices.device,
        )
