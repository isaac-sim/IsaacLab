# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Ground sheet that stands in for the sand a cached streaming pool has not generated yet."""

from __future__ import annotations

import numpy as np
import warp as wp

from .kernels import blend_surface_to_ground, cut_surface_at_pools, sample_mesh_heights

_CELLS_PER_TILE = 4
"""Quads along each side of a tile in a sheet over a surface that is not a plane."""
_MAX_SHEET_VERTICES = 1025
"""Largest number of vertices of a sheet along one axis. A larger surface is covered around the pools only."""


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

    def __init__(self, pool, visualizers, *, path: str, blend_width: float, color, opacity: float, roughness: float):
        """Sample one sheet per surface mesh.

        Args:
            pool: Newton's cached streaming pool.
            visualizers: Visualizers that accept meshes through ``log_mesh``.
            path: Viewer path prefix of the sheets.
            blend_width: Width [m] of the band over which a sand surface is pulled toward the sheet.
            color: RGB color of the sheets.
            opacity: Opacity of the sheets.
            roughness: Roughness of the sheets.
        """
        self._pool = pool
        self._visualizers = [visualizer for visualizer in visualizers if hasattr(visualizer, "log_mesh")]
        self._path = path
        self._material = dict(color=tuple(color), opacity=opacity, roughness=roughness, metallic=0.0)
        self._tile = float(pool.tile_size)
        # The live surface of a pool and the surface of the sand at rest meet on a line through the middle of
        # the pool's kinematic ring. Both hold the ring's sand on either side of it, so they agree there.
        self._cut_half_size = wp.vec2f(*(0.5 * size + 0.5 * pool.patch_margin for size in pool.patch_size))
        self._blend_width = min(self._tile, blend_width)
        device = pool.model.device
        level = pool.untouched_sand_height
        origins = pool.origins.numpy()[:, :2]
        mesh_ids = pool.surface_ids.numpy()
        self._sheets = []
        self._sheet_of_world = {}
        for mesh_id in dict.fromkeys(mesh_ids.tolist()):
            worlds = np.flatnonzero(mesh_ids == mesh_id)
            bounds = pool.surface_bounds[worlds[0]]

            def sample(x, y, reach=0.0, samples=1):
                """Return the sheet's vertices on a grid of X and Y positions and which of them lie on the mesh."""
                xx, yy = np.meshgrid(x, y, indexing="ij")
                positions = np.stack((xx, yy, np.zeros_like(xx)), axis=-1).reshape(-1, 3).astype(np.float32)
                # a ray on the outermost edge of the mesh is numerically ambiguous
                positions[:, :2] = np.clip(positions[:, :2], bounds[0, :2] + 1.0e-4, bounds[1, :2] - 1.0e-4)
                points = wp.array(positions, dtype=wp.vec3f, device=device)
                hit = wp.zeros(len(positions), dtype=wp.int32, device=device)
                wp.launch(
                    sample_mesh_heights,
                    dim=len(positions),
                    inputs=[wp.uint64(mesh_id), pool.ray_z, pool.ray_length, level, reach, samples],
                    outputs=[points, hit],
                    device=device,
                )
                return points, hit.numpy().reshape(len(x), len(y)) != 0

            def tiles(cells):
                """Return the tile range of the sheet: the surface's, or the part of it around the pools."""
                lower = np.floor(bounds[0, :2] / self._tile).astype(int)
                upper = np.ceil(bounds[1, :2] / self._tile).astype(int)
                center = np.rint(origins[worlds].mean(axis=0) / self._tile).astype(int)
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
                worlds=worlds.tolist(),
                lower=lower,
                cells=cells,
                points=points,
                grid_points=points.reshape(shape),
                normals=wp.array(normals.reshape(-1, 3).astype(np.float32), dtype=wp.vec3f, device=device),
                faces=faces,
                drawable=drawable,
                covered=wp.zeros(tile_shape, dtype=wp.int32, device=device),
                origin=wp.vec2f(*(lower * self._tile)),
            )
            sheet["grid_normals"] = sheet["normals"].reshape(shape)
            for world in worlds.tolist():
                self._sheet_of_world[world] = len(self._sheets)
            self._sheets.append(sheet)

    def update(self) -> None:
        """Leave out the tiles that hold drawn sand, after the pools moved."""
        for index, sheet in enumerate(self._sheets):
            covered = np.zeros(sheet["drawable"].shape, dtype=np.int32)
            for world in sheet["worlds"]:
                tiles = self._pool.sand_tiles(world) - sheet["lower"]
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
        """Keep the part of a sand surface inside or outside the pools, in place, so their ring is drawn once.

        Args:
            world: World whose pools bound the cut; negative for the pools of all worlds.
            vertices: Vertex positions [m] of the surface.
            indices: Triangle vertex indices of the surface.
            keep_inside: Keep the part inside the pools (the simulated sand) or outside them (the sand at rest).
        """
        if indices.shape[0] == 0:
            return
        wp.launch(
            cut_surface_at_pools,
            dim=indices.shape[0] // 3,
            inputs=[vertices, self._pool.patch_centers, self._cut_half_size, world, int(keep_inside)],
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
        if vertices.shape[0] == 0:
            return
        sheet = self._sheets[self._sheet_of_world[world]]
        wp.launch(
            blend_surface_to_ground,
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
