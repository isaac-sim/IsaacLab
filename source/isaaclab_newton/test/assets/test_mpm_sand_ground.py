# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The ground sheet of a cached streaming pool follows its surface and joins the drawn sand."""

from types import SimpleNamespace

import numpy as np
import pytest
import warp as wp
from isaaclab_newton.assets.mpm_object.sand_ground import SandGround

pytestmark = pytest.mark.kitless

TILE = 0.5
LEVEL = 0.1
"""Height of untouched sand above the surface [m]."""


def _slope(x):
    """Height of the test surface [m]: it rises along X."""
    return 0.1 * x


def _make_ground(points, indices):
    """A sheet of 6 by 5 tiles over a surface mesh, with the sand tiles of one world set by the test."""
    mesh = wp.Mesh(
        points=wp.array(points, dtype=wp.vec3, device="cpu"), indices=wp.array(indices, dtype=int, device="cpu")
    )
    pool = SimpleNamespace(
        model=SimpleNamespace(device=wp.get_device("cpu")),
        tile_size=TILE,
        patch_size=(1.0, 1.0),
        patch_margin=0.5,
        patch_centers=wp.array([[(1.0, 1.0), (1.0e20, 1.0e20)]], dtype=wp.vec2f, device="cpu"),
        untouched_sand_height=LEVEL,
        origins=wp.array([(1.5, 1.0, 0.0)], dtype=wp.vec3, device="cpu"),
        surface_ids=wp.array([mesh.id], dtype=wp.uint64, device="cpu"),
        surface_bounds=np.array([[(0.0, 0.0, 0.0), (3.0, 2.5, 0.6)]], dtype=np.float32),
        ray_z=2.0,
        ray_length=3.0,
        tiles=np.empty((0, 2), dtype=np.int64),
        mesh=mesh,
    )
    pool.sand_tiles = lambda world: pool.tiles
    logged = {}
    visualizer = SimpleNamespace(
        log_mesh=lambda path, points, indices, **kwargs: logged.update(indices=indices, **kwargs)
    )
    sheet = SandGround(
        pool, [visualizer], path="/ground", blend_width=0.1, color=(1.0, 1.0, 1.0), opacity=1.0, roughness=0.5
    )
    return SimpleNamespace(pool=pool, sheet=sheet, logged=logged)


@pytest.fixture
def ground():
    """A sheet over a sloped surface."""
    # the mesh reaches past the sheet, so that no ray starts on its outermost edge
    corners = [(-1.0, -1.0), (4.0, -1.0), (4.0, 3.0), (-1.0, 3.0)]
    return _make_ground([(x, y, _slope(x)) for x, y in corners], [0, 1, 2, 0, 2, 3])


def test_sheet_over_a_step_is_finer_and_rises_to_the_top_of_the_step():
    """A step higher than the sand is deep does not stick out: the sheet vertex below it takes its top's height."""
    step_x, step_height = 1.3, 0.3
    # a low and a high level, joined by a vertical face between the sheet vertices at 1.0 and 1.5 m
    points = [
        (x, y, z)
        for x, z in ((-1.0, 0.0), (step_x, 0.0), (step_x, step_height), (4.0, step_height))
        for y in (-1.0, 3.0)
    ]
    indices = [i for quad in (0, 2, 4) for i in (quad, quad + 2, quad + 3, quad, quad + 3, quad + 1)]
    ground = _make_ground(points, indices)

    sheet = ground.sheet._sheets[0]
    # the sheet over a surface that is not a plane has several quads to a tile
    cell = TILE / sheet["cells"]
    assert sheet["cells"] > 1
    points = sheet["points"].numpy()
    on_top = points[:, 0] > step_x - cell - 1.0e-4
    np.testing.assert_allclose(points[on_top, 2], step_height + LEVEL, atol=1.0e-4)
    np.testing.assert_allclose(points[~on_top, 2], LEVEL, atol=1.0e-4)
    # all quads of the sheet's 6 by 5 tiles are drawn
    ground.sheet.update()
    assert ground.logged["indices"].shape[0] == 6 * 5 * sheet["cells"] ** 2 * 2 * 3


def test_sheet_follows_the_surface_and_leaves_out_drawn_sand(ground):
    """The sheet lies at the height of untouched sand over the surface; only tiles inside the sand are left out."""
    points = ground.sheet._sheets[0]["points"].numpy()
    np.testing.assert_allclose(points[:, 2], _slope(points[:, 0]) + LEVEL, atol=1.0e-4)

    ground.sheet.update()
    assert ground.logged["indices"].shape[0] == 6 * 5 * 2 * 3 and not ground.logged["hidden"]

    # sand on a block of 3 by 3 tiles: its outer tiles stay drawn by the sheet, the middle one is left out
    ground.pool.tiles = np.array([(i, j) for i in (1, 2, 3) for j in (1, 2, 3)], dtype=np.int64)
    ground.sheet.update()
    assert ground.logged["indices"].shape[0] == (6 * 5 - 1) * 2 * 3


def test_blend_pulls_only_the_rim_toward_the_sheet(ground):
    """A sand surface is lowered to the sheet at its rim and untouched away from it."""
    ground.pool.tiles = np.array([(i, j) for i in (1, 2, 3) for j in (1, 2, 3)], dtype=np.int64)
    ground.sheet.update()
    # the sand tiles span x from 0.5 to 2.0 m; the first vertex is at their edge, the second in the middle
    vertices = wp.array([(0.5, 1.25, 0.5), (1.25, 1.25, 0.5)], dtype=wp.vec3f, device="cpu")
    normals = wp.array([(1.0, 0.0, 0.0), (1.0, 0.0, 0.0)], dtype=wp.vec3f, device="cpu")

    ground.sheet.blend(0, vertices, normals)

    rim, middle = vertices.numpy()
    # the rim ends a quarter of the blend width under the sheet
    np.testing.assert_allclose(rim[2], _slope(0.5) + LEVEL - 0.025, atol=1.0e-4)
    np.testing.assert_allclose(middle, (1.25, 1.25, 0.5))
    # the rim takes the sheet's normal, which leans against the slope
    assert normals.numpy()[0][2] > 0.9 and normals.numpy()[0][0] < 0.0
    np.testing.assert_allclose(normals.numpy()[1], (1.0, 0.0, 0.0))


def test_cut_splits_a_surface_along_the_middle_of_the_pool_ring(ground):
    """The live surface keeps the triangles inside the pool's cut line and the surface at rest the others."""
    # the pool is centered at (1, 1) and its cut line lies 0.75 m from the center
    vertices = wp.array(
        [(1.0, 1.0, 0.0), (1.1, 1.0, 0.0), (1.0, 1.1, 0.0), (2.0, 1.0, 0.0), (2.1, 1.0, 0.0), (2.0, 1.1, 0.0)],
        dtype=wp.vec3f,
        device="cpu",
    )
    live = wp.array([0, 1, 2, 3, 4, 5], dtype=wp.int32, device="cpu")
    resting = wp.clone(live)

    ground.sheet.cut(-1, vertices, live, keep_inside=True)
    ground.sheet.cut(0, vertices, resting, keep_inside=False)

    # a removed triangle is collapsed onto its first vertex
    np.testing.assert_array_equal(live.numpy(), [0, 1, 2, 3, 3, 3])
    np.testing.assert_array_equal(resting.numpy(), [0, 0, 0, 3, 4, 5])
