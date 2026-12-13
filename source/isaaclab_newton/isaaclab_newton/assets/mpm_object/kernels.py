# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Warp kernels for Newton MPM object gather/scatter operations."""

import warp as wp

vec6f = wp.types.vector(length=6, dtype=wp.float32)


@wp.kernel
def gather_particles_vec3f(
    src: wp.array(dtype=wp.vec3f),
    offsets: wp.array(dtype=wp.int32),
    dst: wp.array2d(dtype=wp.vec3f),
):
    i, j = wp.tid()
    dst[i, j] = src[offsets[i] + j]


@wp.kernel
def scatter_particles_vec3f_index(
    src: wp.array2d(dtype=wp.vec3f),
    env_ids: wp.array(dtype=wp.int32),
    offsets: wp.array(dtype=wp.int32),
    full_data: bool,
    dst: wp.array(dtype=wp.vec3f),
):
    i, j = wp.tid()
    env_id = env_ids[i]
    if full_data:
        dst[offsets[env_id] + j] = src[env_id, j]
    else:
        dst[offsets[env_id] + j] = src[i, j]


@wp.kernel
def scatter_particles_vec3f_mask(
    src: wp.array2d(dtype=wp.vec3f),
    env_mask: wp.array(dtype=wp.bool),
    offsets: wp.array(dtype=wp.int32),
    dst: wp.array(dtype=wp.vec3f),
):
    i, j = wp.tid()
    if env_mask[i]:
        dst[offsets[i] + j] = src[i, j]


@wp.kernel
def scatter_particles_state_vec6f_index(
    src: wp.array2d(dtype=vec6f),
    env_ids: wp.array(dtype=wp.int32),
    offsets: wp.array(dtype=wp.int32),
    full_data: bool,
    particle_q: wp.array(dtype=wp.vec3f),
    particle_qd: wp.array(dtype=wp.vec3f),
):
    i, j = wp.tid()
    env_id = env_ids[i]
    src_id = env_id if full_data else i
    state = src[src_id, j]
    flat_idx = offsets[env_id] + j
    particle_q[flat_idx] = wp.vec3f(state[0], state[1], state[2])
    particle_qd[flat_idx] = wp.vec3f(state[3], state[4], state[5])


@wp.kernel
def scatter_particles_state_vec6f_mask(
    src: wp.array2d(dtype=vec6f),
    env_mask: wp.array(dtype=wp.bool),
    offsets: wp.array(dtype=wp.int32),
    particle_q: wp.array(dtype=wp.vec3f),
    particle_qd: wp.array(dtype=wp.vec3f),
):
    i, j = wp.tid()
    if env_mask[i]:
        state = src[i, j]
        flat_idx = offsets[i] + j
        particle_q[flat_idx] = wp.vec3f(state[0], state[1], state[2])
        particle_qd[flat_idx] = wp.vec3f(state[3], state[4], state[5])


@wp.kernel
def compute_particle_state_w(
    particle_pos: wp.array2d(dtype=wp.vec3f),
    particle_vel: wp.array2d(dtype=wp.vec3f),
    particle_state: wp.array2d(dtype=vec6f),
):
    i, j = wp.tid()
    p = particle_pos[i, j]
    v = particle_vel[i, j]
    particle_state[i, j] = vec6f(p[0], p[1], p[2], v[0], v[1], v[2])


@wp.kernel
def compute_mean_vec3f_over_particles(
    data: wp.array2d(dtype=wp.vec3f),
    num_particles: int,
    result: wp.array(dtype=wp.vec3f),
):
    i = wp.tid()
    acc = wp.vec3f(0.0, 0.0, 0.0)
    for j in range(num_particles):
        acc = acc + data[i, j]
    result[i] = acc / float(num_particles)


@wp.kernel
def sample_mesh_heights(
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
def blend_surface_to_ground(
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
def cut_surface_at_pools(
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
