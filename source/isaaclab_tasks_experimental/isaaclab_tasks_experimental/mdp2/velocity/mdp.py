# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Terms of the MDP2 velocity tasks."""

from __future__ import annotations

import math

import torch
import warp as wp
from isaaclab_experimental.mdp2 import Term
from isaaclab_experimental.mdp2.eager import TermContext

import isaaclab.sim as sim_utils
from isaaclab.utils.mesh import create_trimesh_from_geom_mesh
from isaaclab.utils.warp import convert_to_warp_mesh


@wp.func
def _passed(
    world: int, root_link_pose_w: wp.array(dtype=wp.transformf), env_origins: wp.array(dtype=wp.vec3f), distance: float
) -> bool:
    return wp.transform_get_translation(root_link_pose_w[world])[0] - env_origins[world][0] > distance


passed = Term(
    torch=lambda root_link_pose_w, env_origins, *, distance: root_link_pose_w[:, 0] - env_origins[:, 0] > distance,
    warp=_passed,
)
"""Whether the root is more than ``distance`` along +x from its environment origin."""


# Terrain clearance.


@wp.func
def _origin_height(world: int, env_origins: wp.array(dtype=wp.vec3f)) -> float:
    return env_origins[world][2]


origin_height = Term(torch=lambda env_origins: env_origins[:, 2], warp=_origin_height)
"""Height [m] of the world's environment origin, the ground everywhere on a flat terrain."""


def _ground_height_torch(ray_hits_w: torch.Tensor) -> torch.Tensor:
    return torch.nan_to_num(ray_hits_w[..., 2], nan=0.0, posinf=0.0, neginf=0.0).median(dim=1).values


ground_height = Term(torch=_ground_height_torch)
"""Median height [m] of a ray caster's hits, which a few rays on a nearby wall do not shift. Misses count as zero."""


@wp.func
def _clearance_below(
    world: int,
    root_link_pose_w: wp.array(dtype=wp.transformf),
    ground_height: wp.array(dtype=float),
    fraction: wp.array(dtype=float),
    minimum_height: float,
) -> bool:
    clearance = wp.transform_get_translation(root_link_pose_w[world])[2] - ground_height[world]
    return fraction[world] > 0.0 and clearance < minimum_height


clearance_below = Term(
    torch=lambda root_link_pose_w, ground_height, fraction, *, minimum_height: (
        (fraction > 0.0) & (root_link_pose_w[:, 2] - ground_height < minimum_height)
    ),
    warp=_clearance_below,
)
"""Whether the root is less than ``minimum_height`` [m] above the ground, once a curriculum's ``fraction`` is
positive."""


@wp.func
def _clearance_deficit_l2(
    world: int,
    root_link_pose_w: wp.array(dtype=wp.transformf),
    ground_height: wp.array(dtype=float),
    target_height: float,
) -> float:
    clearance = wp.transform_get_translation(root_link_pose_w[world])[2] - ground_height[world]
    deficit = wp.max(target_height - clearance, 0.0)
    return deficit * deficit


clearance_deficit_l2 = Term(
    torch=lambda root_link_pose_w, ground_height, *, target_height: (
        (target_height - root_link_pose_w[:, 2] + ground_height).clamp(min=0.0).square()
    ),
    warp=_clearance_deficit_l2,
)
"""Squared shortfall of the root below ``target_height`` [m] above the ground."""


# Body motion.


@wp.func
def _downward_speed_l2(world: int, root_com_vel_w: wp.array(dtype=wp.spatial_vectorf), speed_limit: float) -> float:
    excess = wp.max(-wp.spatial_top(root_com_vel_w[world])[2] - speed_limit, 0.0)
    return excess * excess


downward_speed_l2 = Term(
    torch=lambda root_com_vel_w, *, speed_limit: (-root_com_vel_w[:, 2] - speed_limit).clamp(min=0.0).square(),
    warp=_downward_speed_l2,
)
"""Squared downward speed of the root beyond ``speed_limit`` [m/s]."""


@wp.func
def _body_ang_vel_xy_l2(
    world: int, body_com_vel_w: wp.array2d(dtype=wp.spatial_vectorf), body_ids: wp.array(dtype=wp.int32)
) -> float:
    total = float(0.0)
    for k in range(body_ids.shape[0]):
        velocity = wp.spatial_bottom(body_com_vel_w[world, body_ids[k]])
        total += velocity[0] * velocity[0] + velocity[1] * velocity[1]
    return total


body_ang_vel_xy_l2 = Term(
    torch=lambda body_com_vel_w, body_ids: body_com_vel_w[:, body_ids, 3:5].square().sum(dim=(1, 2)),
    warp=_body_ang_vel_xy_l2,
)
"""Squared horizontal angular velocity [rad/s] of the bodies in the world frame, summed over them."""


# Footholds.

SUPPORT_TOLERANCE = 0.04
"""Largest height [m] between a sole point and the terrain that supports it."""
MAX_OVERHANG = 0.25
"""Overhang [m] of a sole without support, and the largest that is measured."""
NUM_EDGE_RAYS = 16


@wp.kernel
def _sole_overhang(
    mesh: wp.uint64,
    body_link_pose_w: wp.array2d(dtype=wp.transformf),
    net_forces_w: wp.array2d(dtype=wp.vec3f),
    body_ids: wp.array(dtype=wp.int32),
    sensor_ids: wp.array(dtype=wp.int32),
    sole_size: wp.vec3f,
    sole_offset: wp.vec3f,
    min_force: float,
    overhang: wp.array(dtype=float),
):
    world, foot = wp.tid()
    if wp.length(net_forces_w[world, sensor_ids[foot]]) <= min_force:
        return

    # The highest supported point of a 3 x 3 grid on the sole anchors the plane of the ground under the foot.
    pose = body_link_pose_w[world, body_ids[foot]]
    down = wp.vec3f(0.0, 0.0, -1.0)
    supported = bool(False)
    anchor = wp.vec3f()
    normal = wp.vec3f()
    for i in range(9):
        cell = wp.vec3f(float(i // 3) * 0.5 - 0.5, float(i % 3) * 0.5 - 0.5, -0.5)
        point = wp.transform_point(pose, wp.cw_mul(cell, sole_size) + sole_offset)
        start = point + wp.vec3f(0.0, 0.0, 0.5)
        hit = wp.mesh_query_ray(mesh, start, down, 2.0)
        if not hit.result or hit.normal[2] <= 0.7:
            continue
        ground = start + hit.t * down
        if wp.abs(ground[2] - point[2]) < SUPPORT_TOLERANCE and (not supported or ground[2] > anchor[2]):
            supported = True
            anchor = ground
            normal = wp.vec3f(hit.normal[0], hit.normal[1], hit.normal[2])
    if not supported:
        wp.atomic_add(overhang, world, MAX_OVERHANG)
        return

    # A corner over lower ground overhangs by its distance to the wall of the step below the plane.
    total = float(0.0)
    for i in range(4):
        cell = wp.vec3f(float(i // 2) - 0.5, float(i % 2) - 0.5, -0.5)
        corner = wp.transform_point(pose, wp.cw_mul(cell, sole_size) + sole_offset)
        offset = corner - anchor
        plane = anchor[2] - (offset[0] * normal[0] + offset[1] * normal[1]) / normal[2]
        start = corner + wp.vec3f(0.0, 0.0, 0.5)
        hit = wp.mesh_query_ray(mesh, start, down, 2.0)
        if hit.result and plane - (start[2] - hit.t) <= SUPPORT_TOLERANCE:
            continue
        distance = float(MAX_OVERHANG)
        for k in range(NUM_EDGE_RAYS):
            angle = float(k) * 2.0 * math.pi / float(NUM_EDGE_RAYS)
            direction = wp.vec3f(wp.cos(angle), wp.sin(angle), 0.0)
            edge = wp.mesh_query_ray(mesh, wp.vec3f(corner[0], corner[1], plane - 0.01), direction, MAX_OVERHANG)
            if edge.result:
                distance = wp.min(distance, edge.t)
        total += distance
    wp.atomic_add(overhang, world, total / 4.0)


def _init_feet_overhang(ctx: TermContext, **params) -> None:
    """Build the Warp mesh of the generated terrain, which its importer places in the world frame."""
    path = ctx.scene_data.entity("terrain").cfg.prim_path
    prim = sim_utils.get_first_matching_child_prim(path, lambda prim: prim.GetTypeName() == "Mesh")
    terrain = create_trimesh_from_geom_mesh(prim)
    device = str(ctx.inputs["body_link_pose_w"].device)
    ctx.cache["mesh"] = convert_to_warp_mesh(terrain.vertices, terrain.faces, device=device)
    ctx.cache["overhang"] = wp.zeros(ctx.num_worlds, dtype=wp.float32, device=device)


def _feet_overhang_torch(
    body_link_pose_w: torch.Tensor,
    net_forces_w: torch.Tensor,
    body_ids: torch.Tensor,
    sensor_ids: torch.Tensor,
    cache: dict,
    *,
    sole_size: tuple[float, float, float],
    sole_offset: tuple[float, float, float],
    min_force: float,
) -> torch.Tensor:
    overhang = cache["overhang"]
    overhang.zero_()
    wp.launch(
        _sole_overhang,
        dim=(len(overhang), len(body_ids)),
        inputs=[
            cache["mesh"].id,
            wp.from_torch(body_link_pose_w, dtype=wp.transformf),
            wp.from_torch(net_forces_w, dtype=wp.vec3f),
            wp.from_torch(body_ids.int()),
            wp.from_torch(sensor_ids.int()),
            wp.vec3f(*sole_size),
            wp.vec3f(*sole_offset),
            min_force,
        ],
        outputs=[overhang],
        device=overhang.device,
    )
    return wp.to_torch(overhang)


feet_overhang = Term(torch=_feet_overhang_torch, init=_init_feet_overhang)
"""Mean distance [m] by which the corners of each sole reach past the edge of the terrain that supports it, summed over
the feet that carry more than ``min_force`` [N].

``body_ids`` and ``sensor_ids`` select the same feet, in the same order. ``sole_size`` and ``sole_offset`` [m] give the
box of the sole in the foot's frame."""


# Cameras.


@wp.func
def _depth_image(
    world: int, channel: int, row: int, column: int, image: wp.array4d(dtype=wp.float32), max_range: float
) -> float:
    depth = image[world, image.shape[1] - 1 - row, image.shape[2] - 1 - column, channel]
    if not wp.isfinite(depth) or depth <= 0.0:
        return 1.0
    return wp.min(depth / max_range, 1.0)


def _depth_image_torch(image: torch.Tensor, *, max_range: float) -> torch.Tensor:
    depth = image.permute(0, 3, 1, 2).flip((-2, -1))
    return torch.where(depth.isfinite() & (depth > 0.0), depth / max_range, 1.0).clamp(max=1.0)


depth_image = Term(torch=_depth_image_torch, warp=_depth_image, shape=("worlds", 1, "height", "width"))
"""A camera's depth image, channel first, scaled so that ``max_range`` [m] is one, rotated by half a turn.

Pixels that hit nothing, which renderers give as zero or as not finite, read as ``max_range``."""
