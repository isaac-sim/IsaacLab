# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Propose reachable cup poses and refill the source in its local frame."""

from __future__ import annotations

import newton
import torch
import warp as wp
from isaaclab_experimental.mdp2 import Term, TermContext

from isaaclab.utils import math as math_utils

from .mdp import CUP_GRASP_HEIGHT, CUP_GRASP_TCP_QUAT_C, SOURCE_CUP_GEOMETRY, TCP_OFFSET, cups_overlap, tcp_pose

# Joint angles [rad] at two reaches (0.40 and 0.65 m) for a horizontal grasp, on the table and 0.176 m up.
# The base sweeps the workspace. Rolling the last joint tilts the cup about the tool axis.
_Arm = wp.types.vector(7, wp.float32)
_TABLE_NEAR = wp.constant(_Arm(-0.98936, 0.59900, 0.38190, -2.64926, 1.72641, 1.76980, 0.68283))
_TABLE_FAR = wp.constant(_Arm(-0.64091, 0.98130, 0.36825, -1.69999, 1.37158, 1.80884, 1.31094))
_HIGH_NEAR = wp.constant(_Arm(-0.88174, -0.15277, 0.35377, -2.86979, 1.77691, 1.60453, 1.20250))
_HIGH_FAR = wp.constant(_Arm(-0.75815, 0.47652, 0.52170, -2.06825, 1.73476, 1.96527, 1.36285))
_TCP = wp.constant(wp.vec3f(*TCP_OFFSET))
_GRASP = wp.constant(wp.quatf(*CUP_GRASP_TCP_QUAT_C))
_UP = wp.constant(wp.vec3f(0.0, 0.0, 1.0))
_HALF_WIDTH = wp.constant(SOURCE_CUP_GEOMETRY.outer_half_extents[1])
_MOUTH = wp.constant(SOURCE_CUP_GEOMETRY.rim_height)


@wp.func
def _arm(
    world: int,
    joint_pos: wp.array2d(dtype=float),
    joint_vel: wp.array2d(dtype=float),
    joint_pos_target: wp.array2d(dtype=float),
    lift: wp.vec2f,
    roll: wp.vec2f,
    opening: float,
    target: float,
    rng: wp.int32,
):
    seed = wp.rand_init(rng)
    reach = wp.randf(seed)
    height = wp.randf(seed, lift[0], lift[1])
    q = wp.lerp(wp.lerp(_TABLE_NEAR, _TABLE_FAR, reach), wp.lerp(_HIGH_NEAR, _HIGH_FAR, reach), height)
    q[0] += wp.randf(seed, -0.55, 0.55)
    q[6] -= wp.radians(wp.randf(seed, roll[0], roll[1]))
    noise = 0.008 + 0.05 * height
    for j in range(9):
        position = opening
        if j < 7:
            position = q[j] + wp.randf(seed, -noise, noise)
        joint_pos[world, j] = position
        joint_vel[world, j] = 0.0
        joint_pos_target[world, j] = wp.where(j < 7, position, target)


arm = Term(warp=_arm, random=True)
"""Sample arm joint angles [rad] and finger openings [m], zero velocities and set grasp preload."""


@wp.func
def _cups(
    world: int,
    body_link_pose_w: wp.array2d(dtype=wp.transformf),
    body_ids: wp.array(dtype=int),
    env_origins: wp.array(dtype=wp.vec3f),
    source_pose: wp.array(dtype=wp.transformf),
    source_vel: wp.array(dtype=wp.spatial_vectorf),
    target_pose: wp.array(dtype=wp.transformf),
    target_vel: wp.array(dtype=wp.spatial_vectorf),
    approach: wp.vec3f,
    radius: wp.vec2f,
    held: bool,
    rng: wp.int32,
):
    seed = wp.rand_init(rng)
    tool = tcp_pose(body_link_pose_w[world, body_ids[0]], _TCP)
    origin = env_origins[world]
    forward = wp.transform_vector(tool, _UP)
    rotation = wp.transform_get_rotation(tool) * wp.quat_inverse(_GRASP)
    grasp = wp.transform_get_translation(tool)
    if not held:
        # Table starts approach a side of the upright square cup with an open gripper.
        rotation = wp.quat_from_axis_angle(_UP, wp.atan2(forward[1], forward[0]))
        grasp += forward * wp.randf(seed, approach[0], approach[1])
        grasp += wp.cross(_UP, forward) * wp.randf(seed, -approach[2], approach[2])
        grasp[2] = origin[2] + CUP_GRASP_HEIGHT
    side = wp.randi(seed, 0, 4)
    rotation = rotation * wp.quat_from_axis_angle(_UP, float(side) * 0.5 * wp.pi)
    axis = wp.quat_rotate(rotation, _UP)
    base = grasp - axis * CUP_GRASP_HEIGHT
    source_pose[world] = wp.transformf(base, rotation)
    source_vel[world] = wp.spatial_vectorf()
    # At delivery the receiver is under the mouth. At pickup leave the arm a clear approach.
    center = base + axis * _MOUTH
    angle = wp.randf(seed, -wp.pi, wp.pi)
    distance = wp.randf(seed, radius[0], radius[1])
    receiver = center + wp.vec3f(distance * wp.cos(angle), distance * wp.sin(angle), 0.0)
    receiver[2] = origin[2]
    target_pose[world] = wp.transformf(receiver, wp.quat_identity())
    target_vel[world] = wp.spatial_vectorf()


cups = Term(warp=_cups, random=True)
"""Place the source and receiver in world coordinates from the sampled hand pose, at rest."""


def _contact_buffers(ctx: TermContext) -> None:
    backend = ctx.scene_data.sim.backend_manager.backend
    ctx.cache["backend"] = backend
    ctx.cache["distance"] = wp.empty(backend.contacts.rigid_contact_max, dtype=float, device=backend.device)
    ctx.cache["robot"] = wp.array(
        ["/Robot/" in label for label in backend.model.shape_label], dtype=wp.bool, device=backend.device
    )


@wp.kernel
def _penetration(
    count: wp.array(dtype=int),
    shape0: wp.array(dtype=int),
    shape1: wp.array(dtype=int),
    worlds: wp.array(dtype=int),
    robot: wp.array(dtype=wp.bool),
    distance: wp.array(dtype=float),
    out: wp.array(dtype=float),
):
    i = wp.tid()
    if i < count[0] and distance[i] < 0.0:
        a, b = shape0[i], shape1[i]
        if robot[a] or robot[b]:
            wp.atomic_max(out, worlds[wp.where(robot[a], a, b)], -distance[i])


def _robot_penetration(cache, out):
    # Query the proposed poses without advancing physics or disturbing the finger preload.
    backend = cache["backend"]
    model, state, contacts = backend.model, backend.state_0, backend.contacts
    backend.collision_pipeline.collide(state, contacts)
    newton.eval_rigid_contact_kinematics(model, state, contacts, out_distance=cache["distance"])
    out.zero_()
    wp.launch(
        _penetration,
        contacts.rigid_contact_max,
        inputs=[
            contacts.rigid_contact_count,
            contacts.rigid_contact_shape0,
            contacts.rigid_contact_shape1,
            model.shape_world,
            cache["robot"],
            cache["distance"],
        ],
        outputs=[out],
        device=out.device,
    )


robot_penetration = Term(warp=_robot_penetration, init=_contact_buffers)
"""Deepest robot contact [m] with itself, the table or either cup in a proposed start."""


@wp.func
def _invalid(
    world: int,
    source: wp.array(dtype=wp.transformf),
    target: wp.array(dtype=wp.transformf),
    body_link_pose_w: wp.array2d(dtype=wp.transformf),
    body_ids: wp.array(dtype=int),
    env_origins: wp.array(dtype=wp.vec3f),
    held: bool,
    penetration: wp.array(dtype=float),
) -> bool:
    # Allow sub-millimeter contact at the fixed base and the fingers of a held start.
    if penetration[world] > 0.00025:
        return True
    origin = env_origins[world]
    base = wp.transform_get_translation(source[world]) - origin
    receiver = wp.transform_get_translation(target[world]) - origin
    if receiver[0] < 0.18 or receiver[0] > 0.90 or wp.abs(receiver[1]) > 0.37:
        return True
    if base[0] < 0.25 or base[0] > 0.85 or wp.abs(base[1]) > 0.40 or cups_overlap(source[world], target[world], 0.005):
        return True
    tool = tcp_pose(body_link_pose_w[world, body_ids[0]], _TCP)
    tcp = wp.transform_get_translation(tool) - origin
    if held:
        # Project the entire cup onto the table normal, including the mouth when inverted.
        vertical = wp.quat_rotate_inv(wp.transform_get_rotation(source[world]), _UP)
        lowest = base[2] + wp.min(0.0, _MOUTH * vertical[2])
        if lowest < _HALF_WIDTH * (wp.abs(vertical[0]) + wp.abs(vertical[1])) + 0.002:
            return True
    elif tcp[2] < CUP_GRASP_HEIGHT - 0.012:
        return True
    # Near the table, reserve the horizontal sweep of the wrist and fingers plus the receiver half-diagonal.
    forward = wp.transform_vector(tool, _UP)
    direction = wp.normalize(wp.vec2f(forward[0], forward[1]))
    offset = wp.vec2f(receiver[0] - tcp[0], receiver[1] - tcp[1])
    nearest = direction * wp.clamp(wp.dot(offset, direction), -0.35, 0.0)
    return tcp[2] < 0.18 and wp.length(offset - nearest) < 0.23


invalid = Term(warp=_invalid)
"""Reject overlapping cups, out-of-bounds placements and insufficient table or wrist clearance."""


@wp.func
def _reset_info(world: int, command: wp.array2d(dtype=float), goal: float, held: bool):
    command[world, 0] = goal
    command[world, 1] = float(held)


reset_info = Term(warp=_reset_info, shape=("worlds", 2), params={"goal": 1.0, "held": False})
"""Store the next progress goal and whether the start already has a grasp, in that order."""


def _layout(ctx: TermContext) -> None:
    # The cup may already have moved when the task is rebuilt on a running scene.
    pose = ctx.entity("source_pose").data.default_root_pose.torch[0].clone()
    pose[:3] += ctx.scene_data.data("scene", "env_origins").torch[0]
    default_state = ctx.entity("positions").data.default_particle_state_w
    if default_state is None:
        raise RuntimeError("Franka Pour media has no default particle state after physics initialization.")
    particle_state_w = default_state.torch[0]
    source_quat = pose[None, 3:7].expand(particle_state_w.shape[0], -1)
    pos = math_utils.quat_apply_inverse(
        source_quat,
        particle_state_w[:, :3] - pose[None, :3],
    )
    vel = math_utils.quat_apply_inverse(source_quat, particle_state_w[:, 3:])
    if not bool(torch.isfinite(pos).all() & torch.isfinite(vel).all()):
        raise RuntimeError("Franka Pour generated a non-finite source-cup particle layout.")
    source_lower = torch.as_tensor(SOURCE_CUP_GEOMETRY.inner_bounds[0], device=particle_state_w.device)
    source_upper = torch.as_tensor(SOURCE_CUP_GEOMETRY.inner_bounds[1], device=particle_state_w.device)
    if not bool(((pos >= source_lower) & (pos <= source_upper)).all()):
        raise RuntimeError("Franka Pour generated particles outside the source-cup cavity.")
    ctx.cache["position"] = wp.from_torch(pos.contiguous(), dtype=wp.vec3f)
    ctx.cache["velocity"] = wp.from_torch(vel.contiguous(), dtype=wp.vec3f)


@wp.kernel
def _fill(
    mask: wp.array(dtype=wp.bool),
    source_pose: wp.array(dtype=wp.transformf),
    position: wp.array(dtype=wp.vec3f),
    velocity: wp.array(dtype=wp.vec3f),
    positions: wp.array2d(dtype=wp.vec3f),
    velocities: wp.array2d(dtype=wp.vec3f),
):
    world, particle = wp.tid()
    if mask[world]:
        positions[world, particle] = wp.transform_point(source_pose[world], position[particle])
        velocities[world, particle] = wp.transform_vector(source_pose[world], velocity[particle])


def _refill(mask, source_pose, positions, velocities, cache):
    wp.launch(
        _fill,
        positions.shape,
        inputs=[mask, source_pose, cache["position"], cache["velocity"]],
        outputs=[positions, velocities],
        device=positions.device,
    )


refill = Term(warp=_refill, init=_layout)
"""Transform the cup-local particle lattice and velocities into the restored source pose in world space."""
