# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Terms of the lift tasks, the MDP2 counterparts of :mod:`isaaclab_tasks.core.lift.mdp`.

Poses are ``wp.transformf`` with ``(x, y, z, w)`` quaternions. Contact terms read ``normal_force_matrix_w`` of the
fingertip sensor, the normal forces of each fingertip against the object.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import torch
import warp as wp
from isaaclab_experimental.mdp2 import State, Term, TermContext

import isaaclab.sim as sim_utils
from isaaclab import cloner
from isaaclab.utils import math as math_utils

if TYPE_CHECKING:
    from isaaclab.assets import RigidObject

# Contacts.


@wp.func
def _contact_force(world: int, forces: wp.array3d(dtype=wp.vec3f), body: int) -> float:
    """Return the magnitude of a fingertip's normal force against the filter objects."""
    total = wp.vec3f(0.0)
    for f in range(forces.shape[2]):
        total = total + forces[world, body, f]
    return wp.length(total)


def _contact_forces_torch(forces: torch.Tensor, body_ids: torch.Tensor) -> torch.Tensor:
    return forces[:, body_ids].sum(dim=2).norm(dim=-1)


@wp.func
def _max_contact_force(
    world: int, normal_force_matrix_w: wp.array3d(dtype=wp.vec3f), body_ids: wp.array(dtype=wp.int32)
) -> float:
    force = float(0.0)
    for k in range(body_ids.shape[0]):
        force = wp.max(force, _contact_force(world, normal_force_matrix_w, body_ids[k]))
    return force


def _max_contact_force_torch(normal_force_matrix_w: torch.Tensor, body_ids: torch.Tensor) -> torch.Tensor:
    return _contact_forces_torch(normal_force_matrix_w, body_ids).amax(-1)


max_contact_force = Term(torch=_max_contact_force_torch, warp=_max_contact_force)
"""Largest normal force [N] of the ``body_ids`` fingertips against the object.

The task keeps it as two quantities, ``thumb_force`` and ``finger_force`` of the other fingers: the object is
grasped when both exceed a threshold.
"""


@wp.func
def _grasped(
    world: int, thumb_force: wp.array(dtype=float), finger_force: wp.array(dtype=float), threshold: float
) -> bool:
    """Return whether the thumb and at least one other finger touch the object harder than ``threshold``."""
    return thumb_force[world] > threshold and finger_force[world] > threshold


def _grasped_torch(thumb_force: torch.Tensor, finger_force: torch.Tensor, threshold: float) -> torch.Tensor:
    return (thumb_force > threshold) & (finger_force > threshold)


@wp.func
def _contacts(
    world: int, thumb_force: wp.array(dtype=float), finger_force: wp.array(dtype=float), threshold: float
) -> float:
    return wp.where(_grasped(world, thumb_force, finger_force, threshold), 1.0, 0.0)


def _contacts_torch(thumb_force: torch.Tensor, finger_force: torch.Tensor, *, threshold: float) -> torch.Tensor:
    return _grasped_torch(thumb_force, finger_force, threshold).float()


contacts = Term(torch=_contacts_torch, warp=_contacts)
"""1 where the thumb and at least one other finger touch the object harder than ``threshold``, else 0."""


@wp.func
def _contact_count(
    world: int, normal_force_matrix_w: wp.array3d(dtype=wp.vec3f), body_ids: wp.array(dtype=wp.int32), threshold: float
) -> float:
    count = float(0.0)
    for k in range(body_ids.shape[0]):
        if _contact_force(world, normal_force_matrix_w, body_ids[k]) > threshold:
            count += 1.0
    return count / float(body_ids.shape[0])


def _contact_count_torch(
    normal_force_matrix_w: torch.Tensor, body_ids: torch.Tensor, *, threshold: float
) -> torch.Tensor:
    return (_contact_forces_torch(normal_force_matrix_w, body_ids) > threshold).float().mean(-1)


contact_count = Term(torch=_contact_count_torch, warp=_contact_count)
"""Fraction of the ``body_ids`` fingertips that touch the object harder than ``threshold``."""


# Object and goal.


@wp.func
def _goal_error(
    world: int,
    command: wp.array2d(dtype=float),
    root_link_pose_w: wp.array(dtype=wp.transformf),
    object_pose_w: wp.array(dtype=wp.transformf),
) -> float:
    goal = wp.transform_point(
        root_link_pose_w[world], wp.vec3f(command[world, 0], command[world, 1], command[world, 2])
    )
    return wp.length(wp.transform_get_translation(object_pose_w[world]) - goal)


def _goal_error_torch(
    command: torch.Tensor, root_link_pose_w: torch.Tensor, object_pose_w: torch.Tensor
) -> torch.Tensor:
    goal, _ = math_utils.combine_frame_transforms(root_link_pose_w[:, :3], root_link_pose_w[:, 3:7], command[:, :3])
    return (object_pose_w[:, :3] - goal).norm(dim=-1)


goal_error = Term(torch=_goal_error_torch, warp=_goal_error)
"""Distance [m] from the object to the commanded position, which is in the robot's root frame."""


@wp.func
def _succeeded(
    world: int,
    goal_error: wp.array(dtype=float),
    thumb_force: wp.array(dtype=float),
    finger_force: wp.array(dtype=float),
    succeeded: wp.array(dtype=float),
    distance: float,
    contact_threshold: float,
) -> float:
    if goal_error[world] < distance and _grasped(world, thumb_force, finger_force, contact_threshold):
        succeeded[world] = 1.0
    return succeeded[world]


def _succeeded_torch(
    goal_error: torch.Tensor,
    thumb_force: torch.Tensor,
    finger_force: torch.Tensor,
    succeeded: torch.Tensor,
    *,
    distance: float,
    contact_threshold: float,
) -> torch.Tensor:
    reached = (goal_error < distance) & _grasped_torch(thumb_force, finger_force, contact_threshold)
    succeeded.copy_(torch.where(reached, 1.0, succeeded))
    return succeeded


succeeded = Term(torch=_succeeded_torch, warp=_succeeded, state={"succeeded": State()})
"""1 once the grasped object has been within ``distance`` of the goal in the episode, else 0.

A quantity that the curriculum and the reset bank read when the episode ends.
"""


@wp.func
def _object_ee_distance(
    world: int,
    body_link_pose_w: wp.array2d(dtype=wp.transformf),
    body_ids: wp.array(dtype=wp.int32),
    object_pose_w: wp.array(dtype=wp.transformf),
    thumb_force: wp.array(dtype=float),
    finger_force: wp.array(dtype=float),
    std: float,
    contact_threshold: float,
    offset: wp.vec3f,
    no_contact_scale: float,
) -> float:
    object_position = wp.transform_get_translation(object_pose_w[world])
    distance = float(0.0)
    for k in range(body_ids.shape[0]):
        body_position = wp.transform_point(body_link_pose_w[world, body_ids[k]], offset)
        distance = wp.max(distance, wp.length(body_position - object_position))

    grasped = _grasped(world, thumb_force, finger_force, contact_threshold)
    return (1.0 - wp.tanh(distance / std)) * wp.where(grasped, 1.0, no_contact_scale)


def _object_ee_distance_torch(
    body_link_pose_w: torch.Tensor,
    body_ids: torch.Tensor,
    object_pose_w: torch.Tensor,
    thumb_force: torch.Tensor,
    finger_force: torch.Tensor,
    *,
    std: float,
    contact_threshold: float,
    offset: tuple[float, float, float],
    no_contact_scale: float,
) -> torch.Tensor:
    body = body_link_pose_w[:, body_ids]
    # Per axis from host floats: a host copy cannot be captured in a CUDA graph.
    offsets = torch.empty_like(body[..., :3])
    for axis, value in enumerate(offset):
        offsets[..., axis] = value
    points = body[..., :3] + math_utils.quat_apply(body[..., 3:7], offsets)
    distance = (points - object_pose_w[:, None, :3]).norm(dim=-1).amax(dim=-1)
    grasped = _grasped_torch(thumb_force, finger_force, contact_threshold)
    return (1.0 - torch.tanh(distance / std)) * torch.where(grasped, 1.0, no_contact_scale)


object_ee_distance = Term(torch=_object_ee_distance_torch, warp=_object_ee_distance)
"""``1 - tanh(d / std)`` of the largest distance ``d`` from the ``body_ids`` bodies to the object.

Distances are measured from ``offset`` in each body's frame, such as the point between the jaws of a gripper whose
body origin is far from it, and scaled by ``no_contact_scale`` unless the object is grasped with forces above
``contact_threshold``.
"""


@wp.func
def _position_command_progress(
    world: int,
    command: wp.array2d(dtype=float),
    goal_error: wp.array(dtype=float),
    thumb_force: wp.array(dtype=float),
    finger_force: wp.array(dtype=float),
    best_error: wp.array(dtype=float),
    last_command: wp.array2d(dtype=float),
    min_improvement: float,
    contact_threshold: float,
) -> float:
    error = goal_error[world]

    # The best error restarts with a new episode or command.
    best = best_error[world]
    for k in range(command.shape[1]):
        if command[world, k] != last_command[world, k]:
            best = wp.inf
        last_command[world, k] = command[world, k]
    if best == wp.inf:
        best = error

    paid = _grasped(world, thumb_force, finger_force, contact_threshold) and error < best - min_improvement
    if paid:
        best = error
    best_error[world] = best
    return wp.where(paid, 1.0, 0.0)


def _position_command_progress_torch(
    command: torch.Tensor,
    goal_error: torch.Tensor,
    thumb_force: torch.Tensor,
    finger_force: torch.Tensor,
    best_error: torch.Tensor,
    last_command: torch.Tensor,
    *,
    min_improvement: float,
    contact_threshold: float,
) -> torch.Tensor:
    restart = (command != last_command).any(-1) | best_error.isinf()
    best = torch.where(restart, goal_error, best_error)
    paid = _grasped_torch(thumb_force, finger_force, contact_threshold) & (goal_error < best - min_improvement)

    best_error.copy_(torch.where(paid, goal_error, best))
    last_command.copy_(command)
    return paid.float()


position_command_progress = Term(
    torch=_position_command_progress_torch,
    warp=_position_command_progress,
    state={"best_error": State(initial=float("inf")), "last_command": State(shape=("worlds", "command"))},
)
"""1 each time the grasped object gets ``min_improvement`` closer to the commanded position than ever before.

The best error restarts on episode resets and when the command changes, so ground already credited cannot be earned
again by backing off.
"""


@wp.func
def _success_reward(
    world: int,
    goal_error: wp.array(dtype=float),
    thumb_force: wp.array(dtype=float),
    finger_force: wp.array(dtype=float),
    pos_std: float,
    contact_threshold: float,
) -> float:
    if not _grasped(world, thumb_force, finger_force, contact_threshold):
        return 0.0
    closeness = 1.0 - wp.tanh(goal_error[world] / pos_std)
    return closeness * closeness


def _success_reward_torch(
    goal_error: torch.Tensor,
    thumb_force: torch.Tensor,
    finger_force: torch.Tensor,
    *,
    pos_std: float,
    contact_threshold: float,
) -> torch.Tensor:
    closeness = 1.0 - torch.tanh(goal_error / pos_std)
    return closeness.square() * _grasped_torch(thumb_force, finger_force, contact_threshold)


success_reward = Term(torch=_success_reward_torch, warp=_success_reward)
"""``(1 - tanh(e / pos_std))^2`` of the goal position error ``e``, while the object is grasped.

MDP1's orientation factor is left out: the lift task tracks the position only.
"""


@wp.func
def _abnormal_robot(
    world: int,
    joint_vel: wp.array2d(dtype=float),
    joint_vel_limits: wp.array2d(dtype=float),
    joint_ids: wp.array(dtype=wp.int32),
    factor: float,
) -> float:
    for k in range(joint_ids.shape[0]):
        j = joint_ids[k]
        if wp.abs(joint_vel[world, j]) > factor * joint_vel_limits[world, j]:
            return 1.0
    return 0.0


def _abnormal_robot_torch(
    joint_vel: torch.Tensor, joint_vel_limits: torch.Tensor, joint_ids: torch.Tensor, *, factor: float
) -> torch.Tensor:
    return (joint_vel[:, joint_ids].abs() > factor * joint_vel_limits[:, joint_ids]).any(-1).float()


abnormal_robot = Term(torch=_abnormal_robot_torch, warp=_abnormal_robot, params={"factor": 1.0})
"""1 where a joint speed exceeds ``factor`` times its ``joint_vel_limits``, such as the soft limits or the solver's,
a quantity that both ends the episode and is penalized.

MDP1 rewards the termination itself, except where the episode also times out; this term ignores time-outs.
"""


@wp.func
def _out_of_bound(
    world: int,
    object_pose_w: wp.array(dtype=wp.transformf),
    object_vel_w: wp.array(dtype=wp.spatial_vectorf),
    env_origins: wp.array(dtype=wp.vec3f),
    progress: wp.array(dtype=float),
    in_bound_range: wp.types.matrix(shape=(3, 2), dtype=wp.float32),
    final_in_bound_range: wp.types.matrix(shape=(3, 2), dtype=wp.float32),
) -> bool:
    bounds = in_bound_range + (final_in_bound_range - in_bound_range) * progress[world]
    pose = object_pose_w[world]
    velocity = object_vel_w[world]
    position = wp.transform_get_translation(pose) - env_origins[world]
    rotation = wp.transform_get_rotation(pose)

    outside = bool(False)
    for axis in range(3):
        outside = outside or position[axis] < bounds[axis, 0] or position[axis] > bounds[axis, 1]
        outside = outside or not wp.isfinite(position[axis])
        outside = outside or not wp.isfinite(velocity[axis]) or not wp.isfinite(velocity[3 + axis])
    for k in range(4):
        outside = outside or not wp.isfinite(rotation[k])
    return outside


def _out_of_bound_torch(
    object_pose_w: torch.Tensor,
    object_vel_w: torch.Tensor,
    env_origins: torch.Tensor,
    progress: torch.Tensor,
    *,
    in_bound_range: tuple[tuple[float, float], ...],
    final_in_bound_range: tuple[tuple[float, float], ...],
) -> torch.Tensor:
    position = object_pose_w[:, :3] - env_origins
    outside = ~(object_pose_w.isfinite().all(-1) & object_vel_w.isfinite().all(-1))

    # Bounds from host floats: a host copy cannot be captured in a CUDA graph.
    for axis, (initial, final) in enumerate(zip(in_bound_range, final_in_bound_range)):
        low = initial[0] + (final[0] - initial[0]) * progress
        high = initial[1] + (final[1] - initial[1]) * progress
        outside |= (position[:, axis] < low) | (position[:, axis] > high)
    return outside


out_of_bound = Term(torch=_out_of_bound_torch, warp=_out_of_bound)
"""Whether the object left its bounds (x, y, z pairs relative to the environment origin), or its state is not finite.

The bounds move from ``in_bound_range`` to ``final_in_bound_range`` with a curriculum's ``progress`` input.
"""


# Observations.


@wp.func
def _object_pose_b(
    world: int,
    element: int,
    root_link_pose_w: wp.array(dtype=wp.transformf),
    object_pose_w: wp.array(dtype=wp.transformf),
) -> float:
    pose = wp.transform_inverse(root_link_pose_w[world]) * object_pose_w[world]
    if element < 3:
        return wp.transform_get_translation(pose)[element]
    return wp.transform_get_rotation(pose)[element - 3]


def _object_pose_b_torch(root_link_pose_w: torch.Tensor, object_pose_w: torch.Tensor) -> torch.Tensor:
    position, quat = math_utils.subtract_frame_transforms(
        root_link_pose_w[:, :3], root_link_pose_w[:, 3:7], object_pose_w[:, :3], object_pose_w[:, 3:7]
    )
    return torch.cat([position, quat], dim=-1)


object_pose_b = Term(torch=_object_pose_b_torch, warp=_object_pose_b, shape=("worlds", 7))
"""Pose ``(x, y, z, qx, qy, qz, qw)`` of the object in the robot's root frame."""


@wp.func
def _body_state_b(
    world: int,
    body: int,
    element: int,
    body_link_pose_w: wp.array2d(dtype=wp.transformf),
    root_link_pose_w: wp.array(dtype=wp.transformf),
    body_ids: wp.array(dtype=wp.int32),
) -> float:
    pose = wp.transform_inverse(root_link_pose_w[world]) * body_link_pose_w[world, body_ids[body]]
    if element < 3:
        return wp.transform_get_translation(pose)[element]
    return wp.transform_get_rotation(pose)[element - 3]


def _body_state_b_torch(
    body_link_pose_w: torch.Tensor, root_link_pose_w: torch.Tensor, body_ids: torch.Tensor
) -> torch.Tensor:
    body = body_link_pose_w[:, body_ids]
    root = root_link_pose_w[:, None].expand_as(body)
    position, quat = math_utils.subtract_frame_transforms(root[..., :3], root[..., 3:7], body[..., :3], body[..., 3:7])
    return torch.cat([position, quat], dim=-1)


body_state_b = Term(torch=_body_state_b_torch, warp=_body_state_b, shape=("worlds", "body_ids", 7))
"""Pose ``(x, y, z, qx, qy, qz, qw)`` of each of the ``body_ids`` bodies in the robot's root frame."""


@wp.func
def _fingers_contact_force_b(
    world: int,
    body: int,
    axis: int,
    normal_force_matrix_w: wp.array3d(dtype=wp.vec3f),
    root_link_pose_w: wp.array(dtype=wp.transformf),
    body_ids: wp.array(dtype=wp.int32),
) -> float:
    total = wp.vec3f(0.0)
    for f in range(normal_force_matrix_w.shape[2]):
        total = total + normal_force_matrix_w[world, body_ids[body], f]
    return wp.quat_rotate_inv(wp.transform_get_rotation(root_link_pose_w[world]), total)[axis]


def _fingers_contact_force_b_torch(
    normal_force_matrix_w: torch.Tensor, root_link_pose_w: torch.Tensor, body_ids: torch.Tensor
) -> torch.Tensor:
    forces = normal_force_matrix_w[:, body_ids].sum(dim=2)
    root = root_link_pose_w[:, None, 3:7].expand(-1, forces.shape[1], -1)
    return math_utils.quat_apply_inverse(root, forces)


fingers_contact_force_b = Term(
    torch=_fingers_contact_force_b_torch, warp=_fingers_contact_force_b, shape=("worlds", "body_ids", 3)
)
"""Normal force of each of the ``body_ids`` fingertips against the object, in the robot's root frame."""


def _sample_points(ctx: TermContext, *, num_points: int) -> None:
    ctx.state["points"].copy_(sample_object_point_cloud(ctx.entity("object_pose_w"), num_points))


@wp.func
def _object_point_cloud_b(
    world: int,
    point: int,
    axis: int,
    root_link_pose_w: wp.array(dtype=wp.transformf),
    object_pose_w: wp.array(dtype=wp.transformf),
    points: wp.array3d(dtype=float),
    num_points: int,
) -> float:
    local = wp.vec3f(points[world, point, 0], points[world, point, 1], points[world, point, 2])
    position_w = wp.transform_point(object_pose_w[world], local)
    return wp.transform_point(wp.transform_inverse(root_link_pose_w[world]), position_w)[axis]


def _object_point_cloud_b_torch(
    root_link_pose_w: torch.Tensor, object_pose_w: torch.Tensor, points: torch.Tensor, *, num_points: int
) -> torch.Tensor:
    object_pose = object_pose_w[:, None].expand(-1, num_points, -1)
    position_w = math_utils.quat_apply(object_pose[..., 3:7], points) + object_pose[..., :3]
    root = root_link_pose_w[:, None].expand(-1, num_points, -1)
    position, _ = math_utils.subtract_frame_transforms(root[..., :3], root[..., 3:7], position_w)
    return position


object_point_cloud_b = Term(
    torch=_object_point_cloud_b_torch,
    warp=_object_point_cloud_b,
    shape=("worlds", "num_points", 3),
    state={"points": State(shape=("worlds", "num_points", 3), persistent=True)},
    init=_sample_points,
)
"""``num_points`` points on the object's surface, in the robot's root frame.

The points are sampled once, in each object's frame, from the collision shapes of the object each world spawned.
"""


# Curriculum.


@wp.func
def _curriculum_gravity(
    world: int,
    gravity_w: wp.array(dtype=wp.vec3f),
    progress: wp.array(dtype=float),
    initial_gravity: wp.vec3f,
    final_gravity: wp.vec3f,
):
    gravity_w[world] = initial_gravity + (final_gravity - initial_gravity) * progress[world]


def _curriculum_gravity_torch(
    mask: torch.Tensor,
    gravity_w: torch.Tensor,
    progress: torch.Tensor,
    *,
    initial_gravity: tuple[float, float, float],
    final_gravity: tuple[float, float, float],
) -> None:
    # Per axis from host floats: a host copy cannot be captured in a CUDA graph.
    for axis, (initial, final) in enumerate(zip(initial_gravity, final_gravity)):
        value = initial + (final - initial) * progress
        gravity_w[:, axis] = torch.where(mask, value, gravity_w[:, axis])


curriculum_gravity = Term(torch=_curriculum_gravity_torch, warp=_curriculum_gravity)
"""Set the gravity of the reset worlds between ``initial_gravity`` and ``final_gravity`` by a curriculum's
``progress`` input, like MDP1's ``randomize_physics_scene_gravity`` with its range moved by the curriculum."""


# Point clouds, sampled once in each object's frame.


def sample_object_point_cloud(asset: RigidObject, num_points: int) -> torch.Tensor:
    """Return ``num_points`` surface points of the object of each world, ``(num_worlds, num_points, 3)``.

    Each object that a multi-asset spawner can choose is sampled once: area-weighted surface samples, twice as many
    as needed, thinned by farthest point sampling. Worlds that spawned the same object get the same points.
    """
    import trimesh  # noqa: PLC0415

    from pxr import UsdGeom  # noqa: PLC0415

    from isaaclab.utils.mesh import (  # noqa: PLC0415
        PRIMITIVE_MESH_TYPES,
        create_trimesh_from_geom_mesh,
        create_trimesh_from_geom_shape,
    )

    points = torch.zeros(asset.num_instances, num_points, 3, device=asset.device)
    stage = sim_utils.get_current_stage()
    xform_cache = UsdGeom.XformCache()
    plan = sim_utils.SimulationContext.from_stage(stage).get_clone_plan()
    source_paths = cloner.path.get_asset_prototype_paths(plan)

    for index in cloner.path.get_asset_prototypes(plan, asset.cfg.prim_path):
        env_ids, _ = cloner.query.get_asset_prototype_unique_world_index(plan.topology, index)
        if not len(env_ids):
            continue
        root = stage.GetPrimAtPath(source_paths[index])
        root_from_world = xform_cache.GetLocalToWorldTransform(root).GetInverse()
        prims = sim_utils.get_all_matching_child_prims(
            source_paths[index], predicate=lambda prim: prim.GetTypeName() in [*PRIMITIVE_MESH_TYPES, "Mesh"]
        )

        # Sample each shape, then thin the samples of all shapes together.
        samples = []
        for prim in prims:
            is_mesh = prim.GetTypeName() == "Mesh"
            mesh = create_trimesh_from_geom_mesh(prim) if is_mesh else create_trimesh_from_geom_shape(prim)
            surface, _ = trimesh.sample.sample_surface(mesh, 2 * num_points)
            surface = torch.from_numpy(surface.astype(np.float32))
            surface = surface[_farthest_points(surface, num_points)]

            # Express the samples in the object's frame. USD matrices act on row vectors.
            matrix = xform_cache.GetLocalToWorldTransform(prim) * root_from_world
            matrix = torch.tensor([[matrix[r][c] for c in range(4)] for r in range(4)], dtype=torch.float32)
            surface = torch.cat([surface, torch.ones(len(surface), 1)], dim=1) @ matrix
            samples.append(surface[:, :3])
        samples = torch.cat(samples)
        samples = samples[_farthest_points(samples, num_points)]

        scale = root.GetAttribute("xformOp:scale")
        if scale and scale.Get() is not None:
            samples = samples * torch.tensor(scale.Get(), dtype=torch.float32)
        points[torch.as_tensor(env_ids, device=asset.device)] = samples.to(asset.device)
    return points


def _farthest_points(points: torch.Tensor, count: int) -> torch.Tensor:
    """Return the indices of ``count`` points spread as far apart as possible, starting from a random one."""
    if count >= len(points):
        return torch.arange(len(points))

    chosen = torch.zeros(count, dtype=torch.long)
    nearest = torch.full((len(points),), float("inf"))
    farthest = torch.randint(len(points), (1,))
    for k in range(count):
        chosen[k] = farthest
        # Distances from the chosen point only: the full pairwise matrix is quadratic in the samples.
        nearest = torch.minimum(nearest, (points - points[farthest]).norm(dim=-1))
        farthest = torch.argmax(nearest)
    return chosen
