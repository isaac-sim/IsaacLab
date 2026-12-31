# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Start states of the lift tasks: the events that pose the robot and the object, and the clearance criteria of a
reset bank.

The clearance criteria are terminations that are true where a drawn state is invalid. They check the object's surface
points and the vertices of the robot's collision meshes, as Python hooks that take the robot and the object, keep Warp
meshes in their cache, and run between CUDA graphs: only the prefill of a reset bank runs them, once, before training.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

import numpy as np
import torch
import warp as wp
from isaaclab_experimental.mdp2 import State, Term, TermContext

import isaaclab.sim as sim_utils
from isaaclab import cloner

from .mdp import sample_object_point_cloud

if TYPE_CHECKING:
    from pxr import Usd

    from isaaclab.assets import Articulation, RigidObject

FAR = wp.constant(1.0e6)
"""Clearance [m] of a world before any of its points is checked."""


@wp.func
def _slab_clearance_of(
    point: wp.vec3f,
    slab_top: wp.array(dtype=float),
    slab_bounds: wp.array2d(dtype=float),
    slab_bounded: wp.array2d(dtype=wp.bool),
    margin: float,
) -> float:
    """Return the height of a point, in its environment's frame, above the highest slab it is over."""
    clearance = float(FAR)
    for s in range(slab_top.shape[0]):
        over = True
        for axis in range(2):
            low = slab_bounds[s, 2 * axis] - margin
            high = slab_bounds[s, 2 * axis + 1] + margin
            if slab_bounded[s, axis] and (point[axis] < low or point[axis] > high):
                over = False
        if over:
            clearance = wp.min(clearance, point[2] - slab_top[s])
    return clearance


@wp.kernel
def _object_points_slab_clearance(
    points: wp.array2d(dtype=wp.vec3f),
    object_pose_w: wp.array(dtype=wp.transformf),
    env_origins: wp.array(dtype=wp.vec3f),
    slab_top: wp.array(dtype=float),
    slab_bounds: wp.array2d(dtype=float),
    slab_bounded: wp.array2d(dtype=wp.bool),
    margin: float,
    clearance: wp.array(dtype=float),
):
    world, k = wp.tid()
    point = wp.transform_point(object_pose_w[world], points[world, k]) - env_origins[world]
    wp.atomic_min(clearance, world, _slab_clearance_of(point, slab_top, slab_bounds, slab_bounded, margin))


@wp.kernel
def _robot_vertices_slab_clearance(
    vertices: wp.array(dtype=wp.vec3f),
    vertex_body: wp.array(dtype=wp.int32),
    body_link_pose_w: wp.array2d(dtype=wp.transformf),
    env_origins: wp.array(dtype=wp.vec3f),
    slab_top: wp.array(dtype=float),
    slab_bounds: wp.array2d(dtype=float),
    slab_bounded: wp.array2d(dtype=wp.bool),
    margin: float,
    clearance: wp.array(dtype=float),
):
    world, k = wp.tid()
    point = wp.transform_point(body_link_pose_w[world, vertex_body[k]], vertices[k]) - env_origins[world]
    wp.atomic_min(clearance, world, _slab_clearance_of(point, slab_top, slab_bounds, slab_bounded, margin))


@wp.func
def _mesh_distance(
    mesh: wp.uint64, center: wp.vec3f, radius: float, point: wp.vec3f, min_clearance: float, max_distance: float
) -> float:
    """Return the signed distance from a point to a mesh, both in the mesh's frame, or ``FAR`` if it is far away."""
    # The distance to the bounding sphere is a lower bound, so the points it skips cannot fail the clearance.
    lower_bound = wp.length(point - center) - radius
    if lower_bound > min_clearance and lower_bound > 0.0:
        return FAR

    query = wp.mesh_query_point_sign_winding_number(mesh, point, max_distance)
    if not query.result:
        return FAR
    return query.sign * wp.length(point - wp.mesh_eval_position(mesh, query.face, query.u, query.v))


@wp.kernel
def _object_points_robot_clearance(
    points: wp.array2d(dtype=wp.vec3f),
    object_pose_w: wp.array(dtype=wp.transformf),
    body_link_pose_w: wp.array2d(dtype=wp.transformf),
    meshes: wp.array(dtype=wp.uint64),
    mesh_body: wp.array(dtype=wp.int32),
    mesh_center: wp.array(dtype=wp.vec3f),
    mesh_radius: wp.array(dtype=float),
    min_clearance: float,
    max_distance: float,
    clearance: wp.array(dtype=float),
):
    world, k = wp.tid()
    point_w = wp.transform_point(object_pose_w[world], points[world, k])
    distance = float(FAR)
    for m in range(meshes.shape[0]):
        point = wp.transform_point(wp.transform_inverse(body_link_pose_w[world, mesh_body[m]]), point_w)
        distance = wp.min(
            distance, _mesh_distance(meshes[m], mesh_center[m], mesh_radius[m], point, min_clearance, max_distance)
        )
    wp.atomic_min(clearance, world, distance)


@wp.kernel
def _robot_vertices_object_clearance(
    vertices: wp.array(dtype=wp.vec3f),
    vertex_body: wp.array(dtype=wp.int32),
    body_link_pose_w: wp.array2d(dtype=wp.transformf),
    object_pose_w: wp.array(dtype=wp.transformf),
    world_mesh: wp.array(dtype=wp.int32),
    meshes: wp.array(dtype=wp.uint64),
    mesh_center: wp.array(dtype=wp.vec3f),
    mesh_radius: wp.array(dtype=float),
    min_clearance: float,
    max_distance: float,
    clearance: wp.array(dtype=float),
):
    world, k = wp.tid()
    m = world_mesh[world]
    point_w = wp.transform_point(body_link_pose_w[world, vertex_body[k]], vertices[k])
    point = wp.transform_point(wp.transform_inverse(object_pose_w[world]), point_w)
    distance = _mesh_distance(meshes[m], mesh_center[m], mesh_radius[m], point, min_clearance, max_distance)
    wp.atomic_min(clearance, world, distance)


def _collision_meshes(root_prim: Usd.Prim, frame_of: Callable[[Usd.Prim], tuple[int, Usd.Prim] | None]) -> dict:
    """Return the enabled collision meshes under a prim, merged per owner and expressed in the owner's frame.

    ``frame_of(prim)`` returns the owner key and frame prim of a collision prim, or ``None`` to leave it out.
    """
    import trimesh  # noqa: PLC0415

    from pxr import UsdPhysics  # noqa: PLC0415

    from isaaclab.utils.mesh import (  # noqa: PLC0415
        PRIMITIVE_MESH_TYPES,
        create_trimesh_from_geom_mesh,
        create_trimesh_from_geom_shape,
    )

    def collides(prim: Usd.Prim) -> bool:
        if prim.GetTypeName() not in [*PRIMITIVE_MESH_TYPES, "Mesh"] or not prim.HasAPI(UsdPhysics.CollisionAPI):
            return False
        return UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get()

    meshes: dict = {}
    for prim in sim_utils.get_all_matching_child_prims(root_prim.GetPath(), collides, stage=root_prim.GetStage()):
        frame = frame_of(prim)
        if frame is None:
            continue
        owner, frame_prim = frame

        is_mesh = prim.GetTypeName() == "Mesh"
        mesh = create_trimesh_from_geom_mesh(prim) if is_mesh else create_trimesh_from_geom_shape(prim)
        mesh.apply_scale(sim_utils.resolve_prim_scale(prim))
        position, quat = sim_utils.resolve_prim_pose(prim, frame_prim)
        transform = trimesh.transformations.quaternion_matrix([quat[3], quat[0], quat[1], quat[2]])
        transform[:3, 3] = position
        mesh.apply_transform(transform)
        meshes.setdefault(owner, []).append(mesh)

    return {owner: trimesh.util.concatenate(parts) for owner, parts in meshes.items()}


def _robot_meshes(robot: Articulation, body_ids: torch.Tensor) -> dict:
    """Return the collision mesh of each of a robot's ``body_ids`` bodies that has one, in the body's frame."""
    body_id_of = {robot.body_names[index]: index for index in body_ids.tolist()}

    def body_frame(prim: Usd.Prim) -> tuple[int, Usd.Prim] | None:
        # Links nest in converted assets: the nearest selected body above a collider owns it.
        node = prim.GetParent()
        while node.IsValid() and node.GetName() not in body_id_of:
            node = node.GetParent()
        return (body_id_of[node.GetName()], node) if node.IsValid() else None

    return _collision_meshes(sim_utils.find_matching_prims(robot.cfg.prim_path, robot.stage)[0], body_frame)


def _object_meshes(target: RigidObject) -> tuple[list, np.ndarray]:
    """Return the collision mesh of each object that a scene spawned, and the index of each world's mesh."""
    stage = target.stage
    plan = sim_utils.SimulationContext.from_stage(stage).get_clone_plan()
    source_paths = cloner.path.get_asset_prototype_paths(plan)

    meshes, world_mesh = [], np.zeros(target.num_instances, dtype=np.int32)
    for index in cloner.path.get_asset_prototypes(plan, target.cfg.prim_path):
        env_ids, _ = cloner.query.get_asset_prototype_unique_world_index(plan.topology, index)
        if not len(env_ids):
            continue
        prim = stage.GetPrimAtPath(source_paths[index])
        mesh = _collision_meshes(prim, lambda _, prim=prim: (0, prim))[0]
        mesh.apply_scale(np.asarray(sim_utils.resolve_prim_scale(prim), dtype=np.float32))
        world_mesh[np.asarray(env_ids, dtype=np.int64)] = len(meshes)
        meshes.append(mesh)
    return meshes, world_mesh


def _warp_meshes(meshes: list, device: str) -> dict:
    """Return Warp meshes that support signed distance queries, with their bounding spheres."""
    centers = [mesh.vertices.mean(axis=0) for mesh in meshes]
    radii = [np.linalg.norm(mesh.vertices - center, axis=1).max() for mesh, center in zip(meshes, centers)]
    warp_meshes = [
        wp.Mesh(
            points=wp.array(mesh.vertices, dtype=wp.vec3f, device=device),
            indices=wp.array(mesh.faces.reshape(-1), dtype=wp.int32, device=device),
            support_winding_number=True,
        )
        for mesh in meshes
    ]
    return {
        "meshes": warp_meshes,  # Keeps the meshes alive.
        "ids": wp.array([mesh.id for mesh in warp_meshes], dtype=wp.uint64, device=device),
        "centers": wp.array(np.stack(centers), dtype=wp.vec3f, device=device),
        "radii": wp.array(radii, dtype=wp.float32, device=device),
    }


def _geometry(
    cache: dict, robot: Articulation, target: RigidObject, body_ids: torch.Tensor, num_object_points: int
) -> dict:
    """Return the object's surface points and the robot's collision vertices, built on the first call."""
    if cache:
        return cache

    device = robot.device
    robot_meshes = _robot_meshes(robot, body_ids)
    points = sample_object_point_cloud(target, num_object_points)
    vertex_body = np.concatenate([np.full(len(mesh.vertices), body) for body, mesh in robot_meshes.items()])

    cache["robot_meshes"] = robot_meshes
    cache["points"] = wp.from_torch(points.contiguous(), dtype=wp.vec3f)
    cache["vertices"] = wp.array(
        np.concatenate([mesh.vertices for mesh in robot_meshes.values()]), dtype=wp.vec3f, device=device
    )
    cache["vertex_body"] = wp.array(vertex_body, dtype=wp.int32, device=device)
    cache["clearance"] = wp.zeros(robot.num_instances, dtype=wp.float32, device=device)
    return cache


def _mesh_clearance(
    robot: Articulation,
    target: RigidObject,
    body_ids: torch.Tensor,
    body_link_pose_w: torch.Tensor,
    object_pose_w: torch.Tensor,
    cache: dict,
    *,
    min_clearance: float,
    num_object_points: int = 64,
) -> torch.Tensor:
    cache = _geometry(cache, robot, target, body_ids, num_object_points)
    device = cache["clearance"].device
    if "robot" not in cache:
        cache["robot"] = _warp_meshes(list(cache["robot_meshes"].values()), device)
        cache["mesh_body"] = wp.array(list(cache["robot_meshes"]), dtype=wp.int32, device=device)
        object_meshes, world_mesh = _object_meshes(target)
        cache["object"] = _warp_meshes(object_meshes, device)
        cache["world_mesh"] = wp.array(world_mesh, dtype=wp.int32, device=device)

    robot, target, clearance = cache["robot"], cache["object"], cache["clearance"]
    body_link_pose_w = wp.from_torch(body_link_pose_w, dtype=wp.transformf)
    object_pose_w = wp.from_torch(object_pose_w, dtype=wp.transformf)
    # The query horizon exceeds the clearance and plausible penetrations, so that contained points get a distance.
    limits = [min_clearance, max(4.0 * min_clearance, 0.15)]
    clearance.fill_(FAR)
    wp.launch(
        _object_points_robot_clearance,
        dim=cache["points"].shape,
        inputs=[
            cache["points"],
            object_pose_w,
            body_link_pose_w,
            robot["ids"],
            cache["mesh_body"],
            robot["centers"],
            robot["radii"],
            *limits,
        ],
        outputs=[clearance],
        device=device,
    )
    wp.launch(
        _robot_vertices_object_clearance,
        dim=(clearance.shape[0], len(cache["vertices"])),
        inputs=[
            cache["vertices"],
            cache["vertex_body"],
            body_link_pose_w,
            object_pose_w,
            cache["world_mesh"],
            target["ids"],
            target["centers"],
            target["radii"],
            *limits,
        ],
        outputs=[clearance],
        device=device,
    )
    return wp.to_torch(clearance) < min_clearance


mesh_clearance = Term(torch=_mesh_clearance, capturable=False)
"""Whether the object and the robot's ``body_ids`` bodies come closer than ``min_clearance``, or overlap.

Reset draws can place the object inside the arm, which the solver resolves ballistically when the episode starts.
Signed distances from the object's ``num_object_points`` surface points to the robot's collision meshes, and from the
robot's collision vertices to the object's collision mesh; the sign catches full containment. Inputs: the ``robot``
and ``target`` entities, ``body_ids``, ``body_link_pose_w`` of the robot, and ``object_pose_w``.
"""


def _slab_clearance(
    robot: Articulation,
    target: RigidObject,
    body_ids: torch.Tensor,
    body_link_pose_w: torch.Tensor,
    object_pose_w: torch.Tensor,
    env_origins: torch.Tensor,
    cache: dict,
    *,
    obstacle_slabs: tuple[tuple[tuple[float, float] | None, tuple[float, float] | None, float], ...],
    min_clearance: float,
    num_object_points: int = 64,
) -> torch.Tensor:
    cache = _geometry(cache, robot, target, body_ids, num_object_points)
    device = cache["clearance"].device
    if "slabs" not in cache:
        bounds = [[*(x or (0.0, 0.0)), *(y or (0.0, 0.0))] for x, y, _ in obstacle_slabs]
        cache["slabs"] = [
            wp.from_torch(env_origins.contiguous(), dtype=wp.vec3f),
            wp.array([top for _, _, top in obstacle_slabs], dtype=wp.float32, device=device),
            wp.array(bounds, dtype=wp.float32, device=device),
            wp.array([[x is not None, y is not None] for x, y, _ in obstacle_slabs], dtype=wp.bool, device=device),
        ]

    clearance = cache["clearance"]
    clearance.fill_(FAR)
    wp.launch(
        _object_points_slab_clearance,
        dim=cache["points"].shape,
        inputs=[cache["points"], wp.from_torch(object_pose_w, dtype=wp.transformf), *cache["slabs"], min_clearance],
        outputs=[clearance],
        device=device,
    )
    wp.launch(
        _robot_vertices_slab_clearance,
        dim=(clearance.shape[0], len(cache["vertices"])),
        inputs=[
            cache["vertices"],
            cache["vertex_body"],
            wp.from_torch(body_link_pose_w, dtype=wp.transformf),
            *cache["slabs"],
            min_clearance,
        ],
        outputs=[clearance],
        device=device,
    )
    return wp.to_torch(clearance) < min_clearance


slab_clearance = Term(torch=_slab_clearance, capturable=False)
"""Whether the object or the robot's ``body_ids`` bodies are less than ``min_clearance`` above a slab.

Reset draws can pose the arm into the table, and long objects through its top. ``obstacle_slabs`` are horizontal
obstacles ``(x_range, y_range, top_z)`` in the environment frame [m], with ``None`` for an unbounded range, such as
``(None, None, 0.0)`` for the ground. Inputs: ``body_link_pose_w`` of the robot, ``body_ids``, ``object_pose_w``, and
``env_origins``.
"""


# Start-state events.


@wp.func
def _reset_to_target(
    world: int,
    object_pose_w: wp.array(dtype=wp.transformf),
    object_vel_w: wp.array(dtype=wp.spatial_vectorf),
    body_link_pose_w: wp.array2d(dtype=wp.transformf),
    body_ids: wp.array(dtype=wp.int32),
    position_range: wp.types.matrix(shape=(3, 2), dtype=wp.float32),
    probability: float,
    rng: wp.int32,
):
    if wp.randf(wp.rand_init(rng, 0)) >= probability:
        return

    offset = wp.vec3f()
    for axis in range(3):
        offset[axis] = wp.randf(wp.rand_init(rng, 1 + axis), position_range[axis, 0], position_range[axis, 1])

    # A uniformly random orientation, from three uniform samples.
    u = wp.randf(wp.rand_init(rng, 4))
    a = 2.0 * wp.pi * wp.randf(wp.rand_init(rng, 5))
    b = 2.0 * wp.pi * wp.randf(wp.rand_init(rng, 6))
    orientation = wp.quatf(
        wp.sqrt(1.0 - u) * wp.sin(a), wp.sqrt(1.0 - u) * wp.cos(a), wp.sqrt(u) * wp.sin(b), wp.sqrt(u) * wp.cos(b)
    )

    position = wp.transform_point(body_link_pose_w[world, body_ids[0]], offset)
    object_pose_w[world] = wp.transformf(position, orientation)
    object_vel_w[world] = wp.spatial_vectorf()


reset_to_target = Term(warp=_reset_to_target, random=True)
"""Place the object at rest on the first of the ``body_ids`` bodies, in a share ``probability`` of the worlds.

Its position is the body's plus a uniform offset from ``position_range`` in the body's frame, and its orientation is
uniformly random. The event must ask for a commit, to read the body pose that the joint reset gave. Draws that
penetrate the hand are for the reset bank's criteria to reject.
"""


@wp.func
def _reset_joints_shared_offset(
    world: int,
    joint_pos: wp.array2d(dtype=float),
    joint_vel: wp.array2d(dtype=float),
    default_joint_pos: wp.array2d(dtype=float),
    soft_joint_pos_limits: wp.array2d(dtype=wp.vec2f),
    joint_ids: wp.array(dtype=wp.int32),
    position_range: wp.vec2f,
    rng: wp.int32,
):
    offset = wp.randf(wp.rand_init(rng, 0), position_range[0], position_range[1])
    for k in range(joint_ids.shape[0]):
        j = joint_ids[k]
        limits = soft_joint_pos_limits[world, j]
        joint_pos[world, j] = wp.clamp(default_joint_pos[world, j] + offset, limits[0], limits[1])
        joint_vel[world, j] = 0.0


reset_joints_shared_offset = Term(warp=_reset_joints_shared_offset, random=True)
"""Set the ``joint_ids`` joints at rest at their defaults plus one offset drawn from ``position_range`` per world,
within the soft limits, like MDP1's: coupled joints, such as the fingers of a parallel gripper, stay consistent."""


def _grasp_geometry(shape: sim_utils.SpawnerCfg) -> tuple:
    """Identify a shape by its geometry, independently of mesh authoring and prototype order."""
    if isinstance(shape, (sim_utils.CuboidCfg, sim_utils.MeshCuboidCfg)):
        return ("cuboid", *shape.size)
    if isinstance(shape, (sim_utils.SphereCfg, sim_utils.MeshSphereCfg)):
        return ("sphere", shape.radius)
    if isinstance(shape, (sim_utils.CapsuleCfg, sim_utils.MeshCapsuleCfg)):
        return ("capsule", shape.radius, shape.height, shape.axis)
    raise ValueError(f"reset_to_grasp does not support shape {type(shape).__name__}.")


def _init_grasps(ctx: TermContext, *, grasps: tuple, **params) -> None:
    """Store the pre-grasp of the object that each world spawned: its finger opening and its orientation."""
    by_geometry = {_grasp_geometry(shape): (opening, orientation) for shape, opening, orientation in grasps}
    if len(by_geometry) != len(grasps):
        raise ValueError("reset_to_grasp needs one pre-grasp per object geometry.")
    asset = ctx.entity("object_pose_w")
    plan = sim_utils.SimulationContext.from_stage(asset.stage).get_clone_plan()
    openings, orientations = ctx.state["opening"], ctx.state["orientation"]
    assigned = torch.zeros_like(openings, dtype=torch.bool)
    for index in cloner.path.get_asset_prototypes(plan, asset.cfg.prim_path):
        spawn = plan.asset_cfgs[index].spawn
        geometry = _grasp_geometry(spawn.assets_cfg[0] if isinstance(spawn, sim_utils.MultiAssetSpawnerCfg) else spawn)
        if geometry not in by_geometry:
            raise ValueError(f"reset_to_grasp has no pre-grasp for the object geometry {geometry}.")
        world_ids, _ = cloner.query.get_asset_prototype_unique_world_index(plan.topology, int(index))
        world_ids = torch.as_tensor(world_ids[world_ids >= 0], dtype=torch.long, device=openings.device)
        opening, orientation = by_geometry[geometry]
        openings[world_ids] = opening
        orientations[world_ids] = orientations.new_tensor(orientation)
        assigned[world_ids] = True
    if not assigned.all():
        raise ValueError("reset_to_grasp found worlds without an object.")


@wp.func
def _reset_to_grasp(
    world: int,
    object_pose_w: wp.array(dtype=wp.transformf),
    object_vel_w: wp.array(dtype=wp.spatial_vectorf),
    joint_pos: wp.array2d(dtype=float),
    joint_vel: wp.array2d(dtype=float),
    body_link_pose_w: wp.array2d(dtype=wp.transformf),
    body_ids: wp.array(dtype=wp.int32),
    joint_ids: wp.array(dtype=wp.int32),
    opening: wp.array(dtype=float),
    orientation: wp.array2d(dtype=float),
    position_range: wp.types.matrix(shape=(3, 2), dtype=wp.float32),
    probability: float,
    rng: wp.int32,
):
    if wp.randf(wp.rand_init(rng, 0)) >= probability:
        return

    offset = wp.vec3f()
    for axis in range(3):
        offset[axis] = wp.randf(wp.rand_init(rng, 1 + axis), position_range[axis, 0], position_range[axis, 1])
    hand = body_link_pose_w[world, body_ids[0]]
    grasp = wp.quatf(orientation[world, 0], orientation[world, 1], orientation[world, 2], orientation[world, 3])
    object_pose_w[world] = wp.transformf(wp.transform_point(hand, offset), wp.transform_get_rotation(hand) * grasp)
    object_vel_w[world] = wp.spatial_vectorf()
    for k in range(joint_ids.shape[0]):
        joint_pos[world, joint_ids[k]] = opening[world]
        joint_vel[world, joint_ids[k]] = 0.0


reset_to_grasp = Term(
    warp=_reset_to_grasp,
    init=_init_grasps,
    random=True,
    state={"opening": State(persistent=True), "orientation": State(shape=("worlds", 4), persistent=True)},
)
"""Place the object at rest in an aligned pre-grasp of a parallel gripper, in a share ``probability`` of the worlds,
like MDP1's.

``grasps`` pairs each object shape with the opening of the ``joint_ids`` fingers [m or rad] and the object's
orientation in the frame of the first of the ``body_ids`` bodies, ``(x, y, z, w)``: the geometry of the object a world
spawned, not the order, selects its pre-grasp. The object sits at the body's position plus a uniform offset from
``position_range`` in the body's frame. The event must ask for a commit, to read the body pose that the joint resets
gave, and run after the reset of the fingers, whose opening it sets.
"""


@wp.func
def _grasp_travel_distance(
    world: int,
    element: int,
    body_link_pose_w: wp.array2d(dtype=wp.transformf),
    body_ids: wp.array(dtype=wp.int32),
    root_link_pose_w: wp.array(dtype=wp.transformf),
    object_pose_w: wp.array(dtype=wp.transformf),
    goal_center: wp.vec3f,
) -> float:
    object_position = wp.transform_get_translation(object_pose_w[world])
    if element == 1:
        return wp.length(wp.transform_point(root_link_pose_w[world], goal_center) - object_position)

    distance = float(0.0)
    for k in range(body_ids.shape[0]):
        body_position = wp.transform_get_translation(body_link_pose_w[world, body_ids[k]])
        distance = wp.max(distance, wp.length(body_position - object_position))
    return distance


grasp_travel_distance = Term(warp=_grasp_travel_distance, shape=("worlds", 2))
"""How far the hand has to close on the object, and how far the object then has to travel [m].

The largest distance from the ``body_ids`` bodies to the object, and the distance from the object to ``goal_center``,
the middle of the goal region in the robot's root frame. The reset bank keeps the start states most spread over the
two, which keeps the easy and hard corners that rejection sampling alone leaves rare.
"""
