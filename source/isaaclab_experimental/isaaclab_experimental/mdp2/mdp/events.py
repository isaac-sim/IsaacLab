# Copyright (c) 2022-2027, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Event terms, the MDP2 counterparts of :mod:`isaaclab.envs.mdp.events`.

Events write their ``outputs`` for the selected worlds. Ranges are ``(low, high)`` pairs; root ranges are six pairs in
the order x, y, z, roll, pitch, yaw, where MDP1 takes a dict. Each event draws from its use's random stream, the same
draws on both backends.
"""

from __future__ import annotations

import math
from typing import Any

import torch
import warp as wp

from isaaclab.actuators import ActuatorBase
from isaaclab.envs.mdp.events import actuator_gain_groups, actuator_group_gains, get_backend_events
from isaaclab.utils import math as math_utils

from ..config import Entity, Event, EventMode, SubsetSelector, typed_term
from ..eager import TermContext
from ..rng import uniform
from ..terms import State

# Joint state.


@wp.func
def _reset_joints(
    world: int,
    joint_pos: wp.array2d(dtype=float),
    joint_vel: wp.array2d(dtype=float),
    default_joint_pos: wp.array2d(dtype=float),
    default_joint_vel: wp.array2d(dtype=float),
    soft_joint_pos_limits: wp.array2d(dtype=wp.vec2f),
    soft_joint_vel_limits: wp.array2d(dtype=float),
    joint_ids: wp.array(dtype=wp.int32),
    offset: wp.mat22f,
    scale: wp.mat22f,
    rng: wp.int32,
):
    num_joints = joint_ids.shape[0]
    for k in range(num_joints):
        j = joint_ids[k]
        position_offset = wp.randf(wp.rand_init(rng, k), offset[0, 0], offset[0, 1])
        velocity_offset = wp.randf(wp.rand_init(rng, num_joints + k), offset[1, 0], offset[1, 1])
        position_scale = wp.randf(wp.rand_init(rng, 2 * num_joints + k), scale[0, 0], scale[0, 1])
        velocity_scale = wp.randf(wp.rand_init(rng, 3 * num_joints + k), scale[1, 0], scale[1, 1])
        position = default_joint_pos[world, j] * position_scale + position_offset
        velocity = default_joint_vel[world, j] * velocity_scale + velocity_offset

        limits = soft_joint_pos_limits[world, j]
        velocity_limit = soft_joint_vel_limits[world, j]
        joint_pos[world, j] = wp.clamp(position, limits[0], limits[1])
        joint_vel[world, j] = wp.clamp(velocity, -velocity_limit, velocity_limit)


def _reset_joints_torch(
    mask: torch.Tensor,
    joint_pos: torch.Tensor,
    joint_vel: torch.Tensor,
    default_joint_pos: torch.Tensor,
    default_joint_vel: torch.Tensor,
    soft_joint_pos_limits: torch.Tensor,
    soft_joint_vel_limits: torch.Tensor,
    joint_ids: torch.Tensor,
    rng: torch.Tensor,
    *,
    offset: tuple[tuple[float, float], tuple[float, float]],
    scale: tuple[tuple[float, float], tuple[float, float]],
) -> None:
    # Draws at the indices of the Warp func: offsets first, then scales, positions before velocities.
    n = (len(joint_ids),)
    position_offset, velocity_offset = (uniform(rng, *offset[i], n, offset=i * n[0]) for i in range(2))
    position_scale, velocity_scale = (uniform(rng, *scale[i], n, offset=(2 + i) * n[0]) for i in range(2))
    position = default_joint_pos[:, joint_ids] * position_scale + position_offset
    velocity = default_joint_vel[:, joint_ids] * velocity_scale + velocity_offset

    limits = soft_joint_pos_limits[:, joint_ids]
    velocity_limits = soft_joint_vel_limits[:, joint_ids]
    position = position.clamp(limits[..., 0], limits[..., 1])
    velocity = velocity.clamp(-velocity_limits, velocity_limits)
    joint_pos[:, joint_ids] = torch.where(mask[:, None], position, joint_pos[:, joint_ids])
    joint_vel[:, joint_ids] = torch.where(mask[:, None], velocity, joint_vel[:, joint_ids])


@typed_term(
    torch=_reset_joints_torch,
    warp=_reset_joints,
    random=True,
    outputs=("joint_pos", "joint_vel"),
)
def reset_joints(
    joints: Entity | SubsetSelector,
    offset: tuple[tuple[float, float], tuple[float, float]] = ((0.0, 0.0), (0.0, 0.0)),
    scale: tuple[tuple[float, float], tuple[float, float]] = ((1.0, 1.0), (1.0, 1.0)),
) -> Event:
    """Set the joint state to its default, scaled and offset by uniform samples, within the soft limits.

    Args:
        joints: The joints to reset, or an entity for all of its joints.
        offset: Ranges ``(low, high)`` of the offsets of the position [m or rad, depending on joint type] and the
            velocity [m/s or rad/s, depending on joint type].
        scale: Ranges ``(low, high)`` of the factors of the default position and velocity.
    """


# Root state.


@wp.func
def _uniform_spatial(
    rng: wp.int32, offset: int, ranges: wp.types.matrix(shape=(6, 2), dtype=wp.float32)
) -> wp.spatial_vectorf:
    """Return six uniform samples, the ``j``-th from ``ranges[j]`` at draw ``offset + j``."""
    sample = wp.spatial_vectorf()
    for j in range(6):
        sample[j] = wp.randf(wp.rand_init(rng, offset + j), ranges[j, 0], ranges[j, 1])
    return sample


def _uniform_spatial_torch(rng: torch.Tensor, offset: int, ranges: tuple[tuple[float, float], ...]) -> torch.Tensor:
    """Return six uniform samples per world, the ``j``-th from ``ranges[j]`` at draw ``offset + j``."""
    return torch.stack([uniform(rng, low, high, offset=offset + j) for j, (low, high) in enumerate(ranges)], dim=-1)


@wp.func
def _reset_root_state_uniform(
    world: int,
    root_link_pose_w: wp.array(dtype=wp.transformf),
    root_com_vel_w: wp.array(dtype=wp.spatial_vectorf),
    default_root_pose: wp.array(dtype=wp.transformf),
    default_root_vel: wp.array(dtype=wp.spatial_vectorf),
    env_origins: wp.array(dtype=wp.vec3f),
    pose_range: wp.types.matrix(shape=(6, 2), dtype=wp.float32),
    velocity_range: wp.types.matrix(shape=(6, 2), dtype=wp.float32),
    rng: wp.int32,
):
    pose = _uniform_spatial(rng, 0, pose_range)
    default_pose = default_root_pose[world]

    position = wp.transform_get_translation(default_pose) + env_origins[world] + wp.spatial_top(pose)
    delta = wp.quat_rpy(pose[3], pose[4], pose[5])
    orientation = wp.transform_get_rotation(default_pose) * delta
    velocity = default_root_vel[world] + _uniform_spatial(rng, 6, velocity_range)

    root_link_pose_w[world] = wp.transformf(position, orientation)
    root_com_vel_w[world] = velocity


def _reset_root_state_uniform_torch(
    mask: torch.Tensor,
    root_link_pose_w: torch.Tensor,
    root_com_vel_w: torch.Tensor,
    default_root_pose: torch.Tensor,
    default_root_vel: torch.Tensor,
    env_origins: torch.Tensor,
    rng: torch.Tensor,
    *,
    pose_range: tuple[tuple[float, float], ...],
    velocity_range: tuple[tuple[float, float], ...],
) -> None:
    pose = _uniform_spatial_torch(rng, 0, pose_range)

    position = default_root_pose[:, :3] + env_origins + pose[:, :3]
    delta = math_utils.quat_from_euler_xyz(pose[:, 3], pose[:, 4], pose[:, 5])
    orientation = math_utils.quat_mul(default_root_pose[:, 3:7], delta)
    velocity = default_root_vel + _uniform_spatial_torch(rng, 6, velocity_range)

    root_link_pose_w.copy_(torch.where(mask[:, None], torch.cat([position, orientation], -1), root_link_pose_w))
    root_com_vel_w.copy_(torch.where(mask[:, None], velocity, root_com_vel_w))


@typed_term(
    torch=_reset_root_state_uniform_torch,
    warp=_reset_root_state_uniform,
    random=True,
    outputs=("root_link_pose_w", "root_com_vel_w"),
)
def reset_root_state_uniform(
    entity: Entity, pose_range: tuple[tuple[float, float], ...], velocity_range: tuple[tuple[float, float], ...]
) -> Event:
    """Set the root pose and velocity of a floating base to their defaults plus uniform samples.

    Args:
        entity: The entity to reset.
        pose_range: Six ranges ``(low, high)``, for x, y, z, roll, pitch, yaw, of the pose offset [m, rad]. The position
            is relative to the environment origin and offset along the world axes, and the rotation is applied in the
            default root frame.
        velocity_range: Six ranges in the same order of the velocity offset [m/s, rad/s], along the world axes.
    """


@wp.func
def _push_by_setting_velocity(
    world: int,
    root_com_vel_w: wp.array(dtype=wp.spatial_vectorf),
    velocity_range: wp.types.matrix(shape=(6, 2), dtype=wp.float32),
    rng: wp.int32,
):
    root_com_vel_w[world] = root_com_vel_w[world] + _uniform_spatial(rng, 0, velocity_range)


def _push_by_setting_velocity_torch(
    mask: torch.Tensor,
    root_com_vel_w: torch.Tensor,
    rng: torch.Tensor,
    *,
    velocity_range: tuple[tuple[float, float], ...],
) -> None:
    velocity = root_com_vel_w + _uniform_spatial_torch(rng, 0, velocity_range)
    root_com_vel_w.copy_(torch.where(mask[:, None], velocity, root_com_vel_w))


@typed_term(
    torch=_push_by_setting_velocity_torch, warp=_push_by_setting_velocity, random=True, outputs=("root_com_vel_w",)
)
def push_by_setting_velocity(
    entity: Entity,
    velocity_range: tuple[tuple[float, float], ...],
    interval_range_s: tuple[float, float] | None = None,
    *,
    mode: EventMode = EventMode.INTERVAL,
) -> Event:
    """Add uniform samples to the root velocity of a floating base.

    Args:
        entity: The entity to push.
        velocity_range: Six ranges ``(low, high)``, for x, y, z, roll, pitch, yaw, of the velocity change [m/s, rad/s],
            along the world axes.
        interval_range_s: Range ``(low, high)`` [s] of the time between pushes, which interval events need.
        mode: When the event runs.
    """


# Physical properties. These events change the physics model through the asset, bound as the ``asset`` input. Like
# MDP1, each call randomizes the values that the term's ``init`` stores at startup, so repeated calls do not compound.
# They write through the asset's masked setters, so they run inside the CUDA graphs where the scene's commit does.


def _check_randomization(operation: str, distribution: str) -> None:
    """Raise, as MDP1 does, if the ``operation`` or the ``distribution`` is not supported."""
    if operation not in ("add", "scale", "abs"):
        raise ValueError(f"Unsupported randomization operation: {operation!r}. Use 'add', 'scale', or 'abs'.")
    if distribution not in ("uniform", "log_uniform", "gaussian"):
        raise ValueError(f"Unsupported distribution: {distribution!r}. Use 'uniform', 'log_uniform', or 'gaussian'.")


def _samples(
    rng: torch.Tensor,
    distribution_params: tuple[float, float],
    distribution: str,
    shape: tuple[int, ...],
    offset: int = 0,
) -> torch.Tensor:
    """Draw ``(num_worlds, *shape)`` samples, one draw each, from ``distribution`` over ``distribution_params``.

    The parameters are ``(low, high)`` for ``"uniform"`` and ``"log_uniform"``, and ``(mean, std)`` for ``"gaussian"``.
    """
    first, second = distribution_params
    if distribution == "log_uniform":
        return uniform(rng, math.log(first), math.log(second), shape, offset=offset).exp()
    if distribution == "gaussian":
        # The inverse normal CDF of a uniform draw, kept above 0 where it is infinite.
        quantiles = uniform(rng, 0.0, 1.0, shape, offset=offset).clamp(min=2**-25)
        return first + second * torch.special.ndtri(quantiles)
    return uniform(rng, first, second, shape, offset=offset)


def _apply(values: torch.Tensor, samples: torch.Tensor, operation: str) -> torch.Tensor:
    """Add ``samples`` to ``values``, scale them, or replace them (``"abs"``)."""
    if operation == "add":
        return values + samples
    if operation == "scale":
        return values * samples
    return samples


def _mask_of(ids: torch.Tensor, size: int) -> wp.array:
    """Return a mask of ``size`` elements that selects ``ids``, built on the device."""
    return wp.from_torch(torch.zeros(size, dtype=torch.bool, device=ids.device).index_fill_(0, ids.long(), True))


def _init_body_defaults(ctx: TermContext, *, operation: str = "add", distribution: str = "uniform", **params) -> None:
    """Check the randomization, store the startup masses and inertias of the ``body_ids`` bodies, and build their mask.

    The mass and inertia events share it; ``operation`` defaults to the inertia event's, the mass event requires it.
    """
    _check_randomization(operation, distribution)
    asset = ctx.entity("body_ids")
    body_ids = ctx.inputs["body_ids"].long()
    ctx.cache["body_mask"] = _mask_of(body_ids, asset.num_bodies)
    ctx.state["mass"].copy_(asset.data.body_mass.torch[:, body_ids])
    ctx.state["inertia"].copy_(asset.data.body_inertia.torch[:, body_ids])


_BODY_DEFAULTS = {
    "mass": State(shape=("worlds", "body_ids"), persistent=True),
    "inertia": State(shape=("worlds", "body_ids", 9), persistent=True),
}


def _randomize_rigid_body_mass(
    mask: torch.Tensor,
    rng: torch.Tensor,
    asset: Any,
    body_ids: torch.Tensor,
    mass: torch.Tensor,
    inertia: torch.Tensor,
    captured: torch.Tensor,
    *,
    cache: dict[str, Any],
    mass_distribution_params: tuple[float, float],
    operation: str,
    distribution: str = "uniform",
    recompute_inertia: bool = True,
) -> None:
    body_ids = body_ids.long()
    body_mask, env_mask = cache["body_mask"], wp.from_torch(mask)
    # The inertias to scale are those at the event's first call, as in MDP1, so that an event before it at startup,
    # such as an inertia offset, stays in them.
    first = mask & (captured == 0.0)
    inertia.copy_(torch.where(first[:, None, None], asset.data.body_inertia.torch[:, body_ids], inertia))
    captured.masked_fill_(mask, 1.0)

    samples = _samples(rng, mass_distribution_params, distribution, (len(body_ids),))
    new_masses = _apply(mass, samples, operation).clamp(min=1e-6)
    masses = asset.data.body_mass.torch.clone()
    masses[:, body_ids] = new_masses
    asset.set_masses_mask(masses=masses, body_mask=body_mask, env_mask=env_mask)

    # Assume uniform density: the inertia scales with the mass.
    if recompute_inertia:
        inertias = asset.data.body_inertia.torch.clone()
        inertias[:, body_ids] = inertia * (new_masses / mass)[..., None]
        asset.set_inertias_mask(inertias=inertias, body_mask=body_mask, env_mask=env_mask)


@typed_term(
    torch=_randomize_rigid_body_mass,
    init=_init_body_defaults,
    state={**_BODY_DEFAULTS, "captured": State(persistent=True)},
    random=True,
)
def randomize_rigid_body_mass(
    bodies: Entity | SubsetSelector,
    mass_distribution_params: tuple[float, float],
    operation: str,
    distribution: str = "uniform",
    recompute_inertia: bool = True,
    *,
    mode: EventMode = EventMode.RESET,
) -> Event:
    """Randomize the masses of bodies from their values at startup, one sample per world and body.

    Args:
        bodies: The bodies to randomize, or an entity for all of its bodies.
        mass_distribution_params: Mass range ``(low, high)`` or Gaussian ``(mean, std)``, in kg or as a factor.
        operation: How a sample applies to the startup value: ``"add"``, ``"scale"``, or ``"abs"`` to replace it.
        distribution: ``"uniform"``, ``"log_uniform"``, or ``"gaussian"``.
        recompute_inertia: Whether to scale the inertias, as they were at the event's first call, with the masses.
        mode: When the event runs.
    """


def _randomize_rigid_body_inertia(
    mask: torch.Tensor,
    rng: torch.Tensor,
    asset: Any,
    body_ids: torch.Tensor,
    inertia: torch.Tensor,
    *,
    cache: dict[str, Any],
    inertia_distribution_params: tuple[float, float],
    operation: str = "add",
    distribution: str = "uniform",
    diagonal_only: bool = True,
) -> None:
    body_ids = body_ids.long()
    # The inertia tensor is stored as 9 elements; the diagonal is every fourth, elements 0, 4, and 8.
    elements = slice(None, None, 4) if diagonal_only else slice(None)
    samples = _samples(rng, inertia_distribution_params, distribution, (len(body_ids),))
    randomized = inertia.clone()
    randomized[..., elements] = _apply(inertia[..., elements], samples[..., None], operation)
    inertias = asset.data.body_inertia.torch.clone()
    inertias[:, body_ids] = randomized
    asset.set_inertias_mask(inertias=inertias, body_mask=cache["body_mask"], env_mask=wp.from_torch(mask))


@typed_term(torch=_randomize_rigid_body_inertia, init=_init_body_defaults, state=_BODY_DEFAULTS, random=True)
def randomize_rigid_body_inertia(
    bodies: Entity | SubsetSelector,
    inertia_distribution_params: tuple[float, float],
    operation: str = "add",
    distribution: str = "uniform",
    diagonal_only: bool = True,
    *,
    mode: EventMode = EventMode.RESET,
) -> Event:
    """Randomize the inertias of bodies from their values at startup, one sample per world and body.

    Args:
        bodies: The bodies to randomize, or an entity for all of its bodies.
        inertia_distribution_params: Inertia range ``(low, high)`` or Gaussian ``(mean, std)``, in kg·m² or as a factor.
        operation: How a sample applies to the startup value: ``"add"``, ``"scale"``, or ``"abs"`` to replace it.
        distribution: ``"uniform"``, ``"log_uniform"``, or ``"gaussian"``.
        diagonal_only: Whether to change only Ixx, Iyy, and Izz.
        mode: When the event runs.
    """


def _init_actuator_gains(ctx: TermContext, *, operation: str = "abs", distribution: str = "uniform", **params) -> None:
    """Check the randomization, find the group of each of the ``joint_ids`` joints, and store their startup gains."""
    _check_randomization(operation, distribution)
    asset = ctx.entity("joint_ids")
    collection = asset.actuators
    joint_ids = ctx.inputs["joint_ids"].long()
    ctx.state["stiffness"].copy_(asset.data.joint_stiffness.torch[:, joint_ids])
    ctx.state["damping"].copy_(asset.data.joint_damping.torch[:, joint_ids])
    all_joints = torch.arange(asset.num_joints, device=joint_ids.device)
    implicit = torch.zeros(asset.num_joints, dtype=torch.bool, device=joint_ids.device)
    groups = []
    for name, group_joint_indices in actuator_gain_groups(collection).items():
        # The selected joints of the group: their columns in the group and their positions in ``joint_ids``.
        group_joints = all_joints[group_joint_indices]
        columns, positions = (group_joints[:, None] == joint_ids).nonzero(as_tuple=True)
        if not len(columns):
            continue
        actuator = collection[name]
        if isinstance(actuator, ActuatorBase) and actuator.is_implicit_model:
            implicit[joint_ids[positions]] = True
            continue
        groups.append((name, columns, positions))
        for state, attr in (("stiffness", "kp"), ("damping", "kd")):
            ctx.state[state][:, positions] = actuator_group_gains(collection, name, attr)[:, columns]
    ctx.cache["implicit"] = wp.from_torch(implicit) if implicit.any() else None
    ctx.cache["groups"] = groups


def _randomize_actuator_gains(
    mask: torch.Tensor,
    rng: torch.Tensor,
    asset: Any,
    joint_ids: torch.Tensor,
    stiffness: torch.Tensor,
    damping: torch.Tensor,
    *,
    cache: dict[str, Any],
    stiffness_distribution_params: tuple[float, float] | None = None,
    damping_distribution_params: tuple[float, float] | None = None,
    operation: str = "abs",
    distribution: str = "uniform",
) -> None:
    joint_ids = joint_ids.long()
    env_mask = wp.from_torch(mask)
    implicit = cache["implicit"]
    # Stiffness and damping draw from separate parts of the stream.
    num_joints = len(joint_ids)
    if stiffness_distribution_params is not None:
        samples = _samples(rng, stiffness_distribution_params, distribution, (num_joints,))
        values = _apply(stiffness, samples, operation)
        if implicit is not None:
            solver = asset.data.joint_stiffness.torch.clone()
            solver[:, joint_ids] = values
            asset.write_joint_stiffness_to_sim_mask(stiffness=solver, joint_mask=implicit, env_mask=env_mask)
        _write_group_gains(asset.actuators, cache["groups"], mask, values, "kp")
    if damping_distribution_params is not None:
        samples = _samples(rng, damping_distribution_params, distribution, (num_joints,), offset=num_joints)
        values = _apply(damping, samples, operation)
        if implicit is not None:
            solver = asset.data.joint_damping.torch.clone()
            solver[:, joint_ids] = values
            asset.write_joint_damping_to_sim_mask(damping=solver, joint_mask=implicit, env_mask=env_mask)
        _write_group_gains(asset.actuators, cache["groups"], mask, values, "kd")


def _write_group_gains(
    collection: Any,
    groups: list[tuple[str, torch.Tensor, torch.Tensor]],
    mask: torch.Tensor,
    values: torch.Tensor,
    attr: str,
) -> None:
    """Write the ``"kp"`` or ``"kd"`` gains ``values`` of the ``joint_ids`` joints of the explicit and Newton-executed
    groups in the masked worlds, where the actuators keep them."""
    for name, columns, positions in groups:
        gains = actuator_group_gains(collection, name, attr)
        updated = torch.where(mask[:, None], values[:, positions], gains[:, columns])
        if isinstance(collection[name], ActuatorBase):
            gains[:, columns] = updated
        else:
            from isaaclab.actuators.newton import write_group_parameter  # noqa: PLC0415

            write_group_parameter(collection, name, "drive", attr, updated, joint_ids=columns)


@typed_term(
    torch=_randomize_actuator_gains,
    init=_init_actuator_gains,
    state={
        "stiffness": State(shape=("worlds", "joint_ids"), persistent=True),
        "damping": State(shape=("worlds", "joint_ids"), persistent=True),
    },
    random=True,
)
def randomize_actuator_gains(
    joints: Entity | SubsetSelector,
    stiffness_distribution_params: tuple[float, float] | None = None,
    damping_distribution_params: tuple[float, float] | None = None,
    operation: str = "abs",
    distribution: str = "uniform",
    *,
    mode: EventMode = EventMode.RESET,
) -> Event:
    """Randomize the stiffness and damping of joints from their values at startup, one sample per world and joint.

    The joints of actuators without PD gains, such as actuator networks, are left unchanged, as in MDP1.

    Args:
        joints: The joints to randomize, or an entity for all of its joints.
        stiffness_distribution_params: Stiffness range ``(low, high)`` or Gaussian ``(mean, std)``, or None to keep it
            [N/m or N·m/rad, depending on joint type], or a factor for ``"scale"``.
        damping_distribution_params: Damping range, likewise [N·s/m or N·m·s/rad, depending on joint type].
        operation: How a sample applies to the startup value: ``"add"``, ``"scale"``, or ``"abs"`` to replace it.
        distribution: ``"uniform"``, ``"log_uniform"``, or ``"gaussian"``.
        mode: When the event runs.
    """


def _init_joint_parameters(
    ctx: TermContext, *, operation: str = "abs", distribution: str = "uniform", **params
) -> None:
    """Check the randomization and store the startup friction coefficients and armatures of the ``joint_ids`` joints."""
    _check_randomization(operation, distribution)
    asset = ctx.entity("joint_ids")
    joint_ids = ctx.inputs["joint_ids"].long()
    ctx.state["friction"].copy_(asset.data.joint_friction_coeff.torch[:, joint_ids])
    ctx.state["armature"].copy_(asset.data.joint_armature.torch[:, joint_ids])


def _randomize_joint_parameters(
    mask: torch.Tensor,
    rng: torch.Tensor,
    asset: Any,
    joint_ids: torch.Tensor,
    friction: torch.Tensor,
    armature: torch.Tensor,
    *,
    friction_distribution_params: tuple[float, float] | None = None,
    armature_distribution_params: tuple[float, float] | None = None,
    operation: str = "abs",
    distribution: str = "uniform",
) -> None:
    # Whole rows for every world, written through the masked writers: no host reads, so it runs inside CUDA graphs.
    joint_ids = joint_ids.long()
    env_mask = wp.from_torch(mask)
    num_joints = joint_ids.shape[0]
    if friction_distribution_params is not None:
        samples = _samples(rng, friction_distribution_params, distribution, (num_joints,))
        values = asset.data.joint_friction_coeff.torch.clone()
        values[:, joint_ids] = _apply(friction, samples, operation).clamp(min=0.0)
        if asset.__backend_name__ == "newton":
            asset.write_joint_friction_coefficient_to_sim_mask(joint_friction_coeff=values, env_mask=env_mask)
        else:
            # PhysX rejects a dynamic friction above the static one.
            dynamic = torch.minimum(asset.data.joint_dynamic_friction_coeff.torch, values)
            asset.write_joint_friction_coefficient_to_sim_mask(
                joint_friction_coeff=values, joint_dynamic_friction_coeff=dynamic, env_mask=env_mask
            )
    if armature_distribution_params is not None:
        samples = _samples(rng, armature_distribution_params, distribution, (num_joints,), offset=num_joints)
        values = asset.data.joint_armature.torch.clone()
        values[:, joint_ids] = _apply(armature, samples, operation)
        asset.write_joint_armature_to_sim_mask(armature=values, env_mask=env_mask)


@typed_term(
    torch=_randomize_joint_parameters,
    init=_init_joint_parameters,
    state={
        "friction": State(shape=("worlds", "joint_ids"), persistent=True),
        "armature": State(shape=("worlds", "joint_ids"), persistent=True),
    },
    random=True,
)
def randomize_joint_parameters(
    joints: Entity | SubsetSelector,
    friction_distribution_params: tuple[float, float] | None = None,
    armature_distribution_params: tuple[float, float] | None = None,
    operation: str = "abs",
    distribution: str = "uniform",
    *,
    mode: EventMode = EventMode.RESET,
) -> Event:
    """Randomize the friction efforts and armatures of joints from their values at startup.

    Each world and joint gets one sample. Friction efforts stay non-negative. MDP1's joint position limit
    randomization is not supported.

    Args:
        joints: The joints to randomize, or an entity for all of its joints.
        friction_distribution_params: Friction range ``(low, high)`` or Gaussian ``(mean, std)``, or None to keep it
            [N or N·m, depending on joint type], or a factor for ``"scale"``.
        armature_distribution_params: Armature range, likewise [kg or kg·m², depending on joint type].
        operation: How a sample applies to the startup value: ``"add"``, ``"scale"``, or ``"abs"`` to replace it.
        distribution: ``"uniform"``, ``"log_uniform"``, or ``"gaussian"``.
        mode: When the event runs.
    """


def _init_rigid_body_com(ctx: TermContext, **params) -> None:
    """Store the startup center of mass poses of the ``body_ids`` bodies and build their mask."""
    asset = ctx.entity("body_ids")
    body_ids = ctx.inputs["body_ids"].long()
    ctx.cache["body_mask"] = _mask_of(body_ids, asset.num_bodies)
    ctx.state["com"].copy_(asset.data.body_com_pose_b.torch[:, body_ids])


def _randomize_rigid_body_com(
    mask: torch.Tensor,
    rng: torch.Tensor,
    asset: Any,
    body_ids: torch.Tensor,
    com: torch.Tensor,
    *,
    cache: dict[str, Any],
    com_range: tuple[tuple[float, float], ...],
) -> None:
    body_ids = body_ids.long()
    offset = torch.stack([uniform(rng, low, high, offset=axis) for axis, (low, high) in enumerate(com_range)], -1)
    coms = asset.data.body_com_pose_b.torch.clone()
    coms[:, body_ids] = com
    coms[:, body_ids, :3] += offset[:, None]
    asset.set_coms_mask(coms=coms, body_mask=cache["body_mask"], env_mask=wp.from_torch(mask))


@typed_term(
    torch=_randomize_rigid_body_com,
    init=_init_rigid_body_com,
    state={"com": State(shape=("worlds", "body_ids", 7), persistent=True)},
    random=True,
)
def randomize_rigid_body_com(
    bodies: Entity | SubsetSelector, com_range: tuple[tuple[float, float], ...], *, mode: EventMode = EventMode.RESET
) -> Event:
    """Offset the centers of mass of bodies from their positions at startup, by one uniform sample per world.

    Args:
        bodies: The bodies to randomize, or an entity for all of its bodies.
        com_range: Three ranges ``(low, high)`` [m] of the offset in the body frame, in the order x, y, z, where MDP1
            takes a dict.
        mode: When the event runs.
    """


def _init_rigid_body_material(ctx: TermContext, **params) -> None:
    """Bind the friction and restitution of the collision shapes of the ``body_ids`` bodies, through the physics
    backend's event implementations."""
    sim = ctx.scene_data.sim
    body_ids = ctx.inputs["body_ids"].tolist()
    ctx.cache["writer"] = get_backend_events(sim).RigidBodyMaterialWriter(sim, ctx.entity("body_ids"), body_ids)


def _randomize_rigid_body_material(
    mask: torch.Tensor,
    rng: torch.Tensor,
    asset: Any,
    body_ids: torch.Tensor,
    *,
    cache: dict[str, Any],
    friction_range: tuple[float, float],
    restitution_range: tuple[float, float],
    num_buckets: int | None = None,
) -> None:
    writer = cache["writer"]
    friction = _material_samples(rng, friction_range, num_buckets, writer.num_shapes, 0)
    restitution = _material_samples(rng, restitution_range, num_buckets, writer.num_shapes, writer.num_shapes)
    writer.write_mask(friction, restitution, mask)


def _material_samples(
    rng: torch.Tensor, value_range: tuple[float, float], num_buckets: int | None, num_shapes: int, offset: int
) -> torch.Tensor:
    """Draw one value per world and shape uniformly over ``value_range``, or from ``num_buckets`` evenly spaced values
    over it, the middles of its equal parts."""
    low, high = value_range
    if num_buckets is None:
        return uniform(rng, low, high, (num_shapes,), offset=offset)
    bucket = (uniform(rng, 0.0, 1.0, (num_shapes,), offset=offset) * num_buckets).floor().clamp(max=num_buckets - 1)
    return low + (high - low) * (bucket + 0.5) / num_buckets


@typed_term(torch=_randomize_rigid_body_material, init=_init_rigid_body_material, random=True)
def randomize_rigid_body_material(
    bodies: Entity | SubsetSelector,
    friction_range: tuple[float, float],
    restitution_range: tuple[float, float],
    num_buckets: int | None = None,
    *,
    mode: EventMode = EventMode.RESET,
) -> Event:
    """Randomize the friction and restitution of the collision shapes of bodies, one uniform sample per world and shape.

    On PhysX, it sets the materials of all bodies only. Solvers that share materials across worlds, like Kamino's own
    collision detection, are not supported.

    Args:
        bodies: The bodies to randomize, or an entity for all of its bodies.
        friction_range: Range ``(low, high)`` of the friction coefficient, both static and dynamic.
        restitution_range: Range ``(low, high)`` of the restitution.
        num_buckets: Number of evenly spaced values to draw from in each range, or None for the whole range. PhysX,
            which holds at most 64000 materials, creates up to this number squared.
        mode: When the event runs.
    """
