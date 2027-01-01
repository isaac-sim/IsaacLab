# Copyright (c) 2022-2027, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Observation terms, the MDP2 counterparts of :mod:`isaaclab.envs.mdp.observations`.

Joint terms read the joints of a subset input, ``joint_ids=robot.joints(".*")``, and output one value per joint.
Root terms read the root state of an asset, ``root_link_pose_w`` and ``root_com_vel_w``.
"""

from __future__ import annotations

import torch
import warp as wp

from isaaclab.utils import math as math_utils

from ..config import Entity, FieldSelector, Observation, Quantity, SubsetSelector, UniformNoise, typed_term

# Joint state.


@wp.func
def _joint_pos(
    world: int, joint: int, joint_pos: wp.array2d(dtype=float), joint_ids: wp.array(dtype=wp.int32)
) -> float:
    return joint_pos[world, joint_ids[joint]]


@typed_term(torch=lambda joint_pos, joint_ids: joint_pos[:, joint_ids], warp=_joint_pos, shape=("worlds", "joint_ids"))
def joint_pos(
    joints: Entity | SubsetSelector,
    *,
    noise: UniformNoise | None = None,
    clip: tuple[float, float] | None = None,
    scale: float | None = None,
    history_length: int = 0,
) -> Observation:
    """Joint positions.

    Args:
        joints: The joints to observe, or an entity for all of its joints.
        noise: Noise added to the observation [m or rad, depending on joint type].
        clip: Range ``(low, high)`` [m or rad, depending on joint type] to clip to after the noise.
        scale: Factor applied after the clip.
        history_length: Number of last observations to stack, or 0 for only the current one.
    """


@wp.func
def _joint_pos_rel(
    world: int,
    joint: int,
    joint_pos: wp.array2d(dtype=float),
    default_joint_pos: wp.array2d(dtype=float),
    joint_ids: wp.array(dtype=wp.int32),
) -> float:
    j = joint_ids[joint]
    return joint_pos[world, j] - default_joint_pos[world, j]


@typed_term(
    torch=lambda joint_pos, default_joint_pos, joint_ids: joint_pos[:, joint_ids] - default_joint_pos[:, joint_ids],
    warp=_joint_pos_rel,
    shape=("worlds", "joint_ids"),
)
def joint_pos_rel(
    joints: Entity | SubsetSelector,
    *,
    noise: UniformNoise | None = None,
    clip: tuple[float, float] | None = None,
    scale: float | None = None,
    history_length: int = 0,
) -> Observation:
    """Joint positions relative to the default joint positions.

    Args:
        joints: The joints to observe, or an entity for all of its joints.
        noise: Noise added to the observation [m or rad, depending on joint type].
        clip: Range ``(low, high)`` [m or rad, depending on joint type] to clip to after the noise.
        scale: Factor applied after the clip.
        history_length: Number of last observations to stack, or 0 for only the current one.
    """


@wp.func
def _joint_vel(
    world: int, joint: int, joint_vel: wp.array2d(dtype=float), joint_ids: wp.array(dtype=wp.int32)
) -> float:
    return joint_vel[world, joint_ids[joint]]


@typed_term(torch=lambda joint_vel, joint_ids: joint_vel[:, joint_ids], warp=_joint_vel, shape=("worlds", "joint_ids"))
def joint_vel(
    joints: Entity | SubsetSelector,
    *,
    noise: UniformNoise | None = None,
    clip: tuple[float, float] | None = None,
    scale: float | None = None,
    history_length: int = 0,
) -> Observation:
    """Joint velocities.

    Args:
        joints: The joints to observe, or an entity for all of its joints.
        noise: Noise added to the observation [m/s or rad/s, depending on joint type].
        clip: Range ``(low, high)`` [m/s or rad/s, depending on joint type] to clip to after the noise.
        scale: Factor applied after the clip.
        history_length: Number of last observations to stack, or 0 for only the current one.
    """


@wp.func
def _joint_vel_rel(
    world: int,
    joint: int,
    joint_vel: wp.array2d(dtype=float),
    default_joint_vel: wp.array2d(dtype=float),
    joint_ids: wp.array(dtype=wp.int32),
) -> float:
    j = joint_ids[joint]
    return joint_vel[world, j] - default_joint_vel[world, j]


@typed_term(
    torch=lambda joint_vel, default_joint_vel, joint_ids: joint_vel[:, joint_ids] - default_joint_vel[:, joint_ids],
    warp=_joint_vel_rel,
    shape=("worlds", "joint_ids"),
)
def joint_vel_rel(
    joints: Entity | SubsetSelector,
    *,
    noise: UniformNoise | None = None,
    clip: tuple[float, float] | None = None,
    scale: float | None = None,
    history_length: int = 0,
) -> Observation:
    """Joint velocities relative to the default joint velocities.

    Args:
        joints: The joints to observe, or an entity for all of its joints.
        noise: Noise added to the observation [m/s or rad/s, depending on joint type].
        clip: Range ``(low, high)`` [m/s or rad/s, depending on joint type] to clip to after the noise.
        scale: Factor applied after the clip.
        history_length: Number of last observations to stack, or 0 for only the current one.
    """


@wp.func
def _joint_pos_limit_normalized(
    world: int,
    joint: int,
    joint_pos: wp.array2d(dtype=float),
    soft_joint_pos_limits: wp.array2d(dtype=wp.vec2f),
    joint_ids: wp.array(dtype=wp.int32),
) -> float:
    j = joint_ids[joint]
    lower = soft_joint_pos_limits[world, j][0]
    upper = soft_joint_pos_limits[world, j][1]
    return 2.0 * (joint_pos[world, j] - 0.5 * (lower + upper)) / (upper - lower)


def _joint_pos_limit_normalized_torch(
    joint_pos: torch.Tensor, soft_joint_pos_limits: torch.Tensor, joint_ids: torch.Tensor
) -> torch.Tensor:
    limits = soft_joint_pos_limits[:, joint_ids]
    return math_utils.scale_transform(joint_pos[:, joint_ids], limits[..., 0], limits[..., 1])


@typed_term(torch=_joint_pos_limit_normalized_torch, warp=_joint_pos_limit_normalized, shape=("worlds", "joint_ids"))
def joint_pos_limit_normalized(
    joints: Entity | SubsetSelector,
    *,
    noise: UniformNoise | None = None,
    clip: tuple[float, float] | None = None,
    scale: float | None = None,
    history_length: int = 0,
) -> Observation:
    """Joint positions scaled to [-1, 1] between their soft limits.

    Args:
        joints: The joints to observe, or an entity for all of its joints.
        noise: Noise added to the observation.
        clip: Range ``(low, high)`` to clip to after the noise.
        scale: Factor applied after the clip.
        history_length: Number of last observations to stack, or 0 for only the current one.
    """


@wp.func
def _joint_pos_normalized(
    world: int,
    joint: int,
    joint_pos: wp.array2d(dtype=float),
    joint_ids: wp.array(dtype=wp.int32),
    zero: float,
    one: float,
) -> float:
    return (joint_pos[world, joint_ids[joint]] - zero) / (one - zero)


@typed_term(
    torch=lambda joint_pos, joint_ids, *, zero, one: (joint_pos[:, joint_ids] - zero) / (one - zero),
    warp=_joint_pos_normalized,
    shape=("worlds", "joint_ids"),
)
def joint_pos_normalized(
    joints: Entity | SubsetSelector,
    zero: float,
    one: float,
    *,
    noise: UniformNoise | None = None,
    clip: tuple[float, float] | None = None,
    scale: float | None = None,
    history_length: int = 0,
) -> Observation:
    """Joint positions mapped linearly between two positions, such as a gripper's openness.

    Args:
        joints: The joints to observe, or an entity for all of its joints.
        zero: Position [m or rad, depending on joint type] that maps to 0.
        one: Position [m or rad, depending on joint type] that maps to 1.
        noise: Noise added to the observation.
        clip: Range ``(low, high)`` to clip to after the noise.
        scale: Factor applied after the clip.
        history_length: Number of last observations to stack, or 0 for only the current one.
    """


# Root state.


@wp.func
def _root_pos_w(
    world: int, axis: int, root_link_pose_w: wp.array(dtype=wp.transformf), env_origins: wp.array(dtype=wp.vec3f)
) -> float:
    return wp.transform_get_translation(root_link_pose_w[world])[axis] - env_origins[world][axis]


@typed_term(
    torch=lambda root_link_pose_w, env_origins: root_link_pose_w[:, :3] - env_origins,
    warp=_root_pos_w,
    shape=("worlds", 3),
)
def root_pos_w(
    entity: Entity,
    *,
    noise: UniformNoise | None = None,
    clip: tuple[float, float] | None = None,
    scale: float | None = None,
    history_length: int = 0,
) -> Observation:
    """Root position [m] relative to the environment origin.

    Args:
        entity: The entity whose root to observe.
        noise: Noise added to the observation [m].
        clip: Range ``(low, high)`` [m] to clip to after the noise.
        scale: Factor applied after the clip.
        history_length: Number of last observations to stack, or 0 for only the current one.
    """


@wp.func
def _distance_from_origin(
    world: int, root_link_pose_w: wp.array(dtype=wp.transformf), env_origins: wp.array(dtype=wp.vec3f)
) -> float:
    position, origin = wp.transform_get_translation(root_link_pose_w[world]), env_origins[world]
    return wp.length(wp.vec2f(position[0] - origin[0], position[1] - origin[1]))


@typed_term(
    torch=lambda root_link_pose_w, env_origins: (root_link_pose_w[:, :2] - env_origins[:, :2]).norm(dim=1),
    warp=_distance_from_origin,
)
def distance_from_origin(entity: Entity, *, record: bool | str = False) -> Quantity:
    """Horizontal distance [m] of the root from the environment origin.

    Args:
        entity: The entity whose root to measure.
        record: Whether to log the value at the end of each episode, or the tag to log it under.
    """


@wp.func
def _root_quat_w(
    world: int, element: int, root_link_pose_w: wp.array(dtype=wp.transformf), make_quat_unique: bool
) -> float:
    quat = wp.transform_get_rotation(root_link_pose_w[world])
    if make_quat_unique and quat[3] < 0.0:
        quat = -quat
    return quat[element]


def _root_quat_w_torch(root_link_pose_w: torch.Tensor, *, make_quat_unique: bool) -> torch.Tensor:
    quat = root_link_pose_w[:, 3:7]
    return math_utils.quat_unique(quat) if make_quat_unique else quat


@typed_term(torch=_root_quat_w_torch, warp=_root_quat_w, shape=("worlds", 4))
def root_quat_w(
    entity: Entity,
    make_quat_unique: bool,
    *,
    noise: UniformNoise | None = None,
    clip: tuple[float, float] | None = None,
    scale: float | None = None,
    history_length: int = 0,
) -> Observation:
    """Root orientation ``(x, y, z, w)`` in the world frame.

    Args:
        entity: The entity whose root to observe.
        make_quat_unique: Whether to flip the quaternion so that its real part is non-negative.
        noise: Noise added to the observation.
        clip: Range ``(low, high)`` to clip to after the noise.
        scale: Factor applied after the clip.
        history_length: Number of last observations to stack, or 0 for only the current one.
    """


@wp.func
def _base_lin_vel(
    world: int,
    axis: int,
    root_link_pose_w: wp.array(dtype=wp.transformf),
    root_com_vel_w: wp.array(dtype=wp.spatial_vectorf),
) -> float:
    quat = wp.transform_get_rotation(root_link_pose_w[world])
    return wp.quat_rotate_inv(quat, wp.spatial_top(root_com_vel_w[world]))[axis]


def _base_lin_vel_torch(root_link_pose_w: torch.Tensor, root_com_vel_w: torch.Tensor) -> torch.Tensor:
    return math_utils.quat_apply_inverse(root_link_pose_w[:, 3:7], root_com_vel_w[:, :3])


@typed_term(torch=_base_lin_vel_torch, warp=_base_lin_vel, shape=("worlds", 3))
def base_lin_vel(
    entity: Entity,
    *,
    noise: UniformNoise | None = None,
    clip: tuple[float, float] | None = None,
    scale: float | None = None,
    history_length: int = 0,
) -> Observation:
    """Root linear velocity in the root frame.

    Args:
        entity: The entity whose root to observe.
        noise: Noise added to the observation [m/s].
        clip: Range ``(low, high)`` [m/s] to clip to after the noise.
        scale: Factor applied after the clip.
        history_length: Number of last observations to stack, or 0 for only the current one.
    """


@wp.func
def _base_ang_vel(
    world: int,
    axis: int,
    root_link_pose_w: wp.array(dtype=wp.transformf),
    root_com_vel_w: wp.array(dtype=wp.spatial_vectorf),
) -> float:
    quat = wp.transform_get_rotation(root_link_pose_w[world])
    return wp.quat_rotate_inv(quat, wp.spatial_bottom(root_com_vel_w[world]))[axis]


def _base_ang_vel_torch(root_link_pose_w: torch.Tensor, root_com_vel_w: torch.Tensor) -> torch.Tensor:
    return math_utils.quat_apply_inverse(root_link_pose_w[:, 3:7], root_com_vel_w[:, 3:6])


@typed_term(torch=_base_ang_vel_torch, warp=_base_ang_vel, shape=("worlds", 3))
def base_ang_vel(
    entity: Entity,
    *,
    noise: UniformNoise | None = None,
    clip: tuple[float, float] | None = None,
    scale: float | None = None,
    history_length: int = 0,
) -> Observation:
    """Root angular velocity in the root frame.

    Args:
        entity: The entity whose root to observe.
        noise: Noise added to the observation [rad/s].
        clip: Range ``(low, high)`` [rad/s] to clip to after the noise.
        scale: Factor applied after the clip.
        history_length: Number of last observations to stack, or 0 for only the current one.
    """


@wp.func
def projected_gravity_b(
    world: int, root_link_pose_w: wp.array(dtype=wp.transformf), gravity_w: wp.array(dtype=wp.vec3f)
) -> wp.vec3f:
    """Return the direction of gravity in the root frame of a world."""
    quat = wp.transform_get_rotation(root_link_pose_w[world])
    return wp.quat_rotate_inv(quat, wp.normalize(gravity_w[world]))


def projected_gravity_torch(root_link_pose_w: torch.Tensor, gravity_w: torch.Tensor) -> torch.Tensor:
    """Return the direction of gravity in the root frame, ``(num_worlds, 3)``."""
    return math_utils.quat_apply_inverse(root_link_pose_w[:, 3:7], math_utils.normalize(gravity_w))


@wp.func
def _projected_gravity(
    world: int, axis: int, root_link_pose_w: wp.array(dtype=wp.transformf), gravity_w: wp.array(dtype=wp.vec3f)
) -> float:
    return projected_gravity_b(world, root_link_pose_w, gravity_w)[axis]


@typed_term(torch=projected_gravity_torch, warp=_projected_gravity, shape=("worlds", 3))
def projected_gravity(
    entity: Entity,
    *,
    noise: UniformNoise | None = None,
    clip: tuple[float, float] | None = None,
    scale: float | None = None,
    history_length: int = 0,
) -> Observation:
    """Direction of gravity in the root frame.

    Args:
        entity: The entity whose root to observe.
        noise: Noise added to the observation.
        clip: Range ``(low, high)`` to clip to after the noise.
        scale: Factor applied after the clip.
        history_length: Number of last observations to stack, or 0 for only the current one.
    """


# Sensors.


@wp.func
def _body_incoming_wrench(
    world: int,
    body: int,
    axis: int,
    force: wp.array2d(dtype=wp.vec3f),
    torque: wp.array2d(dtype=wp.vec3f),
    body_ids: wp.array(dtype=wp.int32),
) -> float:
    index = body_ids[body]
    return force[world, index][axis] if axis < 3 else torque[world, index][axis - 3]


@typed_term(
    torch=lambda force, torque, body_ids: torch.cat((force[:, body_ids], torque[:, body_ids]), dim=-1),
    warp=_body_incoming_wrench,
    shape=("worlds", "body_ids", 6),
)
def body_incoming_wrench(
    bodies: Entity | SubsetSelector,
    *,
    noise: UniformNoise | None = None,
    clip: tuple[float, float] | None = None,
    scale: float | None = None,
    history_length: int = 0,
) -> Observation:
    """Force [N], then torque [N·m], of each body's incoming joint, as ``(worlds, bodies, 6)`` in the joint frame.

    Args:
        bodies: The joint wrench sensor's bodies to observe, or the sensor for all of its bodies.
        noise: Noise added to the observation [N or N·m].
        clip: Range ``(low, high)`` [N or N·m] to clip to after the noise.
        scale: Factor applied after the clip.
        history_length: Number of last observations to stack, or 0 for only the current one.
    """


@wp.func
def _height_scan(
    world: int, ray: int, pos_w: wp.array(dtype=wp.vec3f), ray_hits_w: wp.array2d(dtype=wp.vec3f), offset: float
) -> float:
    return pos_w[world][2] - ray_hits_w[world, ray][2] - offset


@typed_term(
    torch=lambda pos_w, ray_hits_w, *, offset: pos_w[:, 2:3] - ray_hits_w[..., 2] - offset,
    warp=_height_scan,
    shape=("worlds", "rays"),
)
def height_scan(
    scanner: Entity,
    offset: float,
    *,
    noise: UniformNoise | None = None,
    clip: tuple[float, float] | None = None,
    scale: float | None = None,
    history_length: int = 0,
) -> Observation:
    """Height [m] of a ray caster above each of its hits.

    Misses give minus infinity, so clip the observation.

    Args:
        scanner: The ray caster.
        offset: Height [m] subtracted from each value.
        noise: Noise added to the observation [m].
        clip: Range ``(low, high)`` [m] to clip to after the noise.
        scale: Factor applied after the clip.
        history_length: Number of last observations to stack, or 0 for only the current one.
    """


# Actions.


@wp.func
def _last_action(world: int, action: int, actions: wp.array2d(dtype=float)) -> float:
    return actions[world, action]


@typed_term(torch=lambda actions: actions, warp=_last_action, shape=("worlds", "actions"))
def last_action(
    *,
    noise: UniformNoise | None = None,
    clip: tuple[float, float] | None = None,
    scale: float | None = None,
    history_length: int = 0,
) -> Observation:
    """The last actions.

    Args:
        noise: Noise added to the observation.
        clip: Range ``(low, high)`` to clip to after the noise.
        scale: Factor applied after the clip.
        history_length: Number of last observations to stack, or 0 for only the current one.
    """


# Commands.


@wp.func
def _generated_commands(world: int, element: int, command: wp.array2d(dtype=float)) -> float:
    return command[world, element]


@typed_term(torch=lambda command: command, warp=_generated_commands, shape=("worlds", "command"))
def generated_commands(
    command: FieldSelector,
    *,
    noise: UniformNoise | None = None,
    clip: tuple[float, float] | None = None,
    scale: float | None = None,
    history_length: int = 0,
) -> Observation:
    """The value of a command.

    Args:
        command: The command, ``mdp2.commands.<name>``.
        noise: Noise added to the observation.
        clip: Range ``(low, high)`` to clip to after the noise.
        scale: Factor applied after the clip.
        history_length: Number of last observations to stack, or 0 for only the current one.
    """


# Progress.


@wp.func
def _one_hot(world: int, index: int, value: wp.array(dtype=wp.int32)) -> float:
    return wp.where(value[world] == index, 1.0, 0.0)


def _one_hot_torch(value: torch.Tensor, *, size: int) -> torch.Tensor:
    return (value[:, None] == torch.arange(size, device=value.device)).float()


@typed_term(torch=_one_hot_torch, warp=_one_hot, shape=("worlds", "size"))
def one_hot(
    value: FieldSelector, size: int, *, clip: tuple[float, float] | None = None, history_length: int = 0
) -> Observation:
    """One-hot encoding of an integer per world, all zeros for a value outside ``[0, size)``.

    Args:
        value: The integer, such as the subtask that a sequence runs, ``mdp2.progress.stage``.
        size: Number of columns.
        clip: Range ``(low, high)`` to clip to.
        history_length: Number of last observations to stack, or 0 for only the current one.
    """


# Cameras.


@wp.func
def _image_rgb(
    world: int,
    channel: int,
    row: int,
    column: int,
    image: wp.array4d(dtype=wp.uint8),
    mean: wp.vec3f,
    std: wp.vec3f,
) -> float:
    return (float(image[world, row, column, channel]) / 255.0 - mean[channel]) / std[channel]


def _image_rgb_torch(image: torch.Tensor, *, mean: tuple[float, ...], std: tuple[float, ...]) -> torch.Tensor:
    image = image.permute(0, 3, 1, 2).float() / 255.0
    return torch.stack([(image[:, channel] - mean[channel]) / std[channel] for channel in range(3)], dim=1)


@typed_term(torch=_image_rgb_torch, warp=_image_rgb, shape=("worlds", "rgb_channels", "height", "width"))
def image_rgb(
    image: FieldSelector,
    mean: tuple[float, float, float] = (0.0, 0.0, 0.0),
    std: tuple[float, float, float] = (1.0, 1.0, 1.0),
    *,
    clip: tuple[float, float] | None = None,
    history_length: int = 0,
) -> Observation:
    """A camera's color image as ``(3, height, width)``, scaled to [0, 1] and then normalized per channel.

    A concatenated group with ``shape=(3 * frames, height, width)`` and ``history_length=frames`` stacks the last ones.

    Args:
        image: The image, ``camera.rgb``.
        mean: Mean subtracted from each channel.
        std: Standard deviation that divides each channel.
        clip: Range ``(low, high)`` to clip to.
        history_length: Number of last observations to stack, or 0 for only the current one.
    """
