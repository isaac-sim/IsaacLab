# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Warp kernels used by actuators and actuator collections."""

from __future__ import annotations

from functools import cache
from typing import Any

import torch
import warp as wp

from ..utils.warp.index_kernel import IndexKernelDispatcher

"""
Actuator collection kernels.
"""


@wp.kernel(enable_backward=False)
def write_2d_float_with_indices(
    source: wp.array2d(dtype=wp.float32),
    env_ids: wp.array(dtype=Any),
    joint_ids: wp.array(dtype=Any),
    full_data: bool,
    target: wp.array2d(dtype=wp.float32),
):
    """Write 2-D float data into a target buffer using environment and joint indices."""
    env_i, joint_i = wp.tid()
    env_id = env_ids[env_i]
    joint_id = joint_ids[joint_i]
    if full_data:
        target[env_id, joint_id] = source[env_id, joint_id]
    else:
        target[env_id, joint_id] = source[env_i, joint_i]


_WRITE_2D_FLOAT_WITH_INDICES_DISPATCHER = IndexKernelDispatcher(write_2d_float_with_indices, ("env_ids", "joint_ids"))


def write_2d_float_with_indices_kernel(
    env_ids: torch.Tensor | wp.array, joint_ids: torch.Tensor | wp.array
) -> wp.Kernel:
    """Select the indexed float writer for the selector dtypes.

    Args:
        env_ids: Environment indices.
        joint_ids: Joint indices.

    Returns:
        Warp kernel specialized for the two selector dtypes.
    """
    return _WRITE_2D_FLOAT_WITH_INDICES_DISPATCHER.select(env_ids, joint_ids)


@wp.kernel(enable_backward=False)
def write_2d_float_with_mask(
    source: wp.array2d(dtype=wp.float32),
    env_mask: wp.array(dtype=wp.bool),
    joint_mask: wp.array(dtype=wp.bool),
    target: wp.array2d(dtype=wp.float32),
):
    """Write full-sized 2-D float data into a target buffer using masks."""
    env_id, joint_id = wp.tid()
    if env_mask[env_id] and joint_mask[joint_id]:
        target[env_id, joint_id] = source[env_id, joint_id]


@wp.kernel(enable_backward=False)
def scatter_explicit_actuator_outputs(
    source_pos: wp.array2d(dtype=wp.float32),
    source_vel: wp.array2d(dtype=wp.float32),
    source_effort: wp.array2d(dtype=wp.float32),
    source_computed_effort: wp.array2d(dtype=wp.float32),
    source_applied_effort: wp.array2d(dtype=wp.float32),
    source_velocity_limit: wp.array2d(dtype=wp.float32),
    joint_indices: wp.array(dtype=wp.int32),
    target_pos: wp.array2d(dtype=wp.float32),
    target_vel: wp.array2d(dtype=wp.float32),
    target_effort: wp.array2d(dtype=wp.float32),
    target_computed_effort: wp.array2d(dtype=wp.float32),
    target_applied_effort: wp.array2d(dtype=wp.float32),
    target_velocity_limit: wp.array2d(dtype=wp.float32),
):
    """Scatter explicit actuator outputs into full articulation buffers.

    Command outputs are scattered only when present. Computed and applied effort
    and velocity-limit telemetry are always published. Explicit actuator models (for example
    :class:`~isaaclab.actuators.IdealPDActuator`) clear the position and velocity
    commands after computing the effort, so those sources may be null.
    """
    env_id, source_joint_id = wp.tid()
    target_joint_id = joint_indices[source_joint_id]
    if source_pos:
        target_pos[env_id, target_joint_id] = source_pos[env_id, source_joint_id]
    if source_vel:
        target_vel[env_id, target_joint_id] = source_vel[env_id, source_joint_id]
    if source_effort:
        target_effort[env_id, target_joint_id] = source_effort[env_id, source_joint_id]
    target_computed_effort[env_id, target_joint_id] = source_computed_effort[env_id, source_joint_id]
    target_applied_effort[env_id, target_joint_id] = source_applied_effort[env_id, source_joint_id]
    target_velocity_limit[env_id, target_joint_id] = source_velocity_limit[env_id, source_joint_id]


@wp.kernel(enable_backward=False)
def compute_implicit_actuator_batch(
    command_pos: wp.array2d(dtype=wp.float32),
    command_vel: wp.array2d(dtype=wp.float32),
    command_effort: wp.array2d(dtype=wp.float32),
    joint_pos: wp.array2d(dtype=wp.float32),
    joint_vel: wp.array2d(dtype=wp.float32),
    joint_stiffness: wp.array2d(dtype=wp.float32),
    joint_damping: wp.array2d(dtype=wp.float32),
    joint_effort_limits: wp.array2d(dtype=wp.float32),
    velocity_limit: wp.array2d(dtype=wp.float32),
    joint_indices: wp.array(dtype=wp.int32),
    batch_computed_effort: wp.array2d(dtype=wp.float32),
    batch_applied_effort: wp.array2d(dtype=wp.float32),
    target_pos: wp.array2d(dtype=wp.float32),
    target_vel: wp.array2d(dtype=wp.float32),
    target_effort: wp.array2d(dtype=wp.float32),
    computed_effort: wp.array2d(dtype=wp.float32),
    applied_effort: wp.array2d(dtype=wp.float32),
    soft_velocity_limit: wp.array2d(dtype=wp.float32),
):
    """Compute and publish one implicit actuator execution batch."""
    env_id, batch_joint_id = wp.tid()
    joint_id = joint_indices[batch_joint_id]

    position_target = command_pos[env_id, joint_id]
    velocity_target = command_vel[env_id, joint_id]
    feedforward = command_effort[env_id, joint_id]
    effort = (
        joint_stiffness[env_id, joint_id] * (position_target - joint_pos[env_id, joint_id])
        + joint_damping[env_id, joint_id] * (velocity_target - joint_vel[env_id, joint_id])
        + feedforward
    )
    limit = joint_effort_limits[env_id, joint_id]
    clamped_effort = wp.clamp(effort, -limit, limit)

    batch_computed_effort[env_id, batch_joint_id] = effort
    batch_applied_effort[env_id, batch_joint_id] = clamped_effort
    target_pos[env_id, joint_id] = position_target
    target_vel[env_id, joint_id] = velocity_target
    target_effort[env_id, joint_id] = feedforward
    computed_effort[env_id, joint_id] = effort
    applied_effort[env_id, joint_id] = clamped_effort
    soft_velocity_limit[env_id, joint_id] = velocity_limit[env_id, batch_joint_id]


"""
DC motor and network actuator kernels.
"""


@wp.func
def dc_motor_clip(
    effort: wp.float32,
    joint_vel: wp.float32,
    saturation_effort: wp.float32,
    vel_at_effort_lim: wp.float32,
    velocity_limit: wp.float32,
    effort_limit: wp.float32,
) -> wp.float32:
    """Clip an effort to the DC motor's torque-speed limits (see :class:`~isaaclab.actuators.DCMotor`)."""
    vel = wp.min(wp.max(joint_vel, -vel_at_effort_lim), vel_at_effort_lim)
    max_effort = wp.min(saturation_effort * (1.0 - vel / velocity_limit), effort_limit)
    min_effort = wp.max(saturation_effort * (-1.0 - vel / velocity_limit), -effort_limit)
    return wp.min(wp.max(effort, min_effort), max_effort)


@wp.kernel(enable_backward=False)
def clip_dc_motor_effort(
    # input
    effort: wp.array2d(dtype=wp.float32),
    joint_vel: wp.array2d(dtype=wp.float32),
    saturation_effort: wp.array2d(dtype=wp.float32),
    vel_at_effort_lim: wp.array2d(dtype=wp.float32),
    velocity_limit: wp.array2d(dtype=wp.float32),
    effort_limit: wp.array2d(dtype=wp.float32),
    # output
    applied_effort: wp.array2d(dtype=wp.float32),
):
    """Clip the effort of each (env, joint) to the DC motor limits. Launch with ``dim=(num_envs, num_joints)``."""
    env_id, joint = wp.tid()
    applied_effort[env_id, joint] = dc_motor_clip(
        effort[env_id, joint],
        joint_vel[env_id, joint],
        saturation_effort[env_id, joint],
        vel_at_effort_lim[env_id, joint],
        velocity_limit[env_id, joint],
        effort_limit[env_id, joint],
    )


@wp.kernel(enable_backward=False)
def scale_and_clip_torque(
    # input
    torque: wp.array2d(dtype=wp.float32),
    joint_vel: wp.array2d(dtype=wp.float32),
    torque_scale: wp.float32,
    saturation_effort: wp.array2d(dtype=wp.float32),
    vel_at_effort_lim: wp.array2d(dtype=wp.float32),
    velocity_limit: wp.array2d(dtype=wp.float32),
    effort_limit: wp.array2d(dtype=wp.float32),
    # output
    computed_effort: wp.array2d(dtype=wp.float32),
    applied_effort: wp.array2d(dtype=wp.float32),
):
    """Scale the network torque of each (env, joint) and clip it to the DC motor limits.

    Launch with ``dim=(num_envs, num_joints)``.
    """
    env_id, joint = wp.tid()
    effort = torque[env_id, joint] * torque_scale
    computed_effort[env_id, joint] = effort
    applied_effort[env_id, joint] = dc_motor_clip(
        effort,
        joint_vel[env_id, joint],
        saturation_effort[env_id, joint],
        vel_at_effort_lim[env_id, joint],
        velocity_limit[env_id, joint],
        effort_limit[env_id, joint],
    )


@wp.kernel(enable_backward=False)
def write_lstm_input(
    # input
    joint_pos_target: wp.array2d(dtype=wp.float32),
    joint_pos: wp.array2d(dtype=wp.float32),
    joint_vel: wp.array2d(dtype=wp.float32),
    # output
    network_input: wp.array3d(dtype=wp.float32),
):
    """Write the joint position error and velocity of each (env, joint) as its network input.

    Launch with ``dim=(num_envs, num_joints)``; ``network_input`` has shape ``(num_envs, num_joints, 2)``.
    """
    env_id, joint = wp.tid()
    network_input[env_id, joint, 0] = joint_pos_target[env_id, joint] - joint_pos[env_id, joint]
    network_input[env_id, joint, 1] = joint_vel[env_id, joint]


@wp.func
def _push_newest(history: wp.array3d(dtype=wp.float32), env_id: int, joint: int, sample: wp.float32):
    """Move the history of one (env, joint) back by one step and write ``sample`` as its newest entry."""
    for t in range(history.shape[1] - 1):
        k = history.shape[1] - 1 - t
        history[env_id, k, joint] = history[env_id, k - 1, joint]
    history[env_id, 0, joint] = sample


@cache
def make_update_mlp_history(history_indices: tuple[int, ...], pos_first: bool) -> wp.Kernel:
    """Build the kernel that records the newest joint position error and velocity, then writes the scaled samples
    the network reads.

    The samples the network reads and the order of its input columns are fixed when the actuator is built, so the
    kernel compiles them in; one kernel is built per distinct pair of arguments.

    Args:
        history_indices: History samples the network reads, counted from the newest (zero).
        pos_first: Whether each network input row holds its position errors before its velocities.

    Returns:
        The kernel. Launch it with ``dim=(num_envs, num_joints)``; its ``network_input`` has shape
        ``(num_envs, num_joints, 2 * len(history_indices))``.
    """
    num_samples = len(history_indices)
    sample_indices = wp.types.vector(num_samples, wp.int32)(*history_indices)
    pos_column = 0 if pos_first else num_samples
    vel_column = num_samples - pos_column

    @wp.kernel(enable_backward=False, module="unique")
    def update_mlp_history(
        # input
        joint_pos_target: wp.array2d(dtype=wp.float32),
        joint_pos: wp.array2d(dtype=wp.float32),
        joint_vel: wp.array2d(dtype=wp.float32),
        pos_scale: wp.float32,
        vel_scale: wp.float32,
        # output
        joint_pos_error_history: wp.array3d(dtype=wp.float32),
        joint_vel_history: wp.array3d(dtype=wp.float32),
        network_input: wp.array3d(dtype=wp.float32),
    ):
        env_id, joint = wp.tid()
        error = joint_pos_target[env_id, joint] - joint_pos[env_id, joint]
        _push_newest(joint_pos_error_history, env_id, joint, error)
        _push_newest(joint_vel_history, env_id, joint, joint_vel[env_id, joint])
        for i in range(wp.static(num_samples)):
            index = wp.static(sample_indices)[i]
            network_input[env_id, joint, wp.static(pos_column) + i] = (
                pos_scale * joint_pos_error_history[env_id, index, joint]
            )
            network_input[env_id, joint, wp.static(vel_column) + i] = (
                vel_scale * joint_vel_history[env_id, index, joint]
            )

    return update_mlp_history
