# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

from functools import cache
from typing import Any

import torch
import warp as wp

from isaaclab.utils.warp.index_kernel import IndexKernelDispatcher
from isaaclab.utils.warp.math import scale_interval

"""
Articulation-specific warp functions.
"""


"""
Articulation-specific warp kernels.
"""


@wp.kernel
def write_joint_position_with_sim_ids(
    in_data: wp.array2d(dtype=wp.float32),
    env_ids: wp.array(dtype=Any),
    joint_ids: wp.array(dtype=Any),
    user_to_backend: wp.array(dtype=wp.int32),
    has_ordering: bool,
    full_data: bool,
    user_pos: wp.array2d(dtype=wp.float32),
    backend_pos: wp.array2d(dtype=wp.float32),
    sim_env_ids: wp.array(dtype=wp.int32),
) -> None:
    """Write joint positions and materialize simulator indices."""
    i, j = wp.tid()
    env_id = wp.int32(env_ids[i])
    joint_id = wp.int32(joint_ids[j])
    value = in_data[env_id, joint_id] if full_data else in_data[i, j]
    user_pos[env_id, joint_id] = value
    if has_ordering:
        backend_pos[env_id, user_to_backend[joint_id]] = value
    if j == 0:
        sim_env_ids[i] = env_id


_WRITE_JOINT_POSITION_WITH_SIM_IDS = IndexKernelDispatcher(write_joint_position_with_sim_ids, ("env_ids", "joint_ids"))


def write_joint_position_with_sim_ids_kernel(
    env_ids: wp.array | torch.Tensor, joint_ids: wp.array | torch.Tensor
) -> wp.Kernel:
    """Select the joint-position writer for the selector dtypes."""
    return _WRITE_JOINT_POSITION_WITH_SIM_IDS.select(env_ids, joint_ids)


@wp.kernel
def write_joint_velocity_with_sim_ids(
    in_data: wp.array2d(dtype=wp.float32),
    env_ids: wp.array(dtype=Any),
    joint_ids: wp.array(dtype=Any),
    user_to_backend: wp.array(dtype=wp.int32),
    has_ordering: bool,
    full_data: bool,
    user_vel: wp.array2d(dtype=wp.float32),
    user_prev_vel: wp.array2d(dtype=wp.float32),
    user_acc: wp.array2d(dtype=wp.float32),
    backend_vel: wp.array2d(dtype=wp.float32),
    sim_env_ids: wp.array(dtype=wp.int32),
) -> None:
    """Write joint velocities and materialize simulator indices."""
    i, j = wp.tid()
    env_id = wp.int32(env_ids[i])
    joint_id = wp.int32(joint_ids[j])
    value = in_data[env_id, joint_id] if full_data else in_data[i, j]
    user_vel[env_id, joint_id] = value
    user_prev_vel[env_id, joint_id] = value
    user_acc[env_id, joint_id] = 0.0
    if has_ordering:
        backend_vel[env_id, user_to_backend[joint_id]] = value
    if j == 0:
        sim_env_ids[i] = env_id


_WRITE_JOINT_VELOCITY_WITH_SIM_IDS = IndexKernelDispatcher(write_joint_velocity_with_sim_ids, ("env_ids", "joint_ids"))


def write_joint_velocity_with_sim_ids_kernel(
    env_ids: wp.array | torch.Tensor, joint_ids: wp.array | torch.Tensor
) -> wp.Kernel:
    """Select the joint-velocity writer for the selector dtypes."""
    return _WRITE_JOINT_VELOCITY_WITH_SIM_IDS.select(env_ids, joint_ids)


@wp.kernel
def write_joint_state_with_sim_ids(
    position: wp.array2d(dtype=wp.float32),
    velocity: wp.array2d(dtype=wp.float32),
    env_ids: wp.array(dtype=Any),
    joint_ids: wp.array(dtype=Any),
    user_to_backend: wp.array(dtype=wp.int32),
    has_ordering: bool,
    full_data: bool,
    user_pos: wp.array2d(dtype=wp.float32),
    user_vel: wp.array2d(dtype=wp.float32),
    user_prev_vel: wp.array2d(dtype=wp.float32),
    user_acc: wp.array2d(dtype=wp.float32),
    backend_pos: wp.array2d(dtype=wp.float32),
    backend_vel: wp.array2d(dtype=wp.float32),
    sim_env_ids: wp.array(dtype=wp.int32),
) -> None:
    """Write joint state and materialize simulator indices."""
    i, j = wp.tid()
    env_id = wp.int32(env_ids[i])
    joint_id = wp.int32(joint_ids[j])
    pos_value = position[env_id, joint_id] if full_data else position[i, j]
    vel_value = velocity[env_id, joint_id] if full_data else velocity[i, j]
    user_pos[env_id, joint_id] = pos_value
    user_vel[env_id, joint_id] = vel_value
    user_prev_vel[env_id, joint_id] = vel_value
    user_acc[env_id, joint_id] = 0.0
    if has_ordering:
        backend_id = user_to_backend[joint_id]
        backend_pos[env_id, backend_id] = pos_value
        backend_vel[env_id, backend_id] = vel_value
    if j == 0:
        sim_env_ids[i] = env_id


_WRITE_JOINT_STATE_WITH_SIM_IDS = IndexKernelDispatcher(write_joint_state_with_sim_ids, ("env_ids", "joint_ids"))


def write_joint_state_with_sim_ids_kernel(
    env_ids: wp.array | torch.Tensor, joint_ids: wp.array | torch.Tensor
) -> wp.Kernel:
    """Select the joint-state writer for the selector dtypes."""
    return _WRITE_JOINT_STATE_WITH_SIM_IDS.select(env_ids, joint_ids)


@wp.kernel
def get_joint_acc_from_joint_vel(
    joint_vel: wp.array2d(dtype=wp.float32),
    prev_joint_vel: wp.array2d(dtype=wp.float32),
    dt: wp.float32,
    joint_acc: wp.array2d(dtype=wp.float32),
):
    """Compute the joint acceleration from the joint velocity using finite differencing.

    This kernel computes the joint acceleration by taking the difference between the current
    and previous joint velocities, divided by the time step. It also updates the previous
    joint velocity buffer with the current values.

    Args:
        joint_vel: Input array of current joint velocities. Shape is (num_envs, num_joints).
        prev_joint_vel: Input/output array of previous joint velocities. Shape is (num_envs, num_joints).
            This buffer is updated with the current joint velocities after computing acceleration.
        dt: Input time step (scalar) used for finite differencing.
        joint_acc: Output array where joint accelerations are written. Shape is (num_envs, num_joints).
    """
    i, j = wp.tid()
    joint_acc[i, j] = (joint_vel[i, j] - prev_joint_vel[i, j]) / dt
    prev_joint_vel[i, j] = joint_vel[i, j]


@wp.kernel
def write_joint_limit_data_to_buffer(
    in_data: wp.array2d(dtype=wp.vec2f),
    soft_limit_factor: wp.float32,
    env_ids: wp.array(dtype=Any),
    joint_ids: wp.array(dtype=Any),
    from_mask: bool,
    joint_pos_limits: wp.array2d(dtype=wp.vec2f),
    soft_joint_pos_limits: wp.array2d(dtype=wp.vec2f),
    default_joint_pos: wp.array2d(dtype=wp.float32),
    clamped_defaults: wp.array(dtype=wp.int32),
    sim_env_ids: wp.array(dtype=wp.int32),
):
    """Write joint limit data to the output buffers and compute soft limits.

    This kernel writes joint position limits from the input array to the output buffer,
    computes soft joint position limits, and clamps default joint positions if they
    fall outside the limits.

    Args:
        in_data: Input array containing joint position limits as vec2f (lower, upper).
            Shape is (num_envs, num_joints) or (num_selected_envs, num_selected_joints)
            depending on from_mask.
        soft_limit_factor: Input scalar factor for computing soft limits (typically 0.0-1.0).
        env_ids: Input array of environment indices to write to. Shape is (num_selected_envs,).
        joint_ids: Input array of joint indices to write to. Shape is (num_selected_joints,).
        from_mask: Input flag indicating whether to use masked indexing. If True, indices from
            env_ids and joint_ids are used to index into in_data. If False, in_data is indexed
            directly using the thread indices.
        joint_pos_limits: Output array where joint position limits are written. Shape is
            (num_envs, num_joints).
        soft_joint_pos_limits: Output array where soft joint position limits are written.
            Shape is (num_envs, num_joints).
        default_joint_pos: Input/output array of default joint positions. If any values fall
            outside the limits, they are clamped. Shape is (num_envs, num_joints).
        clamped_defaults: Output 1-element array flag indicating whether any default joint
            positions were clamped. Non-zero if any clamping occurred. Shape is (1,).
    """
    i, j = wp.tid()
    env_id = wp.int32(env_ids[i])
    joint_id = wp.int32(joint_ids[j])
    if j == 0:
        sim_env_ids[i] = env_id
    if from_mask:
        joint_pos_limits[env_id, joint_id] = in_data[env_id, joint_id]
    else:
        joint_pos_limits[env_id, joint_id] = in_data[i, j]
    if (default_joint_pos[env_id, joint_id] < joint_pos_limits[env_id, joint_id][0]) or default_joint_pos[
        env_id, joint_id
    ] > joint_pos_limits[env_id, joint_id][1]:
        wp.atomic_add(clamped_defaults, 0, 1)
        default_joint_pos[env_id, joint_id] = wp.clamp(
            default_joint_pos[env_id, joint_id],
            joint_pos_limits[env_id, joint_id][0],
            joint_pos_limits[env_id, joint_id][1],
        )
    soft_joint_pos_limits[env_id, joint_id] = scale_interval(joint_pos_limits[env_id, joint_id], soft_limit_factor)


@wp.func
def _write_joint_friction_component(
    in_data: wp.float32,
    data_i: wp.int32,
    data_j: wp.int32,
    env_id: wp.int32,
    joint_id: wp.int32,
    component: wp.int32,
    out_data: wp.array2d(dtype=wp.float32),
    friction_props: wp.array3d(dtype=wp.float32),
):
    out_data[env_id, joint_id] = in_data
    friction_props[env_id, joint_id, component] = in_data


@wp.func
def _write_joint_friction_component(
    in_data: wp.array2d(dtype=wp.float32),
    data_i: wp.int32,
    data_j: wp.int32,
    env_id: wp.int32,
    joint_id: wp.int32,
    component: wp.int32,
    out_data: wp.array2d(dtype=wp.float32),
    friction_props: wp.array3d(dtype=wp.float32),
):
    if in_data:
        value = in_data[data_i, data_j]
        out_data[env_id, joint_id] = value
        friction_props[env_id, joint_id, component] = value


@wp.kernel
def write_joint_friction_data_to_buffer(
    in_friction: Any,
    in_dynamic_friction: Any,
    in_viscous_friction: Any,
    env_ids: wp.array(dtype=Any),
    joint_ids: wp.array(dtype=Any),
    from_mask: bool,
    out_friction: wp.array2d(dtype=wp.float32),
    out_dynamic_friction: wp.array2d(dtype=wp.float32),
    out_viscous_friction: wp.array2d(dtype=wp.float32),
    friction_props: wp.array3d(dtype=wp.float32),
    sim_env_ids: wp.array(dtype=wp.int32),
):
    """Write joint friction data to the output buffers.

    This kernel writes scalar or array joint friction coefficients to output buffers
    and updates the friction properties array used by the physics simulation.

    Args:
        in_friction: Scalar or array containing joint friction coefficients. Array shape is
            (num_envs, num_joints) or (num_selected_envs, num_selected_joints) depending
            on from_mask. Can be None if not provided.
        in_dynamic_friction: Scalar or array containing joint dynamic friction coefficients.
            Shape is (num_envs, num_joints) or (num_selected_envs, num_selected_joints).
            Can be None if not provided.
        in_viscous_friction: Scalar or array containing joint viscous friction coefficients.
            Shape is (num_envs, num_joints) or (num_selected_envs, num_selected_joints).
            Can be None if not provided.
        env_ids: Input array of environment indices to write to. Shape is (num_selected_envs,).
        joint_ids: Input array of joint indices to write to. Shape is (num_selected_joints,).
        from_mask: Input flag indicating whether to use masked indexing. If True, indices from
            env_ids and joint_ids are used to index into input arrays. If False, input arrays
            are indexed directly using the thread indices.
        out_friction: Output array where joint friction coefficients are written. Shape is
            (num_envs, num_joints).
        out_dynamic_friction: Output array where joint dynamic friction coefficients are written.
            Shape is (num_envs, num_joints).
        out_viscous_friction: Output array where joint viscous friction coefficients are written.
            Shape is (num_envs, num_joints).
        friction_props: Output array where friction properties are written for the physics
            simulation. Shape is (num_envs, num_joints, 3) where the last dimension contains
            [friction, dynamic_friction, viscous_friction].
    """
    i, j = wp.tid()
    env_id = wp.int32(env_ids[i])
    joint_id = wp.int32(joint_ids[j])
    if j == 0:
        sim_env_ids[i] = env_id
    data_i, data_j = i, j
    if from_mask:
        data_i, data_j = env_id, joint_id
    _write_joint_friction_component(in_friction, data_i, data_j, env_id, joint_id, 0, out_friction, friction_props)
    _write_joint_friction_component(
        in_dynamic_friction, data_i, data_j, env_id, joint_id, 1, out_dynamic_friction, friction_props
    )
    _write_joint_friction_component(
        in_viscous_friction, data_i, data_j, env_id, joint_id, 2, out_viscous_friction, friction_props
    )


@wp.kernel
def write_joint_friction_param_to_buffer(
    in_data: wp.array2d(dtype=wp.float32),
    env_ids: wp.array(dtype=Any),
    joint_ids: wp.array(dtype=Any),
    buffer_index: wp.int32,
    from_mask: bool,
    out_data: wp.array2d(dtype=wp.float32),
    out_buffer: wp.array3d(dtype=wp.float32),
    sim_env_ids: wp.array(dtype=wp.int32),
):
    """Write a joint friction parameter to the output buffers.

    This kernel writes a single joint friction parameter (e.g., dynamic or viscous friction)
    from the input array to both a 2D output array and a specific slice of a 3D buffer array.

    Args:
        in_data: Input array containing joint friction parameter values. Shape is
            (num_envs, num_joints) or (num_selected_envs, num_selected_joints) depending
            on from_mask.
        env_ids: Input array of environment indices to write to. Shape is (num_selected_envs,).
        joint_ids: Input array of joint indices to write to. Shape is (num_selected_joints,).
        buffer_index: Input scalar index specifying which slice of the 3D buffer to write to.
            Typically 0 for friction, 1 for dynamic friction, or 2 for viscous friction.
        from_mask: Input flag indicating whether to use masked indexing. If True, indices from
            env_ids and joint_ids are used to index into in_data. If False, in_data is indexed
            directly using the thread indices.
        out_data: Output array where friction parameter values are written. Shape is
            (num_envs, num_joints).
        out_buffer: Output 3D array where friction parameter values are written to the specified
            slice. Shape is (num_envs, num_joints, num_friction_params).
    """
    i, j = wp.tid()
    env_id = wp.int32(env_ids[i])
    joint_id = wp.int32(joint_ids[j])
    if j == 0:
        sim_env_ids[i] = env_id
    if from_mask:
        out_data[env_id, joint_id] = in_data[env_id, joint_id]
        out_buffer[env_id, joint_id, buffer_index] = in_data[env_id, joint_id]
    else:
        out_data[env_id, joint_id] = in_data[i, j]
        out_buffer[env_id, joint_id, buffer_index] = in_data[i, j]


_WRITE_JOINT_LIMIT_DATA_TO_BUFFER_DISPATCHER = IndexKernelDispatcher(
    write_joint_limit_data_to_buffer, ("env_ids", "joint_ids")
)


@cache
def _joint_friction_data_dispatcher(scalar_inputs: tuple[bool, bool, bool]) -> IndexKernelDispatcher:
    names = ("in_friction", "in_dynamic_friction", "in_viscous_friction")
    argument_types = {
        name: wp.float32 if scalar else wp.array2d(dtype=wp.float32)
        for name, scalar in zip(names, scalar_inputs, strict=True)
    }
    return IndexKernelDispatcher(write_joint_friction_data_to_buffer, ("env_ids", "joint_ids"), argument_types)


_WRITE_JOINT_FRICTION_PARAM_TO_BUFFER_DISPATCHER = IndexKernelDispatcher(
    write_joint_friction_param_to_buffer, ("env_ids", "joint_ids")
)


def write_joint_limit_data_to_buffer_kernel(
    env_ids: wp.array | torch.Tensor, joint_ids: wp.array | torch.Tensor
) -> wp.Kernel:
    """Select the joint-limit writer for the selector dtypes."""
    return _WRITE_JOINT_LIMIT_DATA_TO_BUFFER_DISPATCHER.select(env_ids, joint_ids)


def write_joint_friction_data_to_buffer_kernel(
    env_ids: wp.array | torch.Tensor,
    joint_ids: wp.array | torch.Tensor,
    in_friction: float | torch.Tensor | wp.array | None = None,
    in_dynamic_friction: float | torch.Tensor | wp.array | None = None,
    in_viscous_friction: float | torch.Tensor | wp.array | None = None,
) -> wp.Kernel:
    """Select the joint-friction writer for scalar inputs and selector dtypes."""
    scalar_inputs = tuple(
        isinstance(value, (int, float)) for value in (in_friction, in_dynamic_friction, in_viscous_friction)
    )
    return _joint_friction_data_dispatcher(scalar_inputs).select(env_ids, joint_ids)


def write_joint_friction_param_to_buffer_kernel(
    env_ids: wp.array | torch.Tensor, joint_ids: wp.array | torch.Tensor
) -> wp.Kernel:
    """Select the joint-friction parameter writer for the selector dtypes."""
    return _WRITE_JOINT_FRICTION_PARAM_TO_BUFFER_DISPATCHER.select(env_ids, joint_ids)


@wp.kernel
def update_default_joint_values(
    source: wp.array(dtype=wp.float32),
    ids: wp.array(dtype=wp.int32),
    target: wp.array2d(dtype=wp.float32),
):
    """Update default joint values from a source array using joint indices.

    This kernel writes values from a 1D source array to specific joint indices in a 2D
    target array for all environments.

    Args:
        source: Input array containing joint values to write. Shape is (num_joints,).
        ids: Input array of joint indices specifying which joints to update. Shape is
            (num_selected_joints,).
        target: Output array where joint values are written. Shape is (num_envs, num_joints).
            Values are written to target[i, ids[j]] for all environments i.
    """
    i, j = wp.tid()
    target[i, ids[j]] = source[j]


@wp.kernel
def extract_friction_properties(
    friction_props: wp.array3d(dtype=wp.float32),
    out_friction: wp.array2d(dtype=wp.float32),
    out_dynamic_friction: wp.array2d(dtype=wp.float32),
    out_viscous_friction: wp.array2d(dtype=wp.float32),
):
    """Extract friction properties from a 3D array into separate 2D arrays.

    This kernel extracts the three friction components (static friction, dynamic friction,
    and viscous friction) from a 3D friction properties array into three separate 2D arrays.

    Args:
        friction_props: Input 3D array containing friction properties. Shape is
            (num_envs, num_joints, 3) where the last dimension contains
            [friction, dynamic_friction, viscous_friction].
        out_friction: Output array where static friction coefficients are written.
            Shape is (num_envs, num_joints).
        out_dynamic_friction: Output array where dynamic friction coefficients are written.
            Shape is (num_envs, num_joints).
        out_viscous_friction: Output array where viscous friction coefficients are written.
            Shape is (num_envs, num_joints).
    """
    i, j = wp.tid()
    out_friction[i, j] = friction_props[i, j, 0]
    out_dynamic_friction[i, j] = friction_props[i, j, 1]
    out_viscous_friction[i, j] = friction_props[i, j, 2]
