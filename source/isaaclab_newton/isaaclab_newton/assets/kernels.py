# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

from functools import cache
from typing import TYPE_CHECKING, Any

import torch
import warp as wp

from isaaclab.utils.warp.index_kernel import IndexKernelDispatcher
from isaaclab.utils.warp.math import velocity_at_offset
from isaaclab.utils.warp.wrench import pack_body_wrench_to_world, world_wrench_at_com
from isaaclab.utils.wrench_composer import WrenchComposer

if TYPE_CHECKING:
    from isaaclab_newton.assets import Articulation, RigidObject, RigidObjectCollection

"""
Shared @wp.func helpers.
"""


@wp.func
def get_link_vel_from_root_com_vel_func(
    com_vel: wp.spatial_vectorf,
    link_pose: wp.transformf,
    body_com_pos_b: wp.vec3f,
):
    """Compute link velocity from center-of-mass velocity.

    Transforms a COM spatial velocity into a link-frame velocity by projecting
    the angular velocity contribution from the COM offset relative to the link frame.

    Args:
        com_vel: COM spatial velocity (linear, angular).
        link_pose: Link pose in world frame.
        body_com_pos_b: COM position in body (link) frame.

    Returns:
        Link spatial velocity (linear, angular).
    """
    offset = wp.quat_rotate(wp.transform_get_rotation(link_pose), -body_com_pos_b)
    return wp.spatial_vector(velocity_at_offset(com_vel, offset), wp.spatial_bottom(com_vel))


@wp.func
def get_com_pose_from_link_pose_func(
    link_pose: wp.transformf,
    body_com_pos_b: wp.vec3f,
):
    """Compute COM pose in world frame from link pose and body-frame COM offset.

    Args:
        link_pose: Link pose in world frame.
        body_com_pos_b: COM position in body (link) frame.

    Returns:
        COM pose in world frame.
    """
    return link_pose * wp.transformf(body_com_pos_b, wp.quatf(0.0, 0.0, 0.0, 1.0))


@wp.func
def get_link_velocity_in_com_frame_func(
    link_velocity_w: wp.spatial_vectorf,
    link_pose_w: wp.transformf,
    body_com_pos_b: wp.vec3f,
):
    """Compute COM velocity from link velocity by accounting for the COM offset.

    Transforms a link-frame spatial velocity into a COM-frame velocity by adding
    the cross-product contribution of the COM offset rotated into the world frame.

    Args:
        link_velocity_w: Link spatial velocity in world frame (linear, angular).
        link_pose_w: Link pose in world frame.
        body_com_pos_b: COM position in body (link) frame.

    Returns:
        COM spatial velocity in world frame (linear, angular).
    """
    offset = wp.quat_rotate(wp.transform_get_rotation(link_pose_w), body_com_pos_b)
    return wp.spatial_vector(velocity_at_offset(link_velocity_w, offset), wp.spatial_bottom(link_velocity_w))


@wp.func
def get_com_pose_in_link_frame_func(
    com_pose_w: wp.transformf,
    com_pos_b: wp.vec3f,
):
    """Compute link pose in world frame from COM pose by inverting the body-frame COM offset.

    This is the inverse of ``get_com_pose_from_link_pose_func``. Given the COM pose in
    world frame and the COM position offset in body frame, it recovers the link pose in
    world frame. Newton COM always has identity orientation, so only position is needed.

    Args:
        com_pose_w: COM pose in world frame.
        com_pos_b: COM position in body (link) frame.

    Returns:
        Link pose in world frame.
    """
    com_rot_w = wp.transform_get_rotation(com_pose_w)
    link_pos_w = wp.transform_get_translation(com_pose_w) - wp.quat_rotate(com_rot_w, com_pos_b)
    return wp.transform(link_pos_w, com_rot_w)


"""
Root-level @wp.kernel (1D — used by RigidObject + Articulation).
"""


@wp.kernel
def get_root_link_vel_from_root_com_vel(
    com_vel: wp.array(dtype=wp.spatial_vectorf),
    link_pose: wp.array(dtype=wp.transformf),
    body_com_pos_b: wp.array2d(dtype=wp.vec3f),
    link_vel: wp.array(dtype=wp.spatial_vectorf),
):
    """Compute root link velocity from root center-of-mass velocity.

    This kernel transforms the root COM velocity into link-frame velocity by projecting
    the angular velocity contribution from the COM offset.

    Args:
        com_vel: Input array of root COM spatial velocities. Shape is (num_envs,).
        link_pose: Input array of root link poses in world frame. Shape is (num_envs,).
        body_com_pos_b: Input array of body COM positions in body frame. Shape is (num_envs, num_bodies).
            Only the first body (index 0) is used for the root.
        link_vel: Output array where root link velocities are written. Shape is (num_envs,).
    """
    i = wp.tid()
    link_vel[i] = get_link_vel_from_root_com_vel_func(com_vel[i], link_pose[i], body_com_pos_b[i, 0])


@wp.kernel
def get_root_com_pose_from_root_link_pose(
    link_pose: wp.array(dtype=wp.transformf),
    body_com_pos_b: wp.array2d(dtype=wp.vec3f),
    com_pose_w: wp.array(dtype=wp.transformf),
):
    """Compute root COM pose from root link pose.

    This kernel transforms the root link pose to the root COM pose using the body COM offset.

    Args:
        link_pose: Input array of root link poses in world frame. Shape is (num_envs,).
        body_com_pos_b: Input array of body COM positions in body frame. Shape is (num_envs, num_bodies).
            Only the first body (index 0) is used for the root.
        com_pose_w: Output array where root COM poses are written. Shape is (num_envs,).
    """
    i = wp.tid()
    com_pose_w[i] = get_com_pose_from_link_pose_func(link_pose[i], body_com_pos_b[i, 0])


"""
Body-level @wp.kernel (2D — used by Articulation + RigidObjectCollection).
"""


@wp.kernel
def get_body_link_vel_from_body_com_vel(
    body_com_vel: wp.array2d(dtype=wp.spatial_vectorf),
    body_link_pose: wp.array2d(dtype=wp.transformf),
    body_com_pos_b: wp.array2d(dtype=wp.vec3f),
    body_link_vel: wp.array2d(dtype=wp.spatial_vectorf),
):
    """Compute body link velocities from body COM velocities for all bodies.

    This kernel transforms COM velocities into link-frame velocities by projecting
    the angular velocity contribution from the COM offset, for each body in each environment.

    Args:
        body_com_vel: Input array of body COM spatial velocities. Shape is (num_envs, num_bodies).
        body_link_pose: Input array of body link poses in world frame. Shape is (num_envs, num_bodies).
        body_com_pos_b: Input array of body COM positions in body frame. Shape is (num_envs, num_bodies).
        body_link_vel: Output array where body link velocities are written. Shape is (num_envs, num_bodies).
    """
    i, j = wp.tid()
    body_link_vel[i, j] = get_link_vel_from_root_com_vel_func(
        body_com_vel[i, j], body_link_pose[i, j], body_com_pos_b[i, j]
    )


@wp.kernel
def get_body_com_pose_from_body_link_pose(
    body_link_pose: wp.array2d(dtype=wp.transformf),
    body_com_pos_b: wp.array2d(dtype=wp.vec3f),
    body_com_pose_w: wp.array2d(dtype=wp.transformf),
):
    """Compute body COM poses from body link poses for all bodies.

    This kernel transforms link poses to COM poses using the body COM offset in the body frame.

    Args:
        body_link_pose: Input array of body link poses in world frame. Shape is (num_envs, num_bodies).
        body_com_pos_b: Input array of body COM positions in body frame. Shape is (num_envs, num_bodies).
        body_com_pose_w: Output array where body COM poses in world frame are written.
            Shape is (num_envs, num_bodies).
    """
    i, j = wp.tid()
    body_com_pose_w[i, j] = get_com_pose_from_link_pose_func(body_link_pose[i, j], body_com_pos_b[i, j])


"""
Derived property kernels.
"""


@wp.kernel
def projected_gravity_b_kernel(
    gravity_w: wp.array(dtype=wp.vec3f),
    quat: wp.array(dtype=wp.quatf),
    projected_gravity_b: wp.array(dtype=wp.vec3f),
):
    """Project per-env world-frame gravity into the base frame as a unit vector.

    ``gravity_w`` carries magnitude (m/s^2) and is normalized internally, so the
    result stays direction-only under per-env gravity randomization.
    ``wp.normalize`` maps a zero vector to zero, so disabled gravity is safe.

    Args:
        gravity_w: World-frame gravity vector per env. Shape is (num_envs,).
        quat: Per-env body quaternion. Shape is (num_envs,).
        projected_gravity_b: Output unit-vector projection. Shape is (num_envs,).
    """
    i = wp.tid()
    projected_gravity_b[i] = wp.quat_rotate_inv(quat[i], wp.normalize(gravity_w[i]))


@wp.kernel
def projected_gravity_b_2D_kernel(
    gravity_w: wp.array(dtype=wp.vec3f),
    quat: wp.array2d(dtype=wp.quatf),
    projected_gravity_b: wp.array2d(dtype=wp.vec3f),
):
    """Project per-env world-frame gravity into per-body base frame as a unit vector.

    Broadcasts the per-env ``gravity_w[i]`` across all bodies of env ``i``.

    Args:
        gravity_w: World-frame gravity vector per env. Shape is (num_envs,).
        quat: Per-body quaternion. Shape is (num_envs, num_bodies).
        projected_gravity_b: Output unit-vector projection. Shape is (num_envs, num_bodies).
    """
    i, j = wp.tid()
    projected_gravity_b[i, j] = wp.quat_rotate_inv(quat[i, j], wp.normalize(gravity_w[i]))


"""
Root-level write kernels (1D — used by RigidObject + Articulation).
"""


@wp.kernel
def set_root_link_pose_to_sim_index(
    data: wp.array(dtype=wp.transformf),
    env_ids: wp.array(dtype=Any),
    root_link_pose_w: wp.array(dtype=wp.transformf),
):
    """Write root link pose data to simulation buffers.

    This kernel writes root link poses from the input array to the output buffer.

    Args:
        data: Input array of root link poses. Shape is (num_selected_envs,).
        env_ids: Input array of environment indices to write to. Shape is (num_selected_envs,).
        root_link_pose_w: Output array where root link poses are written. Shape is (num_envs,).
    """
    i = wp.tid()
    env_id = wp.int32(env_ids[i])
    root_link_pose_w[env_id] = data[i]


@wp.kernel
def set_root_link_pose_to_sim_mask(
    data: wp.array(dtype=wp.transformf),
    env_mask: wp.array(dtype=wp.bool),
    root_link_pose_w: wp.array(dtype=wp.transformf),
):
    """Write root link pose data to simulation buffers.

    This kernel writes root link poses from the input array to the output buffer.

    Args:
        data: Input array of root link poses. Shape is (num_instances,).
        env_mask: Input array of environment mask. Shape is (num_instances,).
        root_link_pose_w: Output array where root link poses are written. Shape is (num_envs,).
    """
    i = wp.tid()
    if env_mask[i]:
        root_link_pose_w[i] = data[i]


@wp.kernel
def set_root_com_pose_to_sim_index(
    data: wp.array(dtype=wp.transformf),
    body_com_pos_b: wp.array2d(dtype=wp.vec3f),
    env_ids: wp.array(dtype=Any),
    root_link_pose_w: wp.array(dtype=wp.transformf),
):
    """Write root COM pose data to simulation buffers.

    Convert the input COM poses to authoritative root link poses. Derived COM
    caches are invalidated by the caller and recomputed on read.

    Args:
        data: Input array of root COM poses. Shape is (num_selected_envs,).
        body_com_pos_b: Input array of body COM positions in body frame. Shape is
            (num_envs, num_bodies). Only the first body (index 0) is used for the root.
        env_ids: Input array of environment indices to write to. Shape is (num_selected_envs,).
        root_link_pose_w: Output array where root link poses (derived from COM) are written.
            Shape is (num_envs,).
    """
    i = wp.tid()
    env_id = wp.int32(env_ids[i])
    # Get the com pose in the link frame
    root_link_pose_w[env_id] = get_com_pose_in_link_frame_func(data[i], body_com_pos_b[env_id, 0])


@wp.kernel
def set_root_com_pose_to_sim_mask(
    data: wp.array(dtype=wp.transformf),
    body_com_pos_b: wp.array2d(dtype=wp.vec3f),
    env_mask: wp.array(dtype=wp.bool),
    root_link_pose_w: wp.array(dtype=wp.transformf),
):
    """Write root COM pose data to simulation buffers.

    Convert the input COM poses to authoritative root link poses. Derived COM
    caches are invalidated by the caller and recomputed on read.

    Args:
        data: Input array of root COM poses. Shape is (num_instances,).
        body_com_pos_b: Input array of body COM positions in body frame. Shape is
            (num_envs, num_bodies). Only the first body (index 0) is used for the root.
        env_mask: Input array of environment mask. Shape is (num_instances,).
        root_link_pose_w: Output array where root link poses (derived from COM) are written.
            Shape is (num_envs,).
    """
    i = wp.tid()
    if env_mask[i]:
        # Get the com pose in the link frame
        root_link_pose_w[i] = get_com_pose_in_link_frame_func(data[i], body_com_pos_b[i, 0])


@wp.kernel
def set_root_com_velocity_to_sim_index(
    data: wp.array(dtype=wp.spatial_vectorf),
    env_ids: wp.array(dtype=Any),
    num_bodies: wp.int32,
    root_com_velocity_w: wp.array(dtype=wp.spatial_vectorf),
    body_acc_w: wp.array2d(dtype=wp.spatial_vectorf),
):
    """Write root COM velocity data to simulation buffers.

    This kernel writes root COM velocities from the input array to the output buffers
    and zeros out the body acceleration buffer to prevent reporting stale values.

    Args:
        data: Input array of root COM spatial velocities. Shape is (num_selected_envs,).
        env_ids: Input array of environment indices to write to. Shape is (num_selected_envs,).
        num_bodies: Input scalar number of bodies per environment.
        root_com_velocity_w: Output array where root COM velocities are written. Shape is (num_envs,).
        body_acc_w: Output array where body accelerations are zeroed. Shape is
            (num_envs, num_bodies).
    """
    i = wp.tid()
    env_id = wp.int32(env_ids[i])
    root_com_velocity_w[env_id] = data[i]
    # Make the acceleration zero to prevent reporting old values
    for j in range(num_bodies):
        body_acc_w[env_id, j] = wp.spatial_vectorf(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)


@wp.kernel
def set_root_com_velocity_to_sim_mask(
    data: wp.array(dtype=wp.spatial_vectorf),
    env_mask: wp.array(dtype=wp.bool),
    num_bodies: wp.int32,
    root_com_velocity_w: wp.array(dtype=wp.spatial_vectorf),
    body_acc_w: wp.array2d(dtype=wp.spatial_vectorf),
):
    """Write root COM velocity data to simulation buffers.

    This kernel writes root COM velocities from the input array to the output buffers
    and zeros out the body acceleration buffer to prevent reporting stale values.

    Args:
        data: Input array of root COM spatial velocities. Shape is (num_instances,).
        env_mask: Input array of environment mask. Shape is (num_instances,).
        num_bodies: Input scalar number of bodies per environment.
        root_com_velocity_w: Output array where root COM velocities are written. Shape is (num_envs,).
        body_acc_w: Output array where body accelerations are zeroed. Shape is
            (num_envs, num_bodies).
    """
    i = wp.tid()
    if env_mask[i]:
        root_com_velocity_w[i] = data[i]
        # Make the acceleration zero to prevent reporting old values
        for j in range(num_bodies):
            body_acc_w[i, j] = wp.spatial_vectorf(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)


@wp.kernel
def set_root_link_velocity_to_sim_index(
    data: wp.array(dtype=wp.spatial_vectorf),
    body_com_pos_b: wp.array2d(dtype=wp.vec3f),
    link_pose_w: wp.array(dtype=wp.transformf),
    env_ids: wp.array(dtype=Any),
    num_bodies: wp.int32,
    root_com_velocity_w: wp.array(dtype=wp.spatial_vectorf),
    body_acc_w: wp.array2d(dtype=wp.spatial_vectorf),
):
    """Write root link velocity data to simulation buffers.

    Convert input link velocities to authoritative COM velocities and clear
    the body acceleration buffer.

    Args:
        data: Input array of root link spatial velocities. Shape is (num_selected_envs,).
        body_com_pos_b: Input array of body COM positions in body frame. Shape is
            (num_envs, num_bodies). Only the first body (index 0) is used for the root.
        link_pose_w: Input array of root link poses in world frame. Shape is (num_envs,).
        env_ids: Input array of environment indices to write to. Shape is (num_selected_envs,).
        num_bodies: Input scalar number of bodies per environment.
        root_com_velocity_w: Output array where root COM velocities (derived from link)
            are written. Shape is (num_envs,).
        body_acc_w: Output array where body accelerations are zeroed.
            Shape is (num_envs, num_bodies).
    """
    i = wp.tid()
    env_id = wp.int32(env_ids[i])
    # Get the link velocity in the com frame
    root_com_velocity_w[env_id] = get_link_velocity_in_com_frame_func(
        data[i], link_pose_w[env_id], body_com_pos_b[env_id, 0]
    )
    # Make the acceleration zero to prevent reporting old values
    for j in range(num_bodies):
        body_acc_w[env_id, j] = wp.spatial_vectorf(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)


@wp.kernel
def set_root_link_velocity_to_sim_mask(
    data: wp.array(dtype=wp.spatial_vectorf),
    body_com_pos_b: wp.array2d(dtype=wp.vec3f),
    link_pose_w: wp.array(dtype=wp.transformf),
    env_mask: wp.array(dtype=wp.bool),
    num_bodies: wp.int32,
    root_com_velocity_w: wp.array(dtype=wp.spatial_vectorf),
    body_acc_w: wp.array2d(dtype=wp.spatial_vectorf),
):
    """Write root link velocity data to simulation buffers.

    Convert input link velocities to authoritative COM velocities and clear
    the body acceleration buffer.

    Args:
        data: Input array of root link spatial velocities. Shape is (num_instances,).
        body_com_pos_b: Input array of body COM positions in body frame. Shape is
            (num_envs, num_bodies). Only the first body (index 0) is used for the root.
        link_pose_w: Input array of root link poses in world frame. Shape is (num_envs,).
        env_mask: Input array of environment mask. Shape is (num_instances,).
        num_bodies: Input scalar number of bodies per environment.
        root_com_velocity_w: Output array where root COM velocities (derived from link)
            are written. Shape is (num_envs,).
        body_acc_w: Output array where body accelerations are zeroed.
            Shape is (num_envs, num_bodies).
    """
    i = wp.tid()
    if env_mask[i]:
        # Get the link velocity in the com frame
        root_com_velocity_w[i] = get_link_velocity_in_com_frame_func(data[i], link_pose_w[i], body_com_pos_b[i, 0])
        # Make the acceleration zero to prevent reporting old values
        for j in range(num_bodies):
            body_acc_w[i, j] = wp.spatial_vectorf(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)


set_root_link_pose_to_sim_index_kernel = IndexKernelDispatcher(set_root_link_pose_to_sim_index, ("env_ids",)).select
set_root_com_pose_to_sim_index_kernel = IndexKernelDispatcher(set_root_com_pose_to_sim_index, ("env_ids",)).select
set_root_com_velocity_to_sim_index_kernel = IndexKernelDispatcher(
    set_root_com_velocity_to_sim_index, ("env_ids",)
).select
set_root_link_velocity_to_sim_index_kernel = IndexKernelDispatcher(
    set_root_link_velocity_to_sim_index, ("env_ids",)
).select


@wp.kernel(enable_backward=False)
def flag_mask_from_ids(ids: wp.array(dtype=Any), mask: wp.array(dtype=wp.bool)):
    """Set the mask entries selected by ids. The mask's consumer clears them again.

    Args:
        ids: Input array of indices to flag. Shape is (num_selected,).
        mask: Output mask. Shape is (num_total,).
    """
    mask[wp.int32(ids[wp.tid()])] = True


flag_mask_from_ids_kernel = IndexKernelDispatcher(flag_mask_from_ids, ("ids",)).select


def mask_from_ids(
    ids: wp.array | torch.Tensor, all_ids: wp.array, all_mask: wp.array, scratch_mask: wp.array
) -> wp.array:
    """Return the mask selecting ids.

    Args:
        ids: Resolved indices to select.
        all_ids: The asset's array of every index; selecting it returns all_mask without a launch.
        all_mask: All-true mask returned for all_ids.
        scratch_mask: Cleared mask that ids are flagged into. Its consumer clears it again.

    Returns:
        all_mask, or scratch_mask with the ids set.
    """
    if ids is all_ids:
        return all_mask
    wp.launch(
        flag_mask_from_ids_kernel(ids),
        dim=ids.shape[0],
        inputs=[ids],
        outputs=[scratch_mask],
        device=scratch_mask.device,
    )
    return scratch_mask


"""
Body-level write kernels (2D — used by RigidObjectCollection).
"""


@wp.kernel
def set_body_link_pose_to_sim(
    data: wp.array2d(dtype=wp.transformf),
    env_ids: wp.array(dtype=Any),
    body_ids: wp.array(dtype=Any),
    full_data: bool,
    body_link_pose_w: wp.array2d(dtype=wp.transformf),
):
    """Write body link pose data to simulation buffers.

    This kernel writes body link poses from the input array to the output buffer,
    for each body in each environment.

    Args:
        data: Input array of body link poses. Shape is (num_envs, num_bodies) or
            (num_selected_envs, num_selected_bodies) depending on full_data.
        env_ids: Input array of environment indices to write to. Shape is (num_selected_envs,).
        body_ids: Input array of body indices to write to. Shape is (num_selected_bodies,).
        full_data: Whether input data is indexed by full environment/body IDs rather than selection offsets.
        body_link_pose_w: Output array where body link poses are written.
            Shape is (num_envs, num_bodies).
    """
    i, j = wp.tid()
    env_id = wp.int32(env_ids[i])
    body_id = wp.int32(body_ids[j])
    if full_data:
        body_link_pose_w[env_id, body_id] = data[env_id, body_id]
    else:
        body_link_pose_w[env_id, body_id] = data[i, j]


@wp.kernel
def set_body_com_pose_to_sim(
    data: wp.array2d(dtype=wp.transformf),
    body_com_pos_b: wp.array2d(dtype=wp.vec3f),
    env_ids: wp.array(dtype=Any),
    body_ids: wp.array(dtype=Any),
    full_data: bool,
    body_link_pose_w: wp.array2d(dtype=wp.transformf),
):
    """Write body COM pose data to simulation buffers.

    Convert selected COM poses to authoritative body link poses. Derived COM
    caches are invalidated by the caller and recomputed on read.

    Args:
        data: Input array of body COM poses. Shape is (num_envs, num_bodies) or
            (num_selected_envs, num_selected_bodies) depending on full_data.
        body_com_pos_b: Input array of body COM positions in body frame. Shape is
            (num_envs, num_bodies).
        env_ids: Input array of environment indices to write to. Shape is (num_selected_envs,).
        body_ids: Input array of body indices to write to. Shape is (num_selected_bodies,).
        full_data: Whether input data is indexed by full environment/body IDs rather than selection offsets.
        body_link_pose_w: Output array where body link poses (derived from COM) are written.
            Shape is (num_envs, num_bodies).
    """
    i, j = wp.tid()
    env_id = wp.int32(env_ids[i])
    body_id = wp.int32(body_ids[j])
    if full_data:
        value = data[env_id, body_id]
    else:
        value = data[i, j]
    # Get the link pose from com pose
    body_link_pose_w[env_id, body_id] = get_com_pose_in_link_frame_func(value, body_com_pos_b[env_id, body_id])


@wp.kernel
def set_body_com_velocity_to_sim(
    data: wp.array2d(dtype=wp.spatial_vectorf),
    env_ids: wp.array(dtype=Any),
    body_ids: wp.array(dtype=Any),
    full_data: bool,
    body_com_velocity_w: wp.array2d(dtype=wp.spatial_vectorf),
    body_acc_w: wp.array2d(dtype=wp.spatial_vectorf),
):
    """Write body COM velocity data to simulation buffers.

    This kernel writes body COM velocities from the input array to the output buffer
    and zeros out the body acceleration buffer, for each body in each environment.

    Args:
        data: Input array of body COM spatial velocities. Shape is (num_envs, num_bodies) or
            (num_selected_envs, num_selected_bodies) depending on full_data.
        env_ids: Input array of environment indices to write to. Shape is (num_selected_envs,).
        body_ids: Input array of body indices to write to. Shape is (num_selected_bodies,).
        full_data: Whether input data is indexed by full environment/body IDs rather than selection offsets.
        body_com_velocity_w: Output array where body COM velocities are written.
            Shape is (num_envs, num_bodies).
        body_acc_w: Output array where body accelerations are zeroed.
            Shape is (num_envs, num_bodies).
    """
    i, j = wp.tid()
    env_id = wp.int32(env_ids[i])
    body_id = wp.int32(body_ids[j])
    if full_data:
        body_com_velocity_w[env_id, body_id] = data[env_id, body_id]
    else:
        body_com_velocity_w[env_id, body_id] = data[i, j]
    # Make the acceleration zero to prevent reporting old values
    body_acc_w[env_id, body_id] = wp.spatial_vectorf(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)


@wp.kernel
def set_body_link_velocity_to_sim(
    data: wp.array2d(dtype=wp.spatial_vectorf),
    body_com_pos_b: wp.array2d(dtype=wp.vec3f),
    body_link_pose_w: wp.array2d(dtype=wp.transformf),
    env_ids: wp.array(dtype=Any),
    body_ids: wp.array(dtype=Any),
    full_data: bool,
    body_com_velocity_w: wp.array2d(dtype=wp.spatial_vectorf),
    body_acc_w: wp.array2d(dtype=wp.spatial_vectorf),
):
    """Write body link velocity data to simulation buffers.

    Convert selected link velocities to authoritative COM velocities and clear
    their acceleration history.

    Args:
        data: Input array of body link spatial velocities. Shape is (num_envs, num_bodies)
            or (num_selected_envs, num_selected_bodies) depending on full_data.
        body_com_pos_b: Input array of body COM positions in body frame. Shape is
            (num_envs, num_bodies).
        body_link_pose_w: Input array of body link poses in world frame. Shape is
            (num_envs, num_bodies).
        env_ids: Input array of environment indices to write to. Shape is (num_selected_envs,).
        body_ids: Input array of body indices to write to. Shape is (num_selected_bodies,).
        full_data: Whether input data is indexed by full environment/body IDs rather than selection offsets.
        body_com_velocity_w: Output array where body COM velocities (derived from link)
            are written. Shape is (num_envs, num_bodies).
        body_acc_w: Output array where body accelerations are zeroed.
            Shape is (num_envs, num_bodies).
    """
    i, j = wp.tid()
    env_id = wp.int32(env_ids[i])
    body_id = wp.int32(body_ids[j])
    if full_data:
        value = data[env_id, body_id]
    else:
        value = data[i, j]
    # Get the link velocity in the com frame
    body_com_velocity_w[env_id, body_id] = get_link_velocity_in_com_frame_func(
        value,
        body_link_pose_w[env_id, body_id],
        body_com_pos_b[env_id, body_id],
    )
    # Make the acceleration zero to prevent reporting old values
    body_acc_w[env_id, body_id] = wp.spatial_vectorf(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)


@wp.kernel
def set_body_link_pose_to_sim_mask(
    data: wp.array2d(dtype=wp.transformf),
    env_mask: wp.array(dtype=wp.bool),
    body_mask: wp.array(dtype=wp.bool),
    body_link_pose_w: wp.array2d(dtype=wp.transformf),
):
    """Write masked body link pose data to simulation buffers.

    Args:
        data: Input array of body link poses. Shape is (num_envs, num_bodies).
        env_mask: Environments to write. Shape is (num_envs,).
        body_mask: Bodies to write. Shape is (num_bodies,).
        body_link_pose_w: Output array where body link poses are written. Shape is (num_envs, num_bodies).
    """
    env_id, body_id = wp.tid()
    if not env_mask[env_id] or not body_mask[body_id]:
        return
    body_link_pose_w[env_id, body_id] = data[env_id, body_id]


@wp.kernel
def set_body_com_pose_to_sim_mask(
    data: wp.array2d(dtype=wp.transformf),
    body_com_pos_b: wp.array2d(dtype=wp.vec3f),
    env_mask: wp.array(dtype=wp.bool),
    body_mask: wp.array(dtype=wp.bool),
    body_link_pose_w: wp.array2d(dtype=wp.transformf),
):
    """Write masked body COM pose data to simulation buffers as link poses.

    Args:
        data: Input array of body COM poses. Shape is (num_envs, num_bodies).
        body_com_pos_b: Input array of body COM positions in body frame. Shape is (num_envs, num_bodies).
        env_mask: Environments to write. Shape is (num_envs,).
        body_mask: Bodies to write. Shape is (num_bodies,).
        body_link_pose_w: Output array where body link poses (derived from COM) are written.
            Shape is (num_envs, num_bodies).
    """
    env_id, body_id = wp.tid()
    if not env_mask[env_id] or not body_mask[body_id]:
        return
    body_link_pose_w[env_id, body_id] = get_com_pose_in_link_frame_func(
        data[env_id, body_id], body_com_pos_b[env_id, body_id]
    )


@wp.kernel
def set_body_com_velocity_to_sim_mask(
    data: wp.array2d(dtype=wp.spatial_vectorf),
    env_mask: wp.array(dtype=wp.bool),
    body_mask: wp.array(dtype=wp.bool),
    body_com_velocity_w: wp.array2d(dtype=wp.spatial_vectorf),
    body_acc_w: wp.array2d(dtype=wp.spatial_vectorf),
):
    """Write masked body COM velocity data to simulation buffers and zero the body accelerations.

    Args:
        data: Input array of body COM spatial velocities. Shape is (num_envs, num_bodies).
        env_mask: Environments to write. Shape is (num_envs,).
        body_mask: Bodies to write. Shape is (num_bodies,).
        body_com_velocity_w: Output array where body COM velocities are written. Shape is (num_envs, num_bodies).
        body_acc_w: Output array where body accelerations are zeroed. Shape is (num_envs, num_bodies).
    """
    env_id, body_id = wp.tid()
    if not env_mask[env_id] or not body_mask[body_id]:
        return
    body_com_velocity_w[env_id, body_id] = data[env_id, body_id]
    body_acc_w[env_id, body_id] = wp.spatial_vectorf(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)


@wp.kernel
def set_body_link_velocity_to_sim_mask(
    data: wp.array2d(dtype=wp.spatial_vectorf),
    body_com_pos_b: wp.array2d(dtype=wp.vec3f),
    body_link_pose_w: wp.array2d(dtype=wp.transformf),
    env_mask: wp.array(dtype=wp.bool),
    body_mask: wp.array(dtype=wp.bool),
    body_com_velocity_w: wp.array2d(dtype=wp.spatial_vectorf),
    body_acc_w: wp.array2d(dtype=wp.spatial_vectorf),
):
    """Write masked body link velocity data to simulation buffers as COM velocities and zero the accelerations.

    Args:
        data: Input array of body link spatial velocities. Shape is (num_envs, num_bodies).
        body_com_pos_b: Input array of body COM positions in body frame. Shape is (num_envs, num_bodies).
        body_link_pose_w: Input array of body link poses in world frame. Shape is (num_envs, num_bodies).
        env_mask: Environments to write. Shape is (num_envs,).
        body_mask: Bodies to write. Shape is (num_bodies,).
        body_com_velocity_w: Output array where body COM velocities (derived from link) are written.
            Shape is (num_envs, num_bodies).
        body_acc_w: Output array where body accelerations are zeroed. Shape is (num_envs, num_bodies).
    """
    env_id, body_id = wp.tid()
    if not env_mask[env_id] or not body_mask[body_id]:
        return
    body_com_velocity_w[env_id, body_id] = get_link_velocity_in_com_frame_func(
        data[env_id, body_id], body_link_pose_w[env_id, body_id], body_com_pos_b[env_id, body_id]
    )
    body_acc_w[env_id, body_id] = wp.spatial_vectorf(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)


set_body_link_pose_to_sim_kernel = IndexKernelDispatcher(set_body_link_pose_to_sim, ("env_ids", "body_ids")).select
set_body_com_pose_to_sim_kernel = IndexKernelDispatcher(set_body_com_pose_to_sim, ("env_ids", "body_ids")).select
set_body_com_velocity_to_sim_kernel = IndexKernelDispatcher(
    set_body_com_velocity_to_sim, ("env_ids", "body_ids")
).select
set_body_link_velocity_to_sim_kernel = IndexKernelDispatcher(
    set_body_link_velocity_to_sim, ("env_ids", "body_ids")
).select


"""
Generic buffer-writing kernels (used by Articulation + RigidObject + RigidObjectCollection).
"""


@wp.func
def _update_body_inertial_properties_inverse(
    env_id: int,
    body_id: int,
    body_mass: wp.array2d(dtype=wp.float32),
    body_inertia: wp.array3d(dtype=wp.float32),
    update_inv_mass: bool,
    body_inv_mass: wp.array2d(dtype=wp.float32),
    body_inv_inertia: wp.array2d(dtype=wp.mat33f),
):
    """Update inverse inertial properties for one resolved backend body."""
    mass = body_mass[env_id, body_id]
    if mass > 0.0:
        if update_inv_mass:
            body_inv_mass[env_id, body_id] = 1.0 / mass
        inertia = wp.mat33f(
            body_inertia[env_id, body_id, 0],
            body_inertia[env_id, body_id, 1],
            body_inertia[env_id, body_id, 2],
            body_inertia[env_id, body_id, 3],
            body_inertia[env_id, body_id, 4],
            body_inertia[env_id, body_id, 5],
            body_inertia[env_id, body_id, 6],
            body_inertia[env_id, body_id, 7],
            body_inertia[env_id, body_id, 8],
        )
        body_inv_inertia[env_id, body_id] = wp.inverse(inertia)
    else:
        if update_inv_mass:
            body_inv_mass[env_id, body_id] = 0.0
        body_inv_inertia[env_id, body_id] = wp.mat33f(0.0)


@wp.kernel
def write_body_mass_and_inverse_index(
    masses: wp.array2d(dtype=wp.float32),
    env_ids: wp.array(dtype=Any),
    body_ids: wp.array(dtype=Any),
    body_user_to_backend: wp.array(dtype=wp.int32),
    has_body_ordering: bool,
    body_inertia_backend: wp.array3d(dtype=wp.float32),
    body_mass_user: wp.array2d(dtype=wp.float32),
    body_mass_backend: wp.array2d(dtype=wp.float32),
    body_inv_mass: wp.array2d(dtype=wp.float32),
    body_inv_inertia: wp.array2d(dtype=wp.mat33f),
):
    """Write selected body masses and update Newton inverse inertial properties.

    Args:
        masses: Selected body masses. Shape is (num_selected_envs, num_selected_bodies).
        env_ids: Selected environment indices. Shape is (num_selected_envs,).
        body_ids: Selected public body indices. Shape is (num_selected_bodies,).
        body_user_to_backend: Public-to-backend body index map. Shape is (num_bodies,).
        has_body_ordering: Whether to apply the public-to-backend body index map.
        body_inertia_backend: Backend-order body inertias. Shape is (num_envs, num_bodies, 9).
        body_mass_user: Public-order body masses. Shape is (num_envs, num_bodies).
        body_mass_backend: Backend-order body masses. Shape is (num_envs, num_bodies).
        body_inv_mass: Backend-order inverse body masses. Shape is (num_envs, num_bodies).
        body_inv_inertia: Backend-order inverse body inertias. Shape is (num_envs, num_bodies).
    """
    i, j = wp.tid()
    env_id = wp.int32(env_ids[i])
    user_body_id = wp.int32(body_ids[j])
    backend_body_id = user_body_id
    if has_body_ordering:
        backend_body_id = body_user_to_backend[user_body_id]
    mass = masses[i, j]
    body_mass_user[env_id, user_body_id] = mass
    if has_body_ordering:
        body_mass_backend[env_id, backend_body_id] = mass
    _update_body_inertial_properties_inverse(
        env_id, backend_body_id, body_mass_backend, body_inertia_backend, True, body_inv_mass, body_inv_inertia
    )


@wp.kernel
def write_body_mass_and_inverse_mask(
    masses: wp.array2d(dtype=wp.float32),
    env_mask: wp.array(dtype=wp.bool),
    body_mask: wp.array(dtype=wp.bool),
    body_user_to_backend: wp.array(dtype=wp.int32),
    has_body_ordering: bool,
    body_inertia_backend: wp.array3d(dtype=wp.float32),
    body_mass_user: wp.array2d(dtype=wp.float32),
    body_mass_backend: wp.array2d(dtype=wp.float32),
    body_inv_mass: wp.array2d(dtype=wp.float32),
    body_inv_inertia: wp.array2d(dtype=wp.mat33f),
):
    """Write masked body masses and update Newton inverse inertial properties.

    Args:
        masses: Full public-order body masses. Shape is (num_envs, num_bodies).
        env_mask: Selected environment mask. Shape is (num_envs,).
        body_mask: Selected public body mask. Shape is (num_bodies,).
        body_user_to_backend: Public-to-backend body index map. Shape is (num_bodies,).
        has_body_ordering: Whether to apply the public-to-backend body index map.
        body_inertia_backend: Backend-order body inertias. Shape is (num_envs, num_bodies, 9).
        body_mass_user: Public-order body masses. Shape is (num_envs, num_bodies).
        body_mass_backend: Backend-order body masses. Shape is (num_envs, num_bodies).
        body_inv_mass: Backend-order inverse body masses. Shape is (num_envs, num_bodies).
        body_inv_inertia: Backend-order inverse body inertias. Shape is (num_envs, num_bodies).
    """
    env_id, user_body_id = wp.tid()
    if not env_mask[env_id] or not body_mask[user_body_id]:
        return
    backend_body_id = user_body_id
    if has_body_ordering:
        backend_body_id = body_user_to_backend[user_body_id]
    mass = masses[env_id, user_body_id]
    body_mass_user[env_id, user_body_id] = mass
    if has_body_ordering:
        body_mass_backend[env_id, backend_body_id] = mass
    _update_body_inertial_properties_inverse(
        env_id, backend_body_id, body_mass_backend, body_inertia_backend, True, body_inv_mass, body_inv_inertia
    )


@wp.kernel
def write_body_inertia_and_inverse_index(
    inertias: wp.array3d(dtype=wp.float32),
    env_ids: wp.array(dtype=Any),
    body_ids: wp.array(dtype=Any),
    body_user_to_backend: wp.array(dtype=wp.int32),
    has_body_ordering: bool,
    body_mass_backend: wp.array2d(dtype=wp.float32),
    body_inertia_user: wp.array3d(dtype=wp.float32),
    body_inertia_backend: wp.array3d(dtype=wp.float32),
    body_inv_mass: wp.array2d(dtype=wp.float32),
    body_inv_inertia: wp.array2d(dtype=wp.mat33f),
):
    """Write selected body inertias and update Newton inverse inertia."""
    i, j = wp.tid()
    env_id = wp.int32(env_ids[i])
    user_body_id = wp.int32(body_ids[j])
    backend_body_id = user_body_id
    if has_body_ordering:
        backend_body_id = body_user_to_backend[user_body_id]
    for k in range(9):
        value = inertias[i, j, k]
        body_inertia_user[env_id, user_body_id, k] = value
        if has_body_ordering:
            body_inertia_backend[env_id, backend_body_id, k] = value
    _update_body_inertial_properties_inverse(
        env_id, backend_body_id, body_mass_backend, body_inertia_backend, False, body_inv_mass, body_inv_inertia
    )


@wp.kernel
def write_body_inertia_and_inverse_mask(
    inertias: wp.array3d(dtype=wp.float32),
    env_mask: wp.array(dtype=wp.bool),
    body_mask: wp.array(dtype=wp.bool),
    body_user_to_backend: wp.array(dtype=wp.int32),
    has_body_ordering: bool,
    body_mass_backend: wp.array2d(dtype=wp.float32),
    body_inertia_user: wp.array3d(dtype=wp.float32),
    body_inertia_backend: wp.array3d(dtype=wp.float32),
    body_inv_mass: wp.array2d(dtype=wp.float32),
    body_inv_inertia: wp.array2d(dtype=wp.mat33f),
):
    """Write masked body inertias and update Newton inverse inertia."""
    env_id, user_body_id = wp.tid()
    if not env_mask[env_id] or not body_mask[user_body_id]:
        return
    backend_body_id = user_body_id
    if has_body_ordering:
        backend_body_id = body_user_to_backend[user_body_id]
    for k in range(9):
        value = inertias[env_id, user_body_id, k]
        body_inertia_user[env_id, user_body_id, k] = value
        if has_body_ordering:
            body_inertia_backend[env_id, backend_body_id, k] = value
    _update_body_inertial_properties_inverse(
        env_id, backend_body_id, body_mass_backend, body_inertia_backend, False, body_inv_mass, body_inv_inertia
    )


write_body_mass_and_inverse_index_kernel = IndexKernelDispatcher(
    write_body_mass_and_inverse_index, ("env_ids", "body_ids")
).select
write_body_inertia_and_inverse_index_kernel = IndexKernelDispatcher(
    write_body_inertia_and_inverse_index, ("env_ids", "body_ids")
).select


@wp.kernel
def make_dummy_body_com_pose_b(
    body_com_pos_b: wp.array2d(dtype=wp.vec3f),
    body_com_pose_b: wp.array2d(dtype=wp.transformf),
):
    """Make a body COM pose from position by appending an identity quaternion.

    Needed by the ``body_com_pose_b`` property to match the base API that returns
    ``wp.transformf`` (pos + quat).

    Args:
        body_com_pos_b: Input array of body COM positions in body frame. Shape is (num_envs, num_bodies).
        body_com_pose_b: Output array where body COM poses are written. Shape is (num_envs, num_bodies).
    """
    i, j = wp.tid()
    body_com_pose_b[i, j] = wp.transformf(body_com_pos_b[i, j], wp.quatf(0.0, 0.0, 0.0, 1.0))


@cache
def _make_restart_body_velocity(per_body: bool) -> wp.Kernel:
    """Collections select one articulation per body. Robots share one articulation across links."""

    @wp.kernel(module="unique", enable_backward=False)
    def restart(
        mask: wp.array(dtype=wp.bool),
        articulation_ids: wp.array2d(dtype=wp.int32),
        velocity: wp.array2d(dtype=wp.spatial_vectorf),
        previous: wp.array2d(dtype=wp.spatial_vectorf),
    ):
        env, body = wp.tid()
        if mask[articulation_ids[env, body if wp.static(per_body) else 0]]:
            previous[env, body] = velocity[env, body]

    return restart


def bind_body_acceleration(asset: Articulation | RigidObject | RigidObjectCollection) -> None:
    """Restart the asset's finite difference at the written world COM velocity [m/s, rad/s] after FK."""
    manager = asset._backend_manager
    ids = asset.root_view.articulation_ids
    velocity = asset.data._sim_bind_body_com_vel_w
    command = wp.launch(
        _make_restart_body_velocity(ids.shape[1] > 1),
        dim=velocity.shape,
        inputs=[manager.backend.fk_mask, ids, velocity],
        outputs=[asset.data._previous_body_com_vel],
        device=asset.device,
        record_cmd=True,
    )
    manager.register_post_fk_callback(command.launch, owner=asset)


@wp.kernel
def derive_body_acceleration_from_body_com_velocities(
    body_com_vel: wp.array2d(dtype=wp.spatial_vectorf),
    dt: wp.float32,
    prev_body_com_vel: wp.array2d(dtype=wp.spatial_vectorf),
    body_acc: wp.array2d(dtype=wp.spatial_vectorf),
):
    """Derive body acceleration from body COM velocities.

    This kernel derives body acceleration from body COM velocities using finite differencing.

    Args:
        body_com_vel: Input array of body COM velocities. Shape is (num_envs, num_bodies).
        dt: Input time step (scalar) used for finite differencing.
        prev_body_com_vel: Input/output array of previous body COM velocities. Shape is (num_envs, num_bodies).
        body_acc: Output array where body accelerations are written. Shape is (num_envs, num_bodies).
    """
    i, j = wp.tid()
    # Compute the acceleration
    body_acc[i, j] = (body_com_vel[i, j] - prev_body_com_vel[i, j]) / dt
    # Update the previous body COM velocity
    prev_body_com_vel[i, j] = body_com_vel[i, j]


def wrench_composers(asset: Articulation | RigidObject | RigidObjectCollection) -> tuple[WrenchComposer, ...]:
    """Create instantaneous and permanent writers sharing the backend's graph lifecycle."""
    backend = asset._backend_manager.backend
    return tuple(
        WrenchComposer(
            asset,
            supports_world_at_com=True,
            on_first_use=backend.invalidate_graph,
            on_first_local_use=backend.activate_local_wrenches,
        )
        for _ in range(2)
    )


@cache
def _make_write_body_wrenches(rotate: bool, separate: bool, positional: bool):
    """Specialize the scatter for the input frame and the solver's substep policy."""

    @wp.kernel(module="unique", enable_backward=False)
    def write(
        forces: wp.array2d(dtype=wp.vec3f),
        torques: wp.array2d(dtype=wp.vec3f),
        poses: wp.array2d(dtype=wp.transformf),
        point_forces: wp.array2d(dtype=wp.vec3f),
        com: wp.array2d(dtype=wp.vec3f),
        local_forces: wp.array2d(dtype=wp.vec3f),
        local_torques: wp.array2d(dtype=wp.vec3f),
        body_ids: wp.array(dtype=wp.int32),
        world: wp.array2d(dtype=wp.spatial_vectorf),
        local: wp.array2d(dtype=wp.spatial_vectorf),
    ):
        env, body = wp.tid()
        index = body_ids[body]
        force, torque = forces[env, body], torques[env, body]
        if wp.static(positional):
            total, moment = world_wrench_at_com(force, torque, point_forces[env, body], com[env, body])
            wrench = wp.spatial_vector(total, moment)
        else:
            wrench = wp.spatial_vector(force, torque)
        if wp.static(rotate):
            rotation = wp.transform_get_rotation(poses[env, body])
            wrench = wrench + pack_body_wrench_to_world(local_forces[env, body], local_torques[env, body], rotation)
        elif wp.static(separate):
            local[env, index] = wp.spatial_vector(local_forces[env, body], local_torques[env, body])
        world[env, index] = wrench

    return write


def write_body_wrenches(asset: Articulation | RigidObject | RigidObjectCollection, body_ids: wp.array) -> None:
    """Combine a Newton asset's pending wrenches in public order, then scatter once to solver order."""
    instant, permanent = asset.instantaneous_wrench_composer, asset.permanent_wrench_composer
    if instant.pending:
        instant.add_raw_buffers_from(permanent)
        composer = instant
    elif permanent.pending:
        composer = permanent
    else:
        return

    local_state = asset._backend_manager.backend.local_wrenches
    local = None
    if local_state is not None:
        view = asset.root_view.get_attribute("body_f", local_state)
        local = view[:, 0] if view.shape[1] == 1 else view[:, :, 0]
    rotate = local is None and composer.has_local_wrench
    positional = composer.has_global_positions
    wp.launch(
        _make_write_body_wrenches(rotate, local is not None, positional),
        dim=(asset.num_instances, asset.num_bodies),
        device=asset.device,
        inputs=[
            composer.global_force_at_com_w,
            composer.global_torque_w,
            asset.data.body_link_pose_w if rotate else None,
            composer.global_force_w,
            asset.data.body_com_pos_w if positional else None,
            composer.local_force_b,
            composer.local_torque_b,
            body_ids,
        ],
        outputs=[asset.data._sim_bind_body_external_wrench, local],
    )
    if instant.pending:
        instant.reset()


def com_positions(coms: float | torch.Tensor | wp.array) -> float | torch.Tensor | wp.array:
    """Return center of mass positions, dropping the orientation when poses are given.

    Newton models a body's center of mass as a position, while the asset API also accepts poses
    (position and quaternion (x, y, z, w)) like the other backends. The orientation is ignored.

    Args:
        coms: Center of mass positions [m] with a trailing dimension of 3 (or dtype ``wp.vec3f``), or poses with a
            trailing dimension of 7 (or dtype ``wp.transformf``).

    Returns:
        The center of mass positions [m]; inputs that are already positions are returned unchanged.
    """
    if isinstance(coms, wp.array) and coms.dtype == wp.transformf:
        coms = wp.to_torch(coms)
    if isinstance(coms, torch.Tensor) and coms.shape[-1] == 7:
        return coms[..., :3].contiguous()
    return coms
