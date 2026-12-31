# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import numpy as np
import torch
import warp as wp

from isaaclab.utils import math as torch_utils


def upright_fingertip_quat(quat: torch.Tensor) -> torch.Tensor:
    """Keep the fingertip yaw while pointing the gripper down."""
    yaw = torch_utils.euler_xyz_from_quat(quat)[2]
    return torch_utils.quat_from_euler_xyz(torch.full_like(yaw, 3.14159), torch.zeros_like(yaw), yaw)


def fingertip_target_quat(
    quat: torch.Tensor, action: torch.Tensor, threshold: torch.Tensor, unidirectional_rot: bool
) -> torch.Tensor:
    """Apply a world-frame rotation action without changing the smoothed policy command."""
    delta = action * threshold
    if unidirectional_rot:
        # Map yaw from [-1, 1] to [0, -threshold] in the scaled displacement.
        delta[:, 2] = -0.5 * (action[:, 2] + 1.0) * threshold[:, 2]

    angle = torch.linalg.vector_norm(delta, dim=-1)
    angle = torch.where(angle > 1e-6, angle, 0.0)
    rotation = torch_utils.quat_from_angle_axis(angle, delta)
    return upright_fingertip_quat(torch_utils.quat_mul(rotation, quat))


def get_keypoint_offsets(num_keypoints, device):
    """Get uniformly-spaced keypoints along a line of unit length, centered at 0."""
    keypoint_offsets = torch.zeros((num_keypoints, 3), device=device)
    keypoint_offsets[:, -1] = torch.linspace(0.0, 1.0, num_keypoints, device=device) - 0.5
    return keypoint_offsets


def get_deriv_gains(prop_gains, rot_deriv_scale=1.0):
    """Set robot gains using critical damping."""
    deriv_gains = 2 * torch.sqrt(prop_gains)
    deriv_gains[:, 3:6] /= rot_deriv_scale
    return deriv_gains


def wrap_yaw(angle):
    """Map yaw from [0, 2*pi) to [-125, 235] degrees so the span is not interrupted by the yaw joint limit."""
    return torch.where(angle > np.deg2rad(235), angle - 2 * np.pi, angle)


def set_friction(asset, value, num_envs):
    """Update shape friction while preserving the existing restitution."""
    view = asset.root_view
    materials = wp.to_torch(view.get_material_properties())
    materials[..., 0] = value
    materials[..., 1] = value
    env_ids = wp.from_torch(torch.arange(num_envs, device="cpu", dtype=torch.int32))
    view.set_material_properties(wp.from_torch(materials.contiguous()), env_ids)


def set_body_inertias(robot):
    """Note: this is to account for the asset_options.armature parameter in IGE."""
    # Apply the offset through the asset setter (instead of the raw tensor view) so
    # ``data.body_inertia`` stays coherent and the update is ordering-safe by construction.
    inertias = robot.data.body_inertia.torch.clone()
    inertias[:, :, [0, 4, 8]] += 0.01
    robot.set_inertias_index(inertias=inertias)


def get_held_base_pos_local(task_name, fixed_asset_cfg, num_envs, device):
    """Get transform between asset default frame and geometric base frame."""
    held_base_x_offset = 0.0
    if task_name == "peg_insert":
        held_base_z_offset = 0.0
    elif task_name == "gear_mesh":
        gear_base_offset = fixed_asset_cfg.medium_gear_base_offset
        held_base_x_offset = gear_base_offset[0]
        held_base_z_offset = gear_base_offset[2]
    elif task_name == "nut_thread":
        held_base_z_offset = fixed_asset_cfg.base_height
    else:
        raise NotImplementedError("Task not implemented")

    held_base_pos_local = torch.tensor([0.0, 0.0, 0.0], device=device).repeat((num_envs, 1))
    held_base_pos_local[:, 0] = held_base_x_offset
    held_base_pos_local[:, 2] = held_base_z_offset

    return held_base_pos_local


def get_held_base_pose(held_pos, held_quat, task_name, fixed_asset_cfg, num_envs, device):
    """Get current poses for keypoint and success computation."""
    held_base_pos_local = get_held_base_pos_local(task_name, fixed_asset_cfg, num_envs, device)
    held_base_quat_local = torch.tensor([0.0, 0.0, 0.0, 1.0], device=device).unsqueeze(0).repeat(num_envs, 1)

    held_base_pos, held_base_quat = torch_utils.combine_frame_transforms(
        held_pos, held_quat, held_base_pos_local, held_base_quat_local
    )
    return held_base_pos, held_base_quat


def get_target_held_base_pose(fixed_pos, fixed_quat, task_name, fixed_asset_cfg, num_envs, device):
    """Get target poses for keypoint and success computation."""
    fixed_success_pos_local = torch.zeros((num_envs, 3), device=device)
    if task_name == "peg_insert":
        fixed_success_pos_local[:, 2] = 0.0
    elif task_name == "gear_mesh":
        gear_base_offset = fixed_asset_cfg.medium_gear_base_offset
        fixed_success_pos_local[:, 0] = gear_base_offset[0]
        fixed_success_pos_local[:, 2] = gear_base_offset[2]
    elif task_name == "nut_thread":
        head_height = fixed_asset_cfg.base_height
        shank_length = fixed_asset_cfg.height
        thread_pitch = fixed_asset_cfg.thread_pitch
        fixed_success_pos_local[:, 2] = head_height + shank_length - thread_pitch * 1.5
    else:
        raise NotImplementedError("Task not implemented")
    fixed_success_quat_local = torch.tensor([0.0, 0.0, 0.0, 1.0], device=device).unsqueeze(0).repeat(num_envs, 1)

    target_held_base_pos, target_held_base_quat = torch_utils.combine_frame_transforms(
        fixed_pos, fixed_quat, fixed_success_pos_local, fixed_success_quat_local
    )
    return target_held_base_pos, target_held_base_quat


def squashing_fn(x, a, b):
    """Compute bounded reward function."""
    return 1 / (torch.exp(a * x) + b + torch.exp(-a * x))


def collapse_obs_dict(obs_dict, obs_order):
    """Stack observations in given order."""
    obs_tensors = [obs_dict[obs_name] for obs_name in obs_order]
    obs_tensors = torch.cat(obs_tensors, dim=-1)
    return obs_tensors
