# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Selection-aware observations for heterogeneous manipulation tasks."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import math as math_utils

from .utils import offset_body_pose

if TYPE_CHECKING:
    from isaaclab.assets import Articulation, RigidObject
    from isaaclab.envs import ManagerBasedRLEnv


def task_encoding(env: ManagerBasedRLEnv, task_asset_cfgs: tuple[SceneEntityCfg, ...]) -> torch.Tensor:
    """Return a one-hot identity for the selected manipulation task."""
    encoding = torch.zeros(env.num_envs, len(task_asset_cfgs), device=env.device)
    for task_id, asset_cfg in enumerate(task_asset_cfgs):
        encoding[env.scene.selection[asset_cfg.name].env_ids, task_id] = 1.0
    return encoding


def selected_joint_pos_rel(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Return relative joint positions in global environment order."""
    asset: Articulation = env.scene[asset_cfg.name]
    values = (
        asset.data.joint_pos.torch[:, asset_cfg.joint_ids] - asset.data.default_joint_pos.torch[:, asset_cfg.joint_ids]
    )
    env_ids = env.scene.selection[asset_cfg.name].env_ids
    return values.new_zeros((env.num_envs, values.shape[1])).index_copy_(0, env_ids, values)


def selected_joint_vel_rel(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Return relative joint velocities in global environment order."""
    asset: Articulation = env.scene[asset_cfg.name]
    values = (
        asset.data.joint_vel.torch[:, asset_cfg.joint_ids] - asset.data.default_joint_vel.torch[:, asset_cfg.joint_ids]
    )
    env_ids = env.scene.selection[asset_cfg.name].env_ids
    return values.new_zeros((env.num_envs, values.shape[1])).index_copy_(0, env_ids, values)


def lift_object_pose_b(
    env: ManagerBasedRLEnv,
    robot_cfg: SceneEntityCfg,
    object_cfg: SceneEntityCfg,
) -> torch.Tensor:
    """Return the lift object's pose in the OpenArm root frame."""
    robot: Articulation = env.scene[robot_cfg.name]
    object_asset: RigidObject = env.scene[object_cfg.name]
    robot_ids = env.scene.selection[robot_cfg.name].in_order_of[object_cfg.name]
    pos_b, quat_b = math_utils.subtract_frame_transforms(
        robot.data.root_pos_w.torch[robot_ids],
        robot.data.root_quat_w.torch[robot_ids],
        object_asset.data.root_pos_w.torch,
        object_asset.data.root_quat_w.torch,
    )
    pose = pos_b.new_zeros((env.num_envs, 7))
    env_ids = env.scene.selection[object_cfg.name].env_ids
    pose[env_ids, :3] = pos_b
    pose[env_ids, 3:] = quat_b
    return pose


def lift_object_position_b(
    env: ManagerBasedRLEnv,
    robot_cfg: SceneEntityCfg,
    object_cfg: SceneEntityCfg,
) -> torch.Tensor:
    """Return the lift object's position [m] in the OpenArm root frame."""
    robot: Articulation = env.scene[robot_cfg.name]
    object_asset: RigidObject = env.scene[object_cfg.name]
    robot_ids = env.scene.selection[robot_cfg.name].in_order_of[object_cfg.name]
    pos_b, _ = math_utils.subtract_frame_transforms(
        robot.data.root_pos_w.torch[robot_ids],
        robot.data.root_quat_w.torch[robot_ids],
        object_asset.data.root_pos_w.torch,
    )
    env_ids = env.scene.selection[object_cfg.name].env_ids
    return pos_b.new_zeros((env.num_envs, 3)).index_copy_(0, env_ids, pos_b)


def cabinet_drawer_state(env: ManagerBasedRLEnv, cabinet_cfg: SceneEntityCfg) -> torch.Tensor:
    """Return top-drawer position and velocity in global environment order."""
    cabinet: Articulation = env.scene[cabinet_cfg.name]
    position = cabinet.data.joint_pos.torch[:, cabinet_cfg.joint_ids]
    velocity = cabinet.data.joint_vel.torch[:, cabinet_cfg.joint_ids]
    state = torch.cat((position, velocity), dim=-1)
    env_ids = env.scene.selection[cabinet_cfg.name].env_ids
    return state.new_zeros((env.num_envs, state.shape[1])).index_copy_(0, env_ids, state)


def cabinet_ee_to_handle(
    env: ManagerBasedRLEnv,
    robot_cfg: SceneEntityCfg,
    cabinet_cfg: SceneEntityCfg,
) -> torch.Tensor:
    """Return the vector [m] from the cabinet Franka TCP to the drawer handle."""
    ee_pos_w, _ = offset_body_pose(env, robot_cfg, (0.0, 0.0, 0.1034))
    handle_pos_w, _ = offset_body_pose(env, cabinet_cfg, (0.305, 0.0, 0.01), (0.5, -0.5, -0.5, 0.5))
    cabinet_ids = env.scene.selection[cabinet_cfg.name].in_order_of[robot_cfg.name]
    offset = handle_pos_w[cabinet_ids] - ee_pos_w
    env_ids = env.scene.selection[robot_cfg.name].env_ids
    return offset.new_zeros((env.num_envs, 3)).index_copy_(0, env_ids, offset)
