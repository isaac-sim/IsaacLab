# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Selection-aware reset events for heterogeneous manipulation scenes."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from ..selection_utils import SceneEntitySelectionCfg

if TYPE_CHECKING:
    from isaaclab.assets import Articulation, RigidObject
    from isaaclab.envs import ManagerBasedEnv


def _reset_articulation(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor | slice,
    cfg: SceneEntitySelectionCfg,
    *,
    joint_offset: tuple[float, float] | None = None,
    joint_scale: tuple[float, float] | None = None,
) -> None:
    """Reset the root, joints and actuator targets for the same selected instances."""
    ids, selected_env_ids = cfg.select(env_ids)
    if ids.numel() == 0:
        return
    asset: Articulation = env.scene[cfg.name]
    asset.reset(ids)
    root_pose = asset.data.default_root_pose.torch[ids]
    root_pose[:, :3] += env.scene.env_origins[selected_env_ids]
    asset.write_root_pose_to_sim_index(root_pose=root_pose, env_ids=ids)
    asset.write_root_velocity_to_sim_index(root_velocity=asset.data.default_root_vel.torch[ids], env_ids=ids)

    joint_pos = asset.data.default_joint_pos.torch[ids]
    randomize = joint_offset is not None or joint_scale is not None
    if randomize:
        if joint_offset is not None:
            joint_pos += torch.empty_like(joint_pos).uniform_(*joint_offset)
        if joint_scale is not None:
            joint_pos *= torch.empty_like(joint_pos).uniform_(*joint_scale)
        limits = asset.data.soft_joint_pos_limits.torch[ids]
        joint_pos.clamp_(limits[..., 0], limits[..., 1])
        joint_vel = torch.zeros_like(joint_pos)
    else:
        joint_vel = asset.data.default_joint_vel.torch[ids]
    asset.write_joint_position_to_sim_index(position=joint_pos, env_ids=ids)
    asset.write_joint_velocity_to_sim_index(velocity=joint_vel, env_ids=ids)
    asset.actuators.target_command.set_position_index(value=joint_pos, env_ids=ids)
    if not randomize:
        asset.actuators.target_command.set_velocity_index(value=joint_vel, env_ids=ids)


def reset_multitask_scene(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor | slice,
    lift_robot_cfg: SceneEntitySelectionCfg,
    lift_object_cfg: SceneEntitySelectionCfg,
    cabinet_robot_cfg: SceneEntitySelectionCfg,
    cabinet_cfg: SceneEntitySelectionCfg,
    reach_robot_cfg: SceneEntitySelectionCfg,
) -> None:
    """Reset each articulation's root and joints together, then sample the lift object's pose."""
    _reset_articulation(env, env_ids, lift_robot_cfg)
    _reset_articulation(env, env_ids, cabinet_cfg)
    _reset_articulation(env, env_ids, cabinet_robot_cfg, joint_offset=(-0.1, 0.1))
    _reset_articulation(env, env_ids, reach_robot_cfg, joint_scale=(0.75, 1.25))

    lift_object: RigidObject = env.scene[lift_object_cfg.name]
    object_ids, object_env_ids = lift_object_cfg.select(env_ids)
    if object_ids.numel() == 0:
        return
    lift_object.reset(object_ids)
    object_pose = lift_object.data.default_root_pose.torch[object_ids]
    object_pose[:, :3] += env.scene.env_origins[object_env_ids]
    object_pose[:, 0] += torch.empty(len(object_ids), device=env.device).uniform_(-0.1, 0.1)
    object_pose[:, 1] += torch.empty(len(object_ids), device=env.device).uniform_(-0.25, 0.25)
    lift_object.write_root_pose_to_sim_index(root_pose=object_pose, env_ids=object_ids)
    lift_object.write_root_velocity_to_sim_index(
        root_velocity=torch.zeros(len(object_ids), 6, device=env.device), env_ids=object_ids
    )
