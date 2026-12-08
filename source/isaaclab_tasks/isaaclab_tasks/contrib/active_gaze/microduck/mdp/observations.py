# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Observations of the MicroDuck active-vision tasks."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.math import quat_apply_inverse

from .events import scene_objects, target_distance

if TYPE_CHECKING:
    from isaaclab.assets import Articulation
    from isaaclab.envs import ManagerBasedRLEnv


def head_angles(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """The selected head joints' offsets from the default pose [rad]."""
    robot: Articulation = env.scene[asset_cfg.name]
    return (robot.data.joint_pos.torch - robot.data.default_joint_pos.torch)[:, asset_cfg.joint_ids]


def time_left(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Share of the episode still to run, from 1 at its start to 0 at its time limit; shape (num_envs, 1)."""
    return 1.0 - (env.episode_length_buf.float() / env.max_episode_length)[:, None]


def retina_offset(env: ManagerBasedRLEnv, action_name: str = "gaze") -> torch.Tensor:
    """The retina's (tilt, pan) from the camera's optical axis, in field radii; shape (num_envs, 2)."""
    return env.action_manager.get_term(action_name).gaze


def target_kind(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Which kind of object to reach, as a one-hot vector over the kinds of object; shape (num_envs, kinds)."""
    objects = scene_objects(env)
    return torch.nn.functional.one_hot(objects.target, len(objects.names)).float()


def objects_in_trunk_frame(
    env: ManagerBasedRLEnv, with_motion: bool = False, robot_name: str = "robot"
) -> torch.Tensor:
    """Where the episode's objects are in the robot's root frame, the target first. Privileged.

    For every slot: the object's position [m], zero for a slot whose object is not in the episode; shape
    (num_envs, 3 * kinds). With ``with_motion``, each slot also gives the object's velocity on the floor [m/s] and
    whether it is in the episode; shape (num_envs, 6 * kinds).
    """
    robot: Articulation = env.scene[robot_name]
    objects = scene_objects(env)
    quat = robot.data.root_quat_w.torch[:, None].expand(-1, objects.positions.shape[1], -1)
    present = objects.present[..., None].float()
    offsets = quat_apply_inverse(quat, objects.positions - robot.data.root_pos_w.torch[:, None]) * present
    if not with_motion:
        return offsets.flatten(start_dim=1)
    moving = torch.zeros_like(objects.positions)
    moving[..., 0] = objects.velocity
    moving = quat_apply_inverse(quat, moving)[..., :2] * present
    return torch.cat((offsets, moving, present), dim=-1).flatten(start_dim=1)


def nearest_so_far(env: ManagerBasedRLEnv, reward_name: str = "approach") -> torch.Tensor:
    """The least distance to the target so far in the episode [m], shape (num_envs, 1): what the reward term
    :class:`~isaaclab_tasks.contrib.active_gaze.microduck.mdp.NearerThanBefore` has paid up to. Privileged."""
    distance = target_distance(env)
    # The observations are first computed before the rewards exist.
    rewards = getattr(env, "reward_manager", None)
    if rewards is None:
        return distance[:, None]
    return torch.minimum(rewards.get_term_cfg(reward_name).func.nearest, distance)[:, None]
