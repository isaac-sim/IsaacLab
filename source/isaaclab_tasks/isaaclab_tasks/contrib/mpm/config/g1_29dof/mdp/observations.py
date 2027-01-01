# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Observation terms of the G1 environments on MPM sand."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

import isaaclab.utils.math as math_utils
from isaaclab.managers import SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv


def foot_height(
    env: ManagerBasedEnv, asset_cfg: SceneEntityCfg, offset: tuple[float, float, float] = (0.0, 0.0, -0.03539)
) -> torch.Tensor:
    """Height of a point on each foot, in the world frame.

    Args:
        env: The environment.
        asset_cfg: The robot and its foot bodies.
        offset: Position of the point in the foot body's frame [m]. The default is the middle of the sole.

    Returns:
        The heights [m], shape ``(num_envs, num_feet)``.
    """
    asset = env.scene[asset_cfg.name]
    position = asset.data.body_pos_w.torch[:, asset_cfg.body_ids]
    quat = asset.data.body_quat_w.torch[:, asset_cfg.body_ids]
    point = position + math_utils.quat_apply(quat, torch.tensor(offset, device=env.device).expand_as(position))
    return point[..., 2]


def foot_contact(env: ManagerBasedEnv, sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    """Whether each foot is in contact, as 0 or 1, shape ``(num_envs, num_feet)``."""
    sensor = env.scene.sensors[sensor_cfg.name]
    return (sensor.data.current_contact_time.torch[:, sensor_cfg.body_ids] > 0.0).float()


def foot_contact_force(
    env: ManagerBasedEnv, sensor_cfg: SceneEntityCfg, force_filter_threshold: float = 1.0
) -> torch.Tensor:
    """Contact force on each foot in the world frame, compressed with a signed logarithm.

    Args:
        env: The environment.
        sensor_cfg: The contact sensor and its foot bodies.
        force_filter_threshold: Size below which a force component is set to zero [N].

    Returns:
        The compressed forces, shape ``(num_envs, 3 * num_feet)``.
    """
    sensor = env.scene.sensors[sensor_cfg.name]
    forces = sensor.data.net_forces_w.torch[:, sensor_cfg.body_ids].clamp(-1000.0, 1000.0).flatten(1)
    forces = forces * (forces.abs() > force_filter_threshold)
    return torch.sign(forces) * torch.log1p(forces.abs())


def foot_air_time(env: ManagerBasedEnv, sensor_cfg: SceneEntityCfg, filter_time: float = 0.5) -> torch.Tensor:
    """Time each foot has been out of contact; a time above ``filter_time`` is reported as zero.

    Returns:
        The air times [s], shape ``(num_envs, num_feet)``.
    """
    air_time = env.scene.sensors[sensor_cfg.name].data.current_air_time.torch[:, sensor_cfg.body_ids]
    return torch.where(air_time > filter_time, 0.0, air_time)


def particle_material(env: ManagerBasedEnv, asset_cfg: SceneEntityCfg, name: str, log: bool = False) -> torch.Tensor:
    """A material parameter of the particles of each environment.

    Args:
        env: The environment.
        asset_cfg: The MPM object.
        name: A field of :class:`~isaaclab_newton.sim.spawners.mpm.MPMParticleMaterialCfg`.
        log: Whether to return the base-10 logarithm of the value.

    Returns:
        The values, shape ``(num_envs, 1)``, zero for the environments without particles.
    """
    particle = env.scene[asset_cfg.name]
    # the particles of an environment share one value; those held in place read as zero density
    values = particle.data.particle_material(name).torch.max(dim=1).values
    material = torch.zeros(env.num_envs, 1, device=env.device)
    material[particle.env_ids, 0] = torch.log10(values) if log else values
    return material
