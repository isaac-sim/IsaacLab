# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Event terms of the G1 environments on MPM sand."""

from __future__ import annotations

from typing import TYPE_CHECKING

import newton
import torch
import warp as wp
from isaaclab_newton.envs import mdp as newton_mdp

import isaaclab.utils.math as math_utils
from isaaclab.managers import SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv


def randomize_mpm_material(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor | slice | None,
    asset_cfg: SceneEntityCfg,
    parameter_ranges: dict[str, tuple[float, float]],
    distribution: str = "uniform",
) -> None:
    """Randomize material parameters of an MPM object, also when its particles are a streaming pool.

    This is :func:`isaaclab_newton.envs.mdp.randomize_mpm_material`, which writes one value per environment to the
    particles. Environments that hold no sand are skipped. A streaming pool gives the sand it takes in the mass
    it has stored, so a new density is also passed to the pool.
    """
    particle = env.scene[asset_cfg.name]
    instance_ids = particle.instance_ids(env_ids)
    if instance_ids.numel() == 0:
        return
    newton_mdp.randomize_mpm_material(env, instance_ids, asset_cfg, parameter_ranges, distribution)
    if "density" not in parameter_ranges or particle.streaming_pool is None:
        return
    selected = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    selected[particle.env_ids[instance_ids]] = True
    # the particles that are held in place have no mass and read as zero density
    density = torch.zeros(env.num_envs, device=env.device)
    density[particle.env_ids] = particle.data.particle_material("density").torch.max(dim=1).values
    particle.streaming_pool.set_dynamic_particle_density(wp.from_torch(density), wp.from_torch(selected, dtype=wp.bool))


def reset_root_state_on_terrain(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor | slice,
    pose_range: dict[str, tuple[float, float]],
    velocity_range: dict[str, tuple[float, float]],
    sensor_cfg: SceneEntityCfg,
    particle_cfg: SceneEntityCfg,
    particle_depth: float,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> None:
    """Reset the root to a random pose and velocity, at its default height above the surface under it.

    The surface is the terrain, or the sand on it where the environment holds sand.

    As :class:`~isaaclab.envs.mdp.reset_root_state_uniform`, except for the height: that term adds the height of
    the environment origin, which on a slope is not the height of the terrain at the sampled position.

    Args:
        env: The environment.
        env_ids: The environments to reset.
        pose_range: Ranges of the offsets from the default root pose [m, rad], by ``x``, ``y``, ``z``, ``roll``,
            ``pitch`` and ``yaw``.
        velocity_range: Ranges of the offsets from the default root velocity [m/s, rad/s], by the same keys.
        sensor_cfg: A ray caster of the scene. The terrain is looked up in the Newton model that it casts against.
        particle_cfg: The sand.
        particle_depth: Depth of the sand over the terrain [m].
        asset_cfg: The asset to reset.
    """
    asset = env.scene[asset_cfg.name]
    default_root_pose = asset.data.default_root_pose.torch[env_ids]
    default_root_vel = asset.data.default_root_vel.torch[env_ids]
    keys = ("x", "y", "z", "roll", "pitch", "yaw")

    samples = math_utils.sample_uniform_from_ranges(pose_range, keys, default_root_pose.shape[0], device=asset.device)
    positions = default_root_pose[:, :3] + samples[:, :3]
    positions[:, :2] += env.scene.env_origins[env_ids, :2]
    # rays straight down from high above the sampled positions, against the shapes that all environments share
    ray_origins = positions.clone()
    ray_origins[:, 2] = 1.0e3
    ray_directions = torch.tensor([0.0, 0.0, -1.0], device=asset.device).repeat(ray_origins.shape[0], 1)
    hit_distance = wp.zeros(ray_origins.shape[0], dtype=float, device=env.device)
    newton.intersect_ray(
        env.scene.sensors[sensor_cfg.name].backend.model,
        ray_origins=wp.from_torch(ray_origins, dtype=wp.vec3),
        ray_directions=wp.from_torch(ray_directions, dtype=wp.vec3),
        ray_worlds=wp.full(ray_origins.shape[0], -1, dtype=wp.int32, device=env.device),
        out_dist=hit_distance,
    )
    positions[:, 2] += ray_origins[:, 2] - wp.to_torch(hit_distance)
    particle_depths = torch.zeros(env.num_envs, device=env.device)
    particle_depths[env.scene[particle_cfg.name].env_ids] = particle_depth
    positions[:, 2] += particle_depths[env_ids]
    orientations = math_utils.quat_mul(
        default_root_pose[:, 3:7], math_utils.quat_from_euler_xyz(samples[:, 3], samples[:, 4], samples[:, 5])
    )

    samples = math_utils.sample_uniform_from_ranges(
        velocity_range, keys, default_root_pose.shape[0], device=asset.device
    )
    asset.write_root_pose_to_sim_index(root_pose=torch.cat([positions, orientations], dim=-1), env_ids=env_ids)
    asset.write_root_velocity_to_sim_index(root_velocity=default_root_vel + samples, env_ids=env_ids)
