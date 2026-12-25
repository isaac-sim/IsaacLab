# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Reward terms of the G1 environments on MPM sand.

The gait terms read the feet's contact state from a contact sensor. On sand that is a
:class:`~isaaclab_newton.sensors.MultiSolverContactSensor`, which reports the force of the sand and of the
rigid ground on the feet.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

import isaaclab.utils.math as math_utils
from isaaclab.managers import ManagerTermBase, RewardTermCfg, SceneEntityCfg
from isaaclab.utils.string import resolve_matching_names_values

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def _foot_contact(env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    """Whether each foot of the sensor is in contact, shape ``(num_envs, num_feet)``."""
    return env.scene.sensors[sensor_cfg.name].data.current_contact_time.torch[:, sensor_cfg.body_ids] > 0.0


def _particle_depth(env: ManagerBasedRLEnv, particle_cfg: SceneEntityCfg, particle_depth: float) -> torch.Tensor:
    """Depth of the sand in each environment [m], zero where the environment holds no sand. Shape ``(num_envs,)``."""
    depth = torch.zeros(env.num_envs, device=env.device)
    depth[env.scene[particle_cfg.name].env_ids] = particle_depth
    return depth


def _command_is_active(env: ManagerBasedRLEnv, command_name: str, threshold: float) -> torch.Tensor:
    """Whether the commanded planar speed or yaw rate is above the threshold, shape ``(num_envs,)``."""
    command = env.command_manager.get_command(command_name)
    return (command[:, :2].norm(dim=1) > threshold) | (command[:, 2].abs() > threshold)


"""
Base.
"""


def base_height_l2(
    env: ManagerBasedRLEnv,
    target_height: float,
    sensor_cfg: SceneEntityCfg,
    particle_cfg: SceneEntityCfg,
    particle_depth: float,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Penalize the squared distance of the root from its target height above the surface it walks on.

    As :func:`isaaclab.envs.mdp.base_height_l2` with a height scanner, plus the depth of the sand where the
    environment holds sand: the scanner sees the firm ground under it.

    Args:
        env: The environment.
        target_height: Wanted height of the root above the surface [m].
        sensor_cfg: The ray caster that scans the firm ground under the robot.
        particle_cfg: The sand.
        particle_depth: Depth of the sand over the firm ground [m].
        asset_cfg: The robot.

    Returns:
        The penalty [m^2], shape ``(num_envs,)``.
    """
    hit_z = env.scene.sensors[sensor_cfg.name].data.ray_hits_w.torch[..., 2]
    finite = torch.isfinite(hit_z)
    ground = torch.where(finite, hit_z, 0.0).sum(dim=1) / finite.sum(dim=1).clamp(min=1)
    surface = ground + _particle_depth(env, particle_cfg, particle_depth)
    return torch.square(env.scene[asset_cfg.name].data.root_pos_w.torch[:, 2] - surface - target_height)


"""
Task.
"""


def track_heading_world_exp(
    env: ManagerBasedRLEnv, command_name: str, std: float, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """Reward a base heading close to the heading target of the command, with an exponential kernel."""
    asset = env.scene[asset_cfg.name]
    heading_error = math_utils.quat_error_magnitude(
        math_utils.yaw_quat(asset.data.root_quat_w.torch), env.command_manager.get_command(command_name)[:, 3:]
    )
    return torch.exp(-torch.square(heading_error) / std**2)


"""
Regularization.
"""


def joint_action_rate_l2(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Penalize the squared change of the actions of the selected joints.

    The action must have one column per joint, in the joint order of the asset.
    """
    change = env.action_manager.action[:, asset_cfg.joint_ids] - env.action_manager.prev_action[:, asset_cfg.joint_ids]
    return change.square().sum(dim=1)


def energy(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Penalize the mechanical power of the joints: the norm of torque times joint velocity."""
    asset = env.scene[asset_cfg.name]
    return torch.norm(asset.data.applied_torque.torch * asset.data.joint_vel.torch, dim=-1)


class variable_posture_l1(ManagerTermBase):
    """Penalize the distance of the joints from the default pose, with weights that depend on the commanded speed.

    The commanded speed is the planar speed plus the yaw rate. Below ``walking_threshold`` the robot stands, up to
    ``running_threshold`` it walks, and above it runs. Each of the three has its own weight per joint.
    """

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        asset = env.scene[cfg.params["asset_cfg"].name]
        _, joint_names = asset.find_joints(cfg.params["asset_cfg"].joint_names)
        self._weights = torch.tensor(
            [
                resolve_matching_names_values(cfg.params[name], joint_names)[2]
                for name in ("weight_standing", "weight_walking", "weight_running")
            ],
            device=env.device,
        )

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        asset_cfg: SceneEntityCfg,
        command_name: str,
        weight_standing: dict[str, float],
        weight_walking: dict[str, float],
        weight_running: dict[str, float],
        walking_threshold: float,
        running_threshold: float,
    ) -> torch.Tensor:
        asset = env.scene[asset_cfg.name]
        command = env.command_manager.get_command(command_name)
        speed = command[:, :2].norm(dim=-1) + command[:, 2].abs()
        gait = (speed >= walking_threshold).long() + (speed >= running_threshold).long()
        error = (
            asset.data.joint_pos.torch[:, asset_cfg.joint_ids]
            - asset.data.default_joint_pos.torch[:, asset_cfg.joint_ids]
        )
        return (self._weights[gait] * error.abs()).sum(dim=1)


def _feet_roll(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Roll angle of each foot in the world frame [rad], shape ``(num_envs, num_feet)``."""
    quat = env.scene[asset_cfg.name].data.body_quat_w.torch[:, asset_cfg.body_ids]
    roll, _, _ = math_utils.euler_xyz_from_quat(quat.reshape(-1, 4))
    return math_utils.wrap_to_pi(roll).reshape(quat.shape[:2])


def feet_roll(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Penalize the squared roll angle of the feet."""
    return _feet_roll(env, asset_cfg).square().sum(dim=-1)


def feet_roll_diff(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Penalize the difference between the roll angles of the two feet."""
    roll = _feet_roll(env, asset_cfg)
    return math_utils.wrap_to_pi(roll[:, 1] - roll[:, 0]).abs()


def foot_lateral_distance(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg, ref_dist: float) -> torch.Tensor:
    """Penalize the squared difference between the sideways distance of the two feet and ``ref_dist`` [m]."""
    asset = env.scene[asset_cfg.name]
    feet_w = asset.data.body_pos_w.torch[:, asset_cfg.body_ids] - asset.data.root_pos_w.torch[:, None]
    feet_b = math_utils.quat_apply_inverse(asset.data.root_quat_w.torch[:, None].expand(-1, 2, -1), feet_w)
    return torch.square((feet_b[:, 0, 1] - feet_b[:, 1, 1]).abs() - ref_dist)


"""
Gait.
"""


def feet_air_time_positive_biped(
    env: ManagerBasedRLEnv, command_name: str, threshold: float, sensor_cfg: SceneEntityCfg, velocity_threshold: float
) -> torch.Tensor:
    """Reward the time one foot is in the air while the other stands, up to ``threshold`` [s].

    The reward is zero when the commanded planar speed and yaw rate are both below ``velocity_threshold``.
    """
    sensor = env.scene.sensors[sensor_cfg.name]
    air_time = sensor.data.current_air_time.torch[:, sensor_cfg.body_ids]
    contact_time = sensor.data.current_contact_time.torch[:, sensor_cfg.body_ids]
    in_contact = contact_time > 0.0
    in_mode_time = torch.where(in_contact, contact_time, air_time)
    single_stance = in_contact.sum(dim=1) == 1
    reward = torch.where(single_stance.unsqueeze(-1), in_mode_time, 0.0).min(dim=1)[0].clamp(max=threshold)
    return reward * _command_is_active(env, command_name, velocity_threshold)


def no_fly(
    env: ManagerBasedRLEnv, command_name: str, sensor_cfg: SceneEntityCfg, velocity_threshold: float
) -> torch.Tensor:
    """Penalize both feet in the air while the commanded planar speed is below ``velocity_threshold`` [m/s]."""
    airborne = ~_foot_contact(env, sensor_cfg).any(dim=-1)
    command_speed = env.command_manager.get_command(command_name)[:, :2].norm(dim=1)
    return (airborne & (command_speed < velocity_threshold)).float()


"""
Stance foot.
"""


def feet_slide(env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Penalize the horizontal speed of the feet that are in contact."""
    foot_velocity = env.scene[asset_cfg.name].data.body_lin_vel_w.torch[:, asset_cfg.body_ids, :2]
    return (foot_velocity.norm(dim=-1) * _foot_contact(env, sensor_cfg)).sum(dim=-1)


def stance_foot_pitch(
    env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg, asset_cfg: SceneEntityCfg, height_sensor_cfg: SceneEntityCfg
) -> torch.Tensor:
    """Penalize the squared pitch of the feet that are in contact, against the slope of the ground.

    The pitch is the angle between the foot body's X axis, which points to the toes, and the horizontal plane.
    The slope of the ground is that of a plane fitted to the hits of the height scanner, along the direction
    each foot points to. Both feet use the same plane. A scan with fewer than three hits that span a plane
    gives no penalty.

    Args:
        env: The environment.
        sensor_cfg: The contact sensor and its foot bodies.
        asset_cfg: The robot and its foot bodies.
        height_sensor_cfg: The ray caster that scans the ground under the robot.

    Returns:
        The penalty [rad^2], shape ``(num_envs,)``.
    """
    quat = env.scene[asset_cfg.name].data.body_quat_w.torch[:, asset_cfg.body_ids]
    forward = math_utils.quat_apply(quat, torch.tensor([1.0, 0.0, 0.0], device=env.device).expand(*quat.shape[:2], 3))
    horizontal_length = forward[..., :2].norm(dim=-1)
    foot_pitch = torch.atan2(forward[..., 2], horizontal_length)

    hits = env.scene.sensors[height_sensor_cfg.name].data.ray_hits_w.torch
    valid_hits = torch.isfinite(hits).all(dim=-1, keepdim=True)
    num_hits = valid_hits.sum(dim=1, keepdim=True)
    points = torch.where(valid_hits, hits, 0.0)
    centered = torch.where(valid_hits, points - points.sum(dim=1, keepdim=True) / num_hits.clamp_min(1), 0.0)
    # least-squares fit of z = a * x + b * y + c
    covariance = centered.transpose(1, 2) @ centered
    xx, xy, xz = covariance[:, 0].unbind(dim=-1)
    yy, yz = covariance[:, 1, 1], covariance[:, 1, 2]
    determinant = xx * yy - xy.square()
    valid_plane = (num_hits[:, 0, 0] >= 3) & (determinant > (1.0e-6 * xx * yy).clamp_min(1.0e-12))
    denominator = determinant.clamp_min(1.0e-12)
    slope = torch.stack(((yy * xz - xy * yz) / denominator, (xx * yz - xy * xz) / denominator), dim=-1)

    heading = forward[..., :2] / horizontal_length.clamp_min(1.0e-6).unsqueeze(-1)
    ground_pitch = torch.atan((slope.unsqueeze(1) * heading).sum(dim=-1))
    penalty = (foot_pitch - ground_pitch).square() * valid_plane.unsqueeze(-1)
    return (penalty * _foot_contact(env, sensor_cfg)).sum(dim=-1)


def contact_impulse(
    env: ManagerBasedRLEnv, command_name: str, sensor_cfg: SceneEntityCfg, command_threshold: float
) -> torch.Tensor:
    """Penalize the contact force of a foot in the step it lands [N].

    The penalty is zero when the commanded planar speed plus yaw rate is below ``command_threshold``.
    """
    sensor = env.scene.sensors[sensor_cfg.name]
    first_contact = sensor.compute_first_contact(env.step_dt).torch[:, sensor_cfg.body_ids]
    landing_force = sensor.data.net_forces_w.torch[:, sensor_cfg.body_ids].norm(dim=-1) * first_contact
    command = env.command_manager.get_command(command_name)
    return landing_force.sum(dim=-1) * (command[:, :2].norm(dim=-1) + command[:, 2].abs() > command_threshold)


"""
Swing foot.
"""


def foot_clearance(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    target_height: float,
    std: float,
    tanh_mult: float,
    standing_position_foot_z: float,
    left_sensor_cfg: SceneEntityCfg,
    right_sensor_cfg: SceneEntityCfg,
    particle_cfg: SceneEntityCfg,
    particle_depth: float,
) -> torch.Tensor:
    """Reward moving feet for being ``target_height`` above the ground, weighted by their horizontal speed.

    Args:
        env: The environment.
        asset_cfg: The robot and its foot bodies.
        target_height: Wanted height of the sole above the ground [m].
        std: Width of the exponential kernel [m^2].
        tanh_mult: Factor on the horizontal foot speed inside the weight [s/m].
        standing_position_foot_z: Height of the foot body's origin above the ground when the robot stands [m].
        left_sensor_cfg: The ray caster that points down from the left foot.
        right_sensor_cfg: The ray caster that points down from the right foot.
        particle_cfg: The sand. The rays hit the firm ground under it.
        particle_depth: Depth of the sand over the firm ground [m].

    Returns:
        The reward, shape ``(num_envs,)``.
    """
    asset = env.scene[asset_cfg.name]
    foot_z = asset.data.body_pos_w.torch[:, asset_cfg.body_ids, 2]
    hit_z = torch.stack(
        [
            env.scene.sensors[left_sensor_cfg.name].data.ray_hits_w.torch[..., 2].mean(dim=1),
            env.scene.sensors[right_sensor_cfg.name].data.ray_hits_w.torch[..., 2].mean(dim=1),
        ],
        dim=-1,
    )
    ground = hit_z + _particle_depth(env, particle_cfg, particle_depth).unsqueeze(1)
    error = torch.square(foot_z - ground - target_height - standing_position_foot_z)
    weight = torch.tanh(tanh_mult * asset.data.body_lin_vel_w.torch[:, asset_cfg.body_ids, :2].norm(dim=-1))
    return torch.exp(-(error * weight).sum(dim=1) / std)
