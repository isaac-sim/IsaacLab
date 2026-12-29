# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Drive, lidar, rewards and episode boundaries for warehouse navigation."""

from __future__ import annotations

import weakref
from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

from isaaclab.managers import ActionTerm, ManagerTermBase, ObservationTermCfg, RewardTermCfg
from isaaclab.utils import index_fill_
from isaaclab.utils.math import quat_from_euler_xyz, quat_mul, sample_uniform_from_ranges, wrap_to_pi

if TYPE_CHECKING:
    from isaaclab.assets import Articulation
    from isaaclab.envs import ManagerBasedRLEnv

    from .navigation_env_cfg import DifferentialDriveCfg

MAX_SPEED = 1.6
"""Maximum forward speed of the mobile base [m/s]."""

MAX_YAW_RATE = 2.4
"""Maximum absolute yaw rate of the mobile base [rad/s]."""

STOP_RANGE = 0.45
"""Minimum clearance from the drive axle [m]: 0.14 m for the tires and 0.31 m to brake."""


def practice_exit(
    env: ManagerBasedRLEnv,
    env_ids: torch.Tensor | slice,
    probability: float,
    pose_range: dict[str, tuple[float, float]],
) -> None:
    """Mix last-pallet starts into training resets after the default joint and velocity reset."""
    if probability == 0.0:
        return
    robot = env.scene["robot"]
    default = robot.data.default_root_pose.torch[env_ids]
    offsets = sample_uniform_from_ranges(pose_range, ("x", "y", "yaw"), len(default), device=env.device)
    # Keep the reset batch on device, including the rows that start at the entrance.
    offsets.masked_fill_(torch.rand((len(default), 1), device=env.device) >= probability, 0.0)
    positions = default[:, :3] + env.scene.env_origins[env_ids]
    positions[:, :2] += offsets[:, :2]
    zeros = torch.zeros_like(offsets[:, 2])
    orientations = quat_mul(default[:, 3:7], quat_from_euler_xyz(zeros, zeros, offsets[:, 2]))
    robot.write_root_pose_to_sim_index(root_pose=torch.cat((positions, orientations), dim=1), env_ids=env_ids)


def progress(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Signed aisle displacement per second [m/s], leaving terminal steps to the outcome reward."""
    x = env.scene["robot"].data.root_link_pos_w.torch[:, 0]
    speed = (x - env.action_manager.get_term("drive").start_x) / env.step_dt
    return speed.masked_fill_(env.termination_manager.dones, 0.0)


def outcome(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Pay once for a clean arrival. A collision or aisle departure takes precedence, even at timeout."""
    endings = env.termination_manager
    failed = endings.get_term("collision") | endings.get_term("left_aisle")
    arrived = endings.get_term("reached_bay") & ~endings.time_outs
    # RewardManager integrates rates over the control step; these are discrete events.
    return torch.where(failed, -1.0, arrived.float()) / env.step_dt


def obstacle_contact(env: ManagerBasedRLEnv, threshold: float) -> torch.Tensor:
    """Detect obstacle impacts between control ticks, excluding wheel-ground contact."""
    forces = env.scene["contact"].data.normal_force_matrix_w_history.torch
    return torch.linalg.vector_norm(forces, dim=-1).flatten(1).amax(dim=1) > threshold


def reached_bay(env: ManagerBasedRLEnv, exit_x: float) -> torch.Tensor:
    """Finish when the drive axle crosses the loading-bay line."""
    return env.scene["robot"].data.root_link_pos_w.torch[:, 0] - env.scene.env_origins[:, 0] >= exit_x


def left_aisle(env: ManagerBasedRLEnv, start_x: float, half_width: float) -> torch.Tensor:
    """Prevent a policy from driving around the outside of the warehouse."""
    position = env.scene["robot"].data.root_link_pos_w.torch[:, :2] - env.scene.env_origins[:, :2]
    return (position[:, 0] < start_x) | (position[:, 1].abs() > half_width)


class CorridorCost(ManagerTermBase):
    """Charge for approaching too fast, missing a passable opening or failing to resume motion."""

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv) -> None:
        super().__init__(cfg, env)
        self.headings = torch.deg2rad(torch.arange(-80, 81, 5, device=self.device))
        self._turn_angles = self.headings.abs()
        angle = torch.deg2rad(torch.arange(360, device=self.device)) - self.headings[:, None]
        # Range to the side of a unit half-width strip. Ignore rays behind each heading.
        self._limits = torch.where(angle.cos() > 0, 1.0 / angle.sin().abs().clamp_min(1e-6), 0.0)
        self._idle_time = torch.zeros(self.num_envs, device=self.device)

    def reset(self, env_ids: Sequence[int] | torch.Tensor | slice | None = None) -> None:
        index_fill_(self._idle_time, env_ids, 0.0)

    def clearance(self, scan: torch.Tensor) -> torch.Tensor:
        """Return the nearest hit [m] in each forward strip, or infinity for an open path."""
        # Near a corner leave 7 cm beyond the 0.25 m half-width.
        half_width = torch.where(scan.amin(dim=1, keepdim=True) < 0.55, 0.32, 0.5)
        inside = (scan / half_width)[:, None, :] < self._limits
        return torch.where(inside, scan[:, None, :], torch.inf).amin(dim=2)

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        speed_weight: float,
        heading_weight: float,
        recovery_weight: float,
        stall_weight: float,
    ) -> torch.Tensor:
        # Rewards precede the next observation. Use the scan Carter acted on, without another RTX capture.
        scan = env.obs_buf["policy"]
        clearance = self.clearance(scan)
        front = clearance[:, self.headings.numel() // 2]
        # Prefer shallow turns, accepting either side of a tie.
        lookahead = 4.0
        score = clearance.clamp_max(lookahead) - self._turn_angles
        best = self.headings.masked_fill(score < score.amax(dim=1, keepdim=True), torch.inf)
        angle = best.abs().amin(dim=1)

        # Project the measured turn: a pivot can reduce the error, but overshooting increases it.
        robot = env.scene["robot"].data
        drive = env.action_manager.get_term("drive")
        turn = wrap_to_pi(robot.heading_w.torch - drive.start_heading)
        horizon = 0.6
        projected_turn = turn * (horizon / env.step_dt)
        best_error = (best - projected_turn[:, None]).abs().amin(dim=1)
        risk = ((lookahead - front) / 1.5).clamp_(0.0, 1.0)
        # Beyond the racks, steer along the aisle instead of following open space off the course.
        open_path = (front / lookahead - 1.0).clamp_(0.0, 1.0)
        aisle_error = wrap_to_pi(drive.start_heading + projected_turn).abs()
        steering = risk * best_error.clamp_max_(1.5) + open_path * aisle_error.clamp_max_(1.5)

        # If a near hit blocks every strip, favor pivoting toward the more open quadrant.
        blocked = clearance.amax(dim=1) <= STOP_RANGE
        left, right = scan[:, 1:91].mean(dim=1), scan[:, -90:].mean(dim=1)
        side_open = torch.maximum(left, right) > STOP_RANGE
        pivot = torch.where(left >= right, 1.2, -1.2)
        pivot_error = (pivot * horizon - projected_turn).abs().clamp_max_(1.5)
        steering = torch.where(blocked, pivot_error.masked_fill_(~side_open, 0.0), steering)

        # Solve v*t + v²/(2*a) <= distance, reserving 7 cm for extra travel during turns.
        distance = (front - drive.cfg.wheel_radius - 0.07).clamp_min_(0.0)
        reaction = env.step_dt + 0.4 + angle / 0.55  # One control tick, yaw lag and time to turn.
        deceleration = 5.0
        braking = deceleration * reaction
        limit = torch.sqrt(braking.square() + 2 * deceleration * distance) - braking
        limit.masked_fill_(blocked, 0.0)
        speed = robot.root_link_lin_vel_b.torch[:, 0]
        overspeed = (speed - limit).clamp_min_(0.0)
        # Keep a proportional reserve so even a narrow opening favors a slow restart over waiting.
        minimum = (0.75 * limit).clamp_max_(0.8)
        slow = (minimum - speed).clamp_min_(0.0)

        # Allow 0.5 s for the wheels to brake and yaw before charging for an avoidable standstill.
        idle = (speed.abs() < 0.05) & (turn.abs() < 0.1 * env.step_dt) & (~blocked | side_open)
        self._idle_time.add_(env.step_dt).masked_fill_(~idle, 0.0)
        stall = ((self._idle_time - 0.5) / 0.5).clamp_(0.0, 1.0)
        cost = speed_weight * overspeed + heading_weight * steering + recovery_weight * slow + stall_weight * stall
        return cost.masked_fill_(env.termination_manager.dones, 0.0)


class DifferentialDrive(ActionTerm):
    """Convert forward speed [m/s] and yaw rate [rad/s] to left and right wheel speeds [rad/s]."""

    cfg: DifferentialDriveCfg
    _asset: Articulation
    is_graphable = True

    def __init__(self, cfg: DifferentialDriveCfg, env: ManagerBasedRLEnv) -> None:
        super().__init__(cfg, env)
        wheels = self._asset.cfg.actuators["wheels"].joint_names_expr
        ids, _ = self._asset.find_joints(wheels, preserve_order=True, as_proxy=True)
        self._wheel_ids = ids.torch
        self._raw = torch.zeros(self.num_envs, self.action_dim, device=self.device)
        self._targets = torch.zeros_like(self._raw)
        self.start_x = torch.zeros(self.num_envs, device=self.device)
        self.start_heading = torch.zeros_like(self.start_x)

    @property
    def action_dim(self) -> int:
        return 2

    @property
    def raw_actions(self) -> torch.Tensor:
        return self._raw

    @property
    def processed_actions(self) -> torch.Tensor:
        return self._targets

    def reset(self, env_ids: Sequence[int] | torch.Tensor | slice | None = None) -> None:
        if isinstance(env_ids, Sequence):
            env_ids = list(env_ids)
        env_ids = slice(None) if env_ids is None else env_ids
        index_fill_(self._raw, env_ids, 0.0)
        index_fill_(self._targets, env_ids, 0.0)
        self.start_x[env_ids] = self._asset.data.root_link_pos_w.torch[env_ids, 0]
        self.start_heading[env_ids] = self._asset.data.heading_w.torch[env_ids]
        self._asset.actuators.target_command.set_velocity_index(
            value=self._targets[env_ids], joint_ids=self._wheel_ids, env_ids=env_ids
        )

    def process_actions(self, actions: torch.Tensor) -> None:
        # Snapshot once, before the first physics substep. Rewards are computed before any reset.
        self.start_x.copy_(self._asset.data.root_link_pos_w.torch[:, 0])
        self.start_heading.copy_(self._asset.data.heading_w.torch)
        self._raw.copy_(actions)
        speed = actions[:, 0].clamp(0.0, MAX_SPEED)
        delta = actions[:, 1].clamp(-MAX_YAW_RATE, MAX_YAW_RATE) * (self.cfg.wheel_track / 2)
        torch.sub(speed, delta, out=self._targets[:, 0])
        torch.add(speed, delta, out=self._targets[:, 1])
        self._targets.div_(self.cfg.wheel_radius)

    def apply_actions(self) -> None:
        self._asset.actuators.target_command.set_velocity_index(value=self._targets, joint_ids=self._wheel_ids)


class ScanRanges(ManagerTermBase):
    """One range per azimuth [m], with an open ray represented by the sensor's far range."""

    def __init__(self, cfg: ObservationTermCfg, env: ManagerBasedRLEnv) -> None:
        super().__init__(cfg, env)
        self._lidar = weakref.proxy(env.scene["lidar"])
        self._refresh = False

    def reset(self, env_ids: Sequence[int] | torch.Tensor | slice | None = None) -> None:
        # Wait for sim.forward() after the reset pose writes. A cleared cloud is not free space.
        self._refresh = True

    def __call__(self, env: ManagerBasedRLEnv, *, out: torch.Tensor | None = None) -> torch.Tensor:
        """Write sensor-frame distances [m] into the optional (num_envs, 360) destination."""
        if self._refresh:
            self._lidar.update(0.0, force_recompute=True)
            self._refresh = False
        data = self._lidar.data
        ranges = torch.linalg.vector_norm(data.points.torch, dim=-1, out=out)
        return ranges.masked_fill_(~data.valid.torch, self._lidar.cfg.far_range_m)
