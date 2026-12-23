# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Differential drive, sensor observation and episode boundaries for the warehouse."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

from isaaclab.managers import ActionTerm, ManagerTermBase, ObservationTermCfg
from isaaclab.utils import index_fill_

if TYPE_CHECKING:
    from isaaclab.assets import Articulation
    from isaaclab.envs import ManagerBasedRLEnv

    from .navigation_env_cfg import DifferentialDriveCfg

MAX_SPEED = 1.6
"""Maximum forward speed of the mobile base [m/s]."""

MAX_YAW_RATE = 2.4
"""Maximum absolute yaw rate of the mobile base [rad/s]."""


def progress(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Mean measured speed along the aisle over the whole control step, including slip [m/s]."""
    x = env.scene["robot"].data.root_link_pos_w.torch[:, 0]
    return (x - env.action_manager.get_term("drive").start_x) / env.step_dt


def stall(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Fraction of the stall cost, tapering from one at rest to zero at 0.2 m/s along the aisle."""
    cost = (1.0 - progress(env) / 0.2).clamp_(0.0, 1.0)
    return cost.masked_fill_(env.termination_manager.terminated, 0.0)


def failure_count(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Count collisions and aisle departures even when the time limit expires on the same step."""
    endings = env.termination_manager
    return endings.get_term("collision").float() + endings.get_term("left_aisle")


def clean_arrival(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Identify robots that reached the bay without a simultaneous failure or timeout."""
    endings = env.termination_manager
    return endings.get_term("reached_bay") & ~endings.time_outs & (failure_count(env) == 0)


def arrival_bonus(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Return clean arrivals as an event rate [1/s] so the reward weight is paid once per success."""
    return clean_arrival(env).float() / env.step_dt


def obstacle_contact(env: ManagerBasedRLEnv, threshold: float) -> torch.Tensor:
    """Detect a Carter link hitting a rack, pallet or barrier during the control step."""
    # Only the filtered pairs exclude wheel-ground contact. Include short impacts between policy ticks.
    forces = env.scene["contact"].data.normal_force_matrix_w_history.torch
    return torch.linalg.vector_norm(forces, dim=-1).flatten(1).amax(dim=1) > threshold


def reached_bay(env: ManagerBasedRLEnv, exit_x: float) -> torch.Tensor:
    """Finish when the drive axle crosses the loading-bay line."""
    return env.scene["robot"].data.root_link_pos_w.torch[:, 0] - env.scene.env_origins[:, 0] >= exit_x


def left_aisle(env: ManagerBasedRLEnv, start_x: float, half_width: float) -> torch.Tensor:
    """Prevent a policy from exiting behind the racks and driving around the whole warehouse."""
    position = env.scene["robot"].data.root_link_pos_w.torch[:, :2] - env.scene.env_origins[:, :2]
    return (position[:, 0] < start_x) | (position[:, 1].abs() > half_width)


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
        self._asset.actuators.target_command.set_velocity_index(
            value=self._targets[env_ids], joint_ids=self._wheel_ids, env_ids=env_ids
        )

    def process_actions(self, actions: torch.Tensor) -> None:
        # Snapshot once, before the first physics substep. Rewards are computed before any reset.
        self.start_x.copy_(self._asset.data.root_link_pos_w.torch[:, 0])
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
        self._lidar = env.scene["lidar"]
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
