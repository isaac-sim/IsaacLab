# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Planar drive, sensor observation and episode boundaries for the warehouse."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

from isaaclab.managers import ActionTerm, ActionTermCfg, ManagerTermBase, ObservationTermCfg, TerminationTermCfg
from isaaclab.utils import index_fill_

from .warehouse import AISLE_HALF_WIDTH, AISLE_START_X, BLOCKERS, EXIT_X, RACKS

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

MAX_SPEED = 1.6
"""Maximum forward speed of the mobile base [m/s]."""

MAX_YAW_RATE = 2.4
"""Maximum absolute yaw rate of the mobile base [rad/s]."""

BASE_RADIUS = 0.42
"""Radius of the disk enclosing the mobile base and its bumper [m]."""


def progress(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Mean velocity along the warehouse aisle over the last control step [m/s]."""
    return env.action_manager.get_term("drive").velocity_x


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


def reached_bay(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Finish when the base crosses the loading-bay line."""
    return env.scene["robot"].data.root_link_pos_w.torch[:, 0] - env.scene.env_origins[:, 0] >= EXIT_X


def left_aisle(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Prevent a policy from exiting behind the racks and driving around the whole warehouse."""
    position = env.scene["robot"].data.root_link_pos_w.torch[:, :2] - env.scene.env_origins[:, :2]
    return (position[:, 0] < AISLE_START_X) | (position[:, 1].abs() > AISLE_HALF_WIDTH)


class PlanarDrive(ActionTerm):
    """Apply forward speed [m/s] and yaw rate [rad/s] to a kinematic base."""

    def __init__(self, cfg: ActionTermCfg, env: ManagerBasedRLEnv) -> None:
        super().__init__(cfg, env)
        self._raw = torch.zeros(self.num_envs, self.action_dim, device=self.device)
        self._commands = torch.zeros_like(self._raw)
        self.velocity_x = torch.zeros(self.num_envs, device=self.device)

    @property
    def action_dim(self) -> int:
        return 2

    @property
    def raw_actions(self) -> torch.Tensor:
        return self._raw

    @property
    def processed_actions(self) -> torch.Tensor:
        return self._commands

    def reset(self, env_ids: Sequence[int] | torch.Tensor | slice | None = None) -> None:
        index_fill_(self._raw, env_ids, 0.0)
        index_fill_(self._commands, env_ids, 0.0)
        index_fill_(self.velocity_x, env_ids, 0.0)

    def process_actions(self, actions: torch.Tensor) -> None:
        self._raw.copy_(actions)
        self._commands.copy_(actions)
        self._commands[:, 0].clamp_(0.0, MAX_SPEED)
        self._commands[:, 1].clamp_(-MAX_YAW_RATE, MAX_YAW_RATE)
        self.velocity_x.zero_()

    def apply_actions(self) -> None:
        # OvPhysX derives kinematic velocities from pose writes. Integrate at the midpoint heading.
        pose = self._asset.data.root_link_pose_w.torch.clone()
        dt = self._env.physics_dt
        speed, turn = self._commands.unbind(dim=1)
        yaw = 2 * torch.atan2(pose[:, 5], pose[:, 6])
        heading = yaw + turn * (0.5 * dt)
        velocity_x = speed * heading.cos()
        self.velocity_x.add_(velocity_x, alpha=1.0 / self._env.cfg.decimation)
        pose[:, 0] += velocity_x * dt
        pose[:, 1] += speed * heading.sin() * dt
        half_yaw = (yaw + turn * dt) * 0.5
        pose[:, 5] = half_yaw.sin()
        pose[:, 6] = half_yaw.cos()
        self._asset.write_root_pose_to_sim_index(root_pose=pose)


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


class FootprintOverlap(ManagerTermBase):
    """Check the base's circumscribed disk against the static warehouse rectangles."""

    def __init__(self, cfg: TerminationTermCfg, env: ManagerBasedRLEnv) -> None:
        super().__init__(cfg, env)
        boxes = torch.tensor((*RACKS, *BLOCKERS), device=self.device)
        self._centers = boxes[:, :2]
        self._half_sizes = boxes[:, 2:] * 0.5

    def __call__(self, env: ManagerBasedRLEnv) -> torch.Tensor:
        position = env.scene["robot"].data.root_link_pos_w.torch[:, :2] - env.scene.env_origins[:, :2]
        delta = ((position[:, None, :] - self._centers).abs() - self._half_sizes).clamp_min_(0)
        return (delta.square().sum(dim=-1) <= BASE_RADIUS**2).any(dim=1)
