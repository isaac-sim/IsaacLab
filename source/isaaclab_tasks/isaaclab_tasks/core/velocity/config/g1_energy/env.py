# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Manager-based G1 velocity environment with a simple battery/token economy."""

import torch

from isaaclab.envs.manager_based_rl_env import ManagerBasedRLEnv


class G1EnergyEnv(ManagerBasedRLEnv):
    """G1 velocity task that tracks proxy energy use and token-based recharging.

    The energy model is deliberately a task-level proxy: it drains the battery in
    proportion to the sum of absolute applied joint efforts. It is not a physical
    energy measurement.
    """

    battery_buf: torch.Tensor
    tokens_buf: torch.Tensor

    def load_managers(self) -> None:
        """Initialize task state before loading observation and reward managers."""
        self.battery_buf = torch.full((self.num_envs,), self.cfg.battery_capacity, device=self.device)
        self.tokens_buf = torch.zeros(self.num_envs, device=self.device)
        super().load_managers()

    def _post_physics_step(self) -> None:
        """Update energy state after physics and before reward/done computation."""
        self._update_energy_state()

    def _update_energy_state(self) -> None:
        """Update battery and tokens after physics and before reward/done computation."""
        robot = self.scene["robot"]
        cfg = self.cfg

        effort_sum = torch.abs(robot.actuators.applied_effort.torch).sum(dim=-1)
        battery_drain = effort_sum * cfg.battery_drain_rate * self.step_dt
        self.battery_buf.sub_(battery_drain).clamp_(min=0.0, max=cfg.battery_capacity)

        velocity_command = self.command_manager.get_command("base_velocity")
        velocity_error_sq = torch.square(velocity_command[:, :2] - robot.data.root_lin_vel_b[:, :2]).sum(dim=-1)
        token_quality = torch.exp(-velocity_error_sq / cfg.vel_error_scale)
        self.tokens_buf.add_(token_quality * cfg.token_earn_rate * self.step_dt)

        # Each vectorized environment's local origin is its charging station.
        local_xy = robot.data.root_pos_w[:, :2] - self.scene.env_origins[:, :2]
        at_station = torch.linalg.vector_norm(local_xy, dim=-1) <= cfg.charging_station_radius
        can_charge = self.tokens_buf >= cfg.charge_token_cost
        charging = at_station & can_charge & (self.battery_buf < cfg.battery_capacity)
        self.battery_buf.copy_(torch.where(charging, cfg.battery_capacity, self.battery_buf))
        self.tokens_buf.copy_(torch.where(charging, self.tokens_buf - cfg.charge_token_cost, self.tokens_buf))

    def _reset_idx(self, env_ids: torch.Tensor | slice) -> None:
        """Log and reset energy state alongside the base environment state."""
        avg_battery = self.battery_buf[env_ids].mean()
        avg_tokens = self.tokens_buf[env_ids].mean()
        super()._reset_idx(env_ids)
        self.extras["log"]["Metrics/avg_battery"] = avg_battery
        self.extras["log"]["Metrics/avg_tokens"] = avg_tokens
        self.battery_buf[env_ids] = self.cfg.battery_capacity
        self.tokens_buf[env_ids] = 0.0
