# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Manager-based G1 velocity environment with a simple battery/token economy."""

import torch

from isaaclab.envs.common import VecEnvStepReturn
from isaaclab.envs.manager_based_rl_env import ManagerBasedRLEnv


class G1EnergyEnv(ManagerBasedRLEnv):
    """G1 velocity task that tracks proxy energy use and token-based recharging.

    The energy model is deliberately a task-level proxy: it drains the battery in
    proportion to the sum of absolute applied joint efforts. It is not a physical
    energy measurement.
    """

    battery_buf: torch.Tensor
    tokens_buf: torch.Tensor

    def __init__(self, cfg, **kwargs):
        # Set these before the base constructor loads managers; custom observation
        # terms may be evaluated while the managers are being initialized.
        self.battery_buf = torch.empty(0)
        self.tokens_buf = torch.empty(0)
        super().__init__(cfg, **kwargs)

    def load_managers(self):
        """Initialize task state before loading observation/reward managers."""
        self.max_battery = self.cfg.battery_capacity
        self.battery_drain_rate = self.cfg.battery_drain_rate
        self.token_earn_rate = self.cfg.token_earn_rate
        self.charge_token_cost = self.cfg.charge_token_cost
        self.charging_station_radius = self.cfg.charging_station_radius
        self.vel_error_scale = self.cfg.vel_error_scale
        self.battery_buf = torch.full((self.num_envs,), self.max_battery, device=self.device)
        self.tokens_buf = torch.zeros(self.num_envs, device=self.device)
        super().load_managers()

    def _update_energy_state(self) -> None:
        """Update battery and tokens after physics and before reward/done computation."""
        robot = self.scene["robot"]

        # This sum of absolute applied efforts is a benchmark proxy, not joules.
        effort_sum = torch.abs(robot.actuators.applied_effort.torch).sum(dim=-1)
        battery_drain = effort_sum * self.battery_drain_rate * self.step_dt
        self.battery_buf.sub_(battery_drain).clamp_(min=0.0, max=self.max_battery)

        velocity_command = self.command_manager.get_command("base_velocity")
        velocity_error_sq = torch.square(velocity_command[:, :2] - robot.data.root_lin_vel_b[:, :2]).sum(dim=-1)
        token_quality = torch.exp(-velocity_error_sq / self.vel_error_scale)
        self.tokens_buf.add_(token_quality * self.token_earn_rate * self.step_dt)

        # Each vectorized environment's local origin is its charging station.
        local_xy = robot.data.root_pos_w[:, :2] - self.scene.env_origins[:, :2]
        at_station = torch.linalg.vector_norm(local_xy, dim=-1) <= self.charging_station_radius
        can_charge = self.tokens_buf >= self.charge_token_cost
        charging = at_station & can_charge
        self.battery_buf[charging] = self.max_battery
        self.tokens_buf[charging] -= self.charge_token_cost

    def step(self, action: torch.Tensor) -> VecEnvStepReturn:
        """Advance simulation and update task state before computing rewards and terminations."""
        # Keep the base environment's lifecycle intact, inserting only the energy
        # update before manager computation so observations, rewards and terminations
        # all see the state resulting from this physics step.
        self.extras.pop("final_obs", None)
        self.extras.pop("images", None)
        self.action_manager.process_action(action.to(self.device))
        if self._physics_handles_actions is None:
            self._handle_physics_actions()

        self.recorder_manager.record_pre_step()
        needs_visualization_step = self.sim.needs_visualization_step
        steps_per_call = self.cfg.decimation if self._physics_handles_decimation else 1
        for _ in range(self.cfg.decimation // steps_per_call):
            self._sim_step_counter += steps_per_call
            if not self._physics_handles_actions:
                self.action_manager.apply_action()
                self.scene.write_data_to_sim()
            self.sim.step(visualize=False)
            self.recorder_manager.record_post_physics_decimation_step()
            if self._sim_step_counter % self.cfg.sim.render_interval == 0 and needs_visualization_step:
                self.sim.step_visualization(skip_app_pumping=not self.render_enabled)
            self.scene.update(dt=self.physics_dt * steps_per_call)

        self.episode_length_buf += 1
        self.common_step_counter += 1
        self._update_energy_state()

        self.reset_buf = self.termination_manager.compute()
        self.reset_terminated = self.termination_manager.terminated
        self.reset_time_outs = self.termination_manager.time_outs
        self.reward_buf = self.reward_manager.compute(dt=self.step_dt)
        self.recorder_manager.record_post_step()

        truncated = self.reset_time_outs
        if self.sim.consume_reset_request():
            truncated = truncated | ~self.reset_buf
            reset_env_ids = torch.arange(self.num_envs, device=self.device, dtype=torch.int32)
        else:
            reset_env_ids = self.reset_buf.nonzero(as_tuple=False).squeeze(-1).int()
        if len(reset_env_ids) > 0:
            if self.cfg.compute_final_obs:
                self.extras["final_obs"] = self.observation_manager.compute()
            self.recorder_manager.record_pre_reset(reset_env_ids)
            self._reset_idx(reset_env_ids)
            self.sim.forward()
            if self.render_enabled and needs_visualization_step and self.has_rtx_sensors:
                for _ in range(self.cfg.num_rerenders_on_reset):
                    self.sim.step_visualization()
            self.recorder_manager.record_post_reset(reset_env_ids)

        self.command_manager.compute(dt=self.step_dt)
        if "interval" in self.event_manager.active_terms:
            self.event_manager.apply(mode="interval", dt=self.step_dt)
        for recorder in self.video_recorders:
            recorder.step()
        self.obs_buf = self.observation_manager.compute(update_history=True)

        return self.obs_buf, self.reward_buf, self.reset_terminated, truncated, self.extras

    def _reset_idx(self, env_ids: torch.Tensor | slice) -> None:
        """Log and reset energy state alongside the base environment state."""
        avg_battery = self.battery_buf[env_ids].mean().item()
        avg_tokens = self.tokens_buf[env_ids].mean().item()
        super()._reset_idx(env_ids)
        self.extras["log"]["Metrics/avg_battery"] = avg_battery
        self.extras["log"]["Metrics/avg_tokens"] = avg_tokens
        self.battery_buf[env_ids] = self.max_battery
        self.tokens_buf[env_ids] = 0.0
