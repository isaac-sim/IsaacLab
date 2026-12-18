# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for the G1 velocity-energy benchmark MDP terms and accounting."""

from types import SimpleNamespace

import pytest
import torch

from isaaclab.envs.manager_based_rl_env import ManagerBasedRLEnv

from isaaclab_tasks.core.velocity.config.g1_energy import mdp
from isaaclab_tasks.core.velocity.config.g1_energy.env import G1EnergyEnv


def test_battery_level_is_normalized_and_batched() -> None:
    env = _make_env([2.0, 1.0, 0.0], capacity=2.0)
    torch.testing.assert_close(mdp.battery_level(env), torch.tensor([[1.0], [0.5], [0.0]]))


def test_token_count_uses_current_configured_charge_cost() -> None:
    env = _make_env([1.0, 1.0], tokens=[0.5, 2.0], charge_cost=2.0)
    torch.testing.assert_close(mdp.token_count(env), torch.tensor([[0.25], [1.0]]))
    env.cfg.charge_token_cost = 4.0
    torch.testing.assert_close(mdp.token_count(env), torch.tensor([[0.125], [0.5]]))


def test_station_vector_is_expressed_in_robot_frame() -> None:
    half_angle = torch.pi / 4.0
    env = _make_env(
        [1.0],
        env_origins=[[10.0, 1.0, 0.0]],
        root_pos=[[10.0, 0.0, 0.0]],
        root_quat=[[torch.cos(half_angle).item(), 0.0, 0.0, torch.sin(half_angle).item()]],
    )
    torch.testing.assert_close(mdp.station_vector(env), torch.tensor([[1.0, 0.0, 0.0]]), atol=1e-6, rtol=1e-6)


def test_energy_update_drains_effort_and_earns_tracking_tokens() -> None:
    env = _make_env(
        [1.0],
        effort=[[2.0, 1.0]],
        drain_rate=0.1,
        token_earn_rate=0.2,
        step_dt=0.5,
    )
    G1EnergyEnv._update_energy_state(env)
    torch.testing.assert_close(env.battery_buf, torch.tensor([0.85]))
    torch.testing.assert_close(env.tokens_buf, torch.tensor([0.1]))


def test_charging_uses_each_environment_origin_and_skips_full_batteries() -> None:
    origins = [[0.0, 0.0, 0.0], [100.0, -30.0, 0.0], [-250.0, 80.0, 0.0]]
    env = _make_env(
        [1.0, 0.5, 0.5],
        tokens=[1.0, 1.0, 0.5],
        env_origins=origins,
        root_pos=[[0.0, 0.0, 1.0], [100.0, -30.0, 1.0], [-250.0, 80.0, 1.0]],
        charge_cost=1.0,
    )
    G1EnergyEnv._update_energy_state(env)
    torch.testing.assert_close(env.battery_buf, torch.tensor([1.0, 1.0, 0.5]))
    torch.testing.assert_close(env.tokens_buf, torch.tensor([1.0, 0.0, 0.5]))


def test_battery_penalties_scale_with_capacity() -> None:
    env = _make_env([0.005, 0.00005], capacity=0.005)
    torch.testing.assert_close(mdp.empty_battery_penalty(env), torch.tensor([0.0, -10.0]))


def test_battery_penalty_is_linear() -> None:
    env = _make_env([2.0, 1.0, 0.0], capacity=2.0)
    torch.testing.assert_close(mdp.battery_penalty(env), torch.tensor([-0.0, -0.5, -1.0]))


def test_battery_empty_termination_is_per_environment() -> None:
    env = _make_env([0.1, 0.0, 0.5])
    assert torch.equal(mdp.battery_empty(env), torch.tensor([False, True, False]))


def test_selective_reset_changes_only_requested_environments(monkeypatch: pytest.MonkeyPatch) -> None:
    env = G1EnergyEnv.__new__(G1EnergyEnv)
    env.cfg = SimpleNamespace(battery_capacity=1.0)
    env.battery_buf = torch.tensor([0.6, 0.2, 0.4])
    env.tokens_buf = torch.tensor([3.0, 2.0, 5.0])
    env.extras = {"log": {}}

    def reset_base(self: G1EnergyEnv, _env_ids: torch.Tensor | slice) -> None:
        self.extras["log"] = {}

    monkeypatch.setattr(ManagerBasedRLEnv, "_reset_idx", reset_base)
    G1EnergyEnv._reset_idx(env, torch.tensor([1]))

    torch.testing.assert_close(env.battery_buf, torch.tensor([0.6, 1.0, 0.4]))
    torch.testing.assert_close(env.tokens_buf, torch.tensor([3.0, 0.0, 5.0]))
    torch.testing.assert_close(env.extras["log"]["Metrics/avg_battery"], torch.tensor(0.2))
    torch.testing.assert_close(env.extras["log"]["Metrics/avg_tokens"], torch.tensor(2.0))


class _FakeScene(dict):
    def __init__(self, robot: SimpleNamespace, env_origins: torch.Tensor) -> None:
        super().__init__(robot=robot)
        self.env_origins = env_origins


def _make_env(
    battery: list[float],
    *,
    capacity: float = 1.0,
    tokens: list[float] | None = None,
    effort: list[list[float]] | None = None,
    root_vel: list[list[float]] | None = None,
    command: list[list[float]] | None = None,
    root_pos: list[list[float]] | None = None,
    env_origins: list[list[float]] | None = None,
    root_quat: list[list[float]] | None = None,
    drain_rate: float = 0.0,
    token_earn_rate: float = 0.0,
    charge_cost: float = 1.0,
    station_radius: float = 0.25,
    vel_error_scale: float = 1.0,
    step_dt: float = 1.0,
) -> SimpleNamespace:
    num_envs = len(battery)
    env_origins_tensor = torch.tensor(env_origins or [[0.0, 0.0, 0.0]] * num_envs)
    robot = SimpleNamespace(
        actuators=SimpleNamespace(
            applied_effort=SimpleNamespace(
                torch=torch.tensor(effort or [[0.0, 0.0]] * num_envs),
            )
        ),
        data=SimpleNamespace(
            root_lin_vel_b=torch.tensor(root_vel or [[0.0, 0.0, 0.0]] * num_envs),
            root_pos_w=torch.tensor(root_pos or [[10.0, 0.0, 1.0]] * num_envs),
            root_quat_w=torch.tensor(root_quat or [[1.0, 0.0, 0.0, 0.0]] * num_envs),
        ),
    )
    commands = torch.tensor(command or [[0.0, 0.0, 0.0]] * num_envs)
    return SimpleNamespace(
        cfg=SimpleNamespace(
            battery_capacity=capacity,
            battery_drain_rate=drain_rate,
            token_earn_rate=token_earn_rate,
            charge_token_cost=charge_cost,
            charging_station_radius=station_radius,
            vel_error_scale=vel_error_scale,
        ),
        battery_buf=torch.tensor(battery),
        tokens_buf=torch.tensor(tokens or [0.0] * num_envs),
        step_dt=step_dt,
        scene=_FakeScene(robot, env_origins_tensor),
        command_manager=SimpleNamespace(get_command=lambda _name: commands),
    )
