# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for the G1 velocity-energy benchmark MDP terms."""

from types import SimpleNamespace

import torch

from isaaclab_tasks.core.velocity.config.g1_energy import mdp


def _env(battery: list[float], max_battery: float = 1.0, tokens: list[float] | None = None):
    return SimpleNamespace(
        battery_buf=torch.tensor(battery, dtype=torch.float32),
        max_battery=max_battery,
        tokens_buf=torch.tensor(tokens if tokens is not None else [0.0] * len(battery), dtype=torch.float32),
    )


def test_battery_level_is_normalized_and_batched():
    env = _env([2.0, 1.0, 0.0], max_battery=2.0)
    torch.testing.assert_close(mdp.battery_level(env), torch.tensor([[1.0], [0.5], [0.0]]))


def test_token_count_uses_charge_cost_normalization():
    env = _env([1.0, 1.0], tokens=[0.5, 2.0])
    torch.testing.assert_close(mdp.token_count(env, max_expected_tokens=2.0), torch.tensor([[0.25], [1.0]]))


def test_battery_penalty_is_linear():
    env = _env([2.0, 1.0, 0.0], max_battery=2.0)
    torch.testing.assert_close(mdp.battery_penalty(env), torch.tensor([-0.0, -0.5, -1.0]))


def test_nearly_empty_battery_gets_extra_penalty():
    env = _env([0.5, 0.0101, 0.01, 0.0])
    torch.testing.assert_close(mdp.empty_battery_penalty(env), torch.tensor([0.0, 0.0, -10.0, -10.0]))


def test_battery_empty_termination_is_per_environment():
    env = _env([0.1, 0.0, 0.5])
    assert torch.equal(mdp.battery_empty(env), torch.tensor([False, True, False]))
