# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from collections import namedtuple
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from isaaclab.managers import RewardManager, RewardTermCfg

pytestmark = pytest.mark.unit


def grilled_chicken(env):
    return 1


def grilled_chicken_with_bbq(env, bbq: bool):
    return 0


@pytest.fixture
def env():
    # simulation double that has not started playing
    sim = MagicMock()
    sim.is_playing.return_value = False
    return namedtuple("ManagerBasedRLEnv", ["num_envs", "dt", "device", "sim"])(20, 0.1, "cpu", sim)


@pytest.mark.pr
def test_compute():
    """A partial reset reports each term's accumulated reward and preserves other environments."""
    num_envs, dt, max_episode_length_s = 3, 0.25, 2.0
    sim = MagicMock()
    sim.is_playing.return_value = False
    env = SimpleNamespace(num_envs=num_envs, device="cpu", sim=sim, max_episode_length_s=max_episode_length_s, step=0)
    cfg = {
        "scaled": RewardTermCfg(func=env_index_scaled, weight=-2.0, params={"factor": 1.0}),
        "scalar": RewardTermCfg(func=grilled_chicken, weight=4.0),
        "disabled": RewardTermCfg(func=grilled_chicken_with_bbq, weight=0.0, params={"bbq": True}),
    }
    rew_man = RewardManager(cfg, env)

    for step, expected in ((1, [1.0, 0.5, 0.0]), (2, [1.0, 0.0, -1.0])):
        env.step = step
        torch.testing.assert_close(rew_man.compute(dt=dt), torch.tensor(expected))

    reset_env_2 = rew_man.reset(torch.tensor([2]))
    assert {name: value.item() for name, value in reset_env_2.items()} == {
        "Episode_Reward/scaled": -1.5,
        "Episode_Reward/scalar": 1.0,
        "Episode_Reward/disabled": 0.0,
    }
    reset_env_1 = rew_man.reset(torch.tensor([1]))
    assert reset_env_1["Episode_Reward/scaled"].item() == -0.75
    assert reset_env_1["Episode_Reward/scalar"].item() == 1.0
    assert all(value.item() == 0.0 for value in rew_man.reset(torch.tensor([2])).values())

    # an empty config yields no terms and zero rewards
    empty_man = RewardManager(None, env)
    assert len(empty_man.active_terms) == 0
    torch.testing.assert_close(empty_man.compute(dt=dt), torch.zeros(num_envs))


def test_missing_weight(env):
    """Test the missing of weight in the config."""
    # TODO: The error should be raised during the config parsing, not during the reward manager creation.
    cfg = {
        "term_1": RewardTermCfg(func=grilled_chicken, weight=10),
        "term_2": RewardTermCfg(func=grilled_chicken_with_bbq, params={"bbq": True}),
    }
    with pytest.raises(TypeError):
        RewardManager(cfg, env)


def env_index_scaled(env, factor: float):
    return factor * env.step * torch.arange(env.num_envs, dtype=torch.float, device=env.device)
