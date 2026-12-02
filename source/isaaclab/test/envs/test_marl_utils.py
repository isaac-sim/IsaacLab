# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from types import SimpleNamespace

import gymnasium as gym
import pytest
import torch

from isaaclab.envs.utils.marl import multi_agent_to_single_agent


class _FakeMultiAgentEnv:
    possible_agents = ["agent_0", "agent_1"]
    observation_spaces = {
        "agent_0": gym.spaces.Box(low=-1.0, high=1.0, shape=(2,)),
        "agent_1": gym.spaces.Box(low=-1.0, high=1.0, shape=(1,)),
    }
    action_spaces = {
        "agent_0": gym.spaces.Box(low=-1.0, high=1.0, shape=(1,)),
        "agent_1": gym.spaces.Box(low=-1.0, high=1.0, shape=(1,)),
    }
    render_mode = None

    def __init__(self, compute_final_obs=False):
        self.unwrapped = self
        self.cfg = SimpleNamespace(state_space=2, compute_final_obs=compute_final_obs)
        self.extras = {agent: {} for agent in self.possible_agents}
        self.state_space = gym.spaces.Box(low=-1.0, high=1.0, shape=(2,))
        self.sim = object()
        self.scene = SimpleNamespace(num_envs=2)
        self.episode_length_buf = torch.tensor([1, 2])
        self.obs_dict = {
            "agent_0": torch.tensor([[1.0, 2.0], [3.0, 4.0]]),
            "agent_1": torch.tensor([[5.0], [6.0]]),
        }

    def reset(self, seed=None, options=None):
        return self.obs_dict, self.extras

    def step(self, actions):
        # shift the observations so a step is distinguishable from a reset
        self.obs_dict = {agent: obs + 10.0 for agent, obs in self.obs_dict.items()}
        if self.cfg.compute_final_obs:
            # per-agent terminal observations, distinguishable from the returned (post-reset) observations
            for agent, obs in self.obs_dict.items():
                self.extras[agent]["final_obs"] = obs + 100.0
        rewards = {agent: torch.zeros(2) for agent in self.possible_agents}
        dones = {agent: torch.zeros(2, dtype=torch.bool) for agent in self.possible_agents}
        return self.obs_dict, rewards, dones, dones, self.extras

    def state(self):
        return torch.tensor([[7.0, 8.0], [9.0, 10.0]])

    def close(self):
        pass


def test_multi_agent_to_single_agent_forwards_episode_lengths():
    """RSL-RL episode randomization should update the wrapped environment buffer in place."""
    source_env = _FakeMultiAgentEnv()
    wrapped_buffer = source_env.episode_length_buf
    env = multi_agent_to_single_agent(source_env)
    episode_lengths = torch.tensor([3, 4])

    env.episode_length_buf = episode_lengths

    torch.testing.assert_close(env.episode_length_buf, episode_lengths)
    torch.testing.assert_close(source_env.episode_length_buf, episode_lengths)
    # written in place, so references taken before the assignment observe the new values
    assert source_env.episode_length_buf is wrapped_buffer


@pytest.mark.parametrize(
    ("state_as_observation", "reset_expected", "step_expected"),
    [
        (False, [[1.0, 2.0, 5.0], [3.0, 4.0, 6.0]], [[11.0, 12.0, 15.0], [13.0, 14.0, 16.0]]),
        (True, [[7.0, 8.0], [9.0, 10.0]], None),
    ],
    ids=["concatenated_obs", "state_as_observation"],
)
def test_multi_agent_to_single_agent_exposes_latest_observations(state_as_observation, reset_expected, step_expected):
    """The public observation buffer should track the observations last returned by reset and step."""
    env = multi_agent_to_single_agent(_FakeMultiAgentEnv(), state_as_observation=state_as_observation)

    reset_obs, _ = env.reset()
    torch.testing.assert_close(env.obs_buf["policy"], reset_obs["policy"])
    torch.testing.assert_close(env.obs_buf["policy"], torch.tensor(reset_expected))

    step_obs = env.step(torch.zeros(2, 2))[0]
    torch.testing.assert_close(env.obs_buf["policy"], step_obs["policy"])
    if step_expected is not None:
        torch.testing.assert_close(env.obs_buf["policy"], torch.tensor(step_expected))


def test_multi_agent_to_single_agent_concatenates_final_obs():
    """Per-agent terminal observations should surface as the single-agent ``extras["final_obs"]`` entry."""
    source_env = _FakeMultiAgentEnv(compute_final_obs=True)
    env = multi_agent_to_single_agent(source_env)

    extras = env.step(torch.zeros(2, 2))[4]

    expected = torch.tensor([[111.0, 112.0, 115.0], [113.0, 114.0, 116.0]])
    torch.testing.assert_close(extras["final_obs"]["policy"], expected)
    torch.testing.assert_close(env.extras["final_obs"]["policy"], expected)
    # the per-agent extras of the wrapped environment are left untouched
    assert "final_obs" not in source_env.extras

    # no ``final_obs`` entry without captured terminal observations or in the state-as-observation mode
    assert "final_obs" not in multi_agent_to_single_agent(_FakeMultiAgentEnv()).step(torch.zeros(2, 2))[4]
    env = multi_agent_to_single_agent(_FakeMultiAgentEnv(compute_final_obs=True), state_as_observation=True)
    assert "final_obs" not in env.step(torch.zeros(2, 2))[4]
