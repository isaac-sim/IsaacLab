# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Unit tests for direct single-agent reinforcement-learning environments."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from isaaclab.envs import DirectRLEnv, DirectRLEnvCfg
from isaaclab.utils import instantiate
from isaaclab.utils.faults import FaultModelCfg, FaultSpecCfg
from isaaclab.utils.noise import (
    ConstantNoiseCfg,
    GaussianNoiseCfg,
    NoiseModelCfg,
    NoiseModelWithAdditiveBias,
    NoiseModelWithAdditiveBiasCfg,
)

pytestmark = pytest.mark.unit


def _make_env(cfg: DirectRLEnvCfg) -> DirectRLEnv:
    """Exercise the direct environment's observation and reset paths without a simulator."""
    env = object.__new__(DirectRLEnv)
    env._is_closed = True
    env.cfg = cfg
    env.scene = SimpleNamespace(
        num_envs=2, reset=lambda ids: None, write_data_to_sim=lambda: None, update=lambda dt: None
    )
    env.sim = SimpleNamespace(
        device="cpu",
        forward=lambda: None,
        needs_visualization_step=False,
        step=lambda visualize: None,
        consume_reset_request=lambda: False,
    )
    env.render_enabled = env.has_rtx_sensors = False
    env.video_recorders = []
    env._physics_handles_decimation = False
    env._sim_step_counter = env.common_step_counter = 0
    env.episode_length_buf = torch.ones(2, dtype=torch.long)
    env.reset_terminated = torch.zeros(2, dtype=torch.bool)
    env.reset_time_outs = torch.zeros(2, dtype=torch.bool)
    env.extras = {}
    env._pre_physics_step = lambda actions: None
    env._apply_action = lambda: None
    env._get_rewards = lambda: torch.zeros(2)
    return env


@pytest.mark.parametrize(
    "enable_noise, policy_shape, sample_bias_per_component",
    [
        (False, (2, 3), False),
        (True, (2, 3), False),
        (True, (2, 3, 4, 5), False),
        (True, (2, 3, 4, 5), True),
        (True, (2,), False),
        (True, (2,), True),
    ],
)
def test_reset_observations(enable_noise: bool, policy_shape: tuple[int, ...], sample_bias_per_component: bool) -> None:
    """Reset returns noisy policy observations after resampling bias, while leaving critic observations clean."""
    noise_cfg = NoiseModelWithAdditiveBiasCfg(
        noise_cfg=ConstantNoiseCfg(bias=0.5),
        bias_noise_cfg=GaussianNoiseCfg(mean=1.0, std=0.0, operation="abs"),
        sample_bias_per_component=sample_bias_per_component,
    )
    env = _make_env(DirectRLEnvCfg(observation_noise_model=noise_cfg if enable_noise else None))
    env._get_observations = lambda: {"policy": torch.zeros(policy_shape), "critic": torch.full((2, 4), 4.0)}
    if enable_noise:
        env._observation_noise_model = NoiseModelWithAdditiveBias(noise_cfg, num_envs=2, device="cpu")

    for bias in (1.0, 2.0):
        noise_cfg.bias_noise_cfg.mean = bias
        observations, _ = env.reset()

        expected = bias + 0.5 if enable_noise else 0.0
        torch.testing.assert_close(observations["policy"], torch.full(policy_shape, expected))
        torch.testing.assert_close(observations["critic"], torch.full((2, 4), 4.0))

    if enable_noise:
        noise_cfg.bias_noise_cfg.std = 1.0
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(0)
            observations, _ = env.reset()
        policy = observations["policy"]
        assert policy.shape == policy_shape
        assert not torch.equal(policy[0], policy[1])
        if sample_bias_per_component and policy.ndim > 1:
            assert not torch.equal(policy[:, 0], policy[:, 1])
        elif not sample_bias_per_component:
            flat_policy = policy.reshape(2, -1)
            torch.testing.assert_close(flat_policy, flat_policy[:, :1].expand_as(flat_policy))
        torch.testing.assert_close(env._compute_observations()["policy"], policy)


def test_truncation_preserves_policy_fault_before_partial_reset() -> None:
    """Bootstrapping sees the ending episode's drift and continuing environments advance only once."""
    cfg = DirectRLEnvCfg(
        decimation=1,
        compute_final_obs=True,
        observation_noise_model=NoiseModelCfg(noise_cfg=ConstantNoiseCfg(operation="scale", bias=3.0)),
        observation_fault_model=FaultModelCfg(faults=[FaultSpecCfg(kind="bias_drift", magnitude=2.0)]),
    )
    env = _make_env(cfg)
    env._observation_noise_model = instantiate(cfg.observation_noise_model, num_envs=2, device="cpu")
    env.observation_fault_model = instantiate(cfg.observation_fault_model, num_envs=2, device="cpu")
    state = torch.ones(2, 1)
    env._get_observations = lambda: {"policy": state, "critic": state}
    timeouts = torch.zeros(2, dtype=torch.bool)
    env._get_dones = lambda: (torch.zeros_like(timeouts), timeouts)
    actions = torch.zeros(2, 1)

    # Noise scales the reading to 3. Drift adds 2 at reset and another 2 per control step.
    obs, _ = env.reset()
    torch.testing.assert_close(obs["policy"], torch.tensor([[5.0], [5.0]]))
    obs, *_ = env.step(actions)
    torch.testing.assert_close(obs["policy"], torch.tensor([[7.0], [7.0]]))

    timeouts[0] = True
    obs, _, _, truncated, extras = env.step(actions)
    torch.testing.assert_close(truncated, torch.tensor([True, False]))
    torch.testing.assert_close(extras["final_obs"]["policy"][0], torch.tensor([9.0]))
    torch.testing.assert_close(extras["final_obs"]["critic"][0], torch.tensor([1.0]))
    torch.testing.assert_close(obs["policy"], torch.tensor([[5.0], [9.0]]))


def test_terminal_capture_does_not_freeze_a_continuing_environment() -> None:
    """A new freeze must sample the continuing environment after its interval event."""
    cfg = DirectRLEnvCfg(
        decimation=1,
        compute_final_obs=True,
        events=True,
        observation_fault_model=FaultModelCfg(faults=[FaultSpecCfg(kind="freeze", onset=1)]),
    )
    env = _make_env(cfg)
    env.observation_fault_model = instantiate(cfg.observation_fault_model, num_envs=2, device="cpu")
    state = torch.ones(2, 1)
    env._get_observations = lambda: {"policy": state}
    env.event_manager = SimpleNamespace(available_modes=["interval"], apply=lambda **kwargs: state.add_(10))
    timeouts = torch.tensor([True, False])
    env._get_dones = lambda: (torch.zeros_like(timeouts), timeouts)
    actions = torch.zeros(2, 1)

    env.reset()
    obs, _, _, _, extras = env.step(actions)
    # Environment 0 ends before the event. Environment 1 sees its first frozen sample afterwards.
    torch.testing.assert_close(extras["final_obs"]["policy"][0], torch.tensor([1.0]))
    torch.testing.assert_close(obs["policy"][1], torch.tensor([11.0]))

    timeouts[:] = torch.tensor([False, True])
    state.add_(5)
    obs, _, _, _, extras = env.step(actions)
    torch.testing.assert_close(extras["final_obs"]["policy"][1], torch.tensor([11.0]))
    torch.testing.assert_close(obs["policy"][1], torch.tensor([26.0]))
