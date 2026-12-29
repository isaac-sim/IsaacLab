# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Control steps recorded in a caller's CUDA graph, such as a learner's rollout, against stepping the environment."""

import pytest
import torch
import warp as wp
from isaaclab_experimental.envs import Capabilities
from isaaclab_experimental.simulators import AnalyticBackend, AnalyticSimulatorCfg
from test_simulator_env import make_env

from isaaclab.utils import configclass

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graphs need a GPU")

DEVICE = "cuda:0"
STEPS = 11  # Control steps per recorded rollout: episodes of 5 steps reset inside it, but not at its end


def _policy(num_envs: int, action_dim: int):
    """A deterministic Torch policy: the actions that a learner's forward would write."""
    generator = torch.Generator(device=DEVICE).manual_seed(0)
    weight = torch.randn(2, action_dim, device=DEVICE, generator=generator)
    bias = torch.randn(num_envs, action_dim, device=DEVICE, generator=generator)  # Moves the worlds from rest
    return lambda obs: torch.tanh(obs @ weight + bias)


def _state(env) -> dict[str, torch.Tensor]:
    transition = env.transition
    return {
        "observations": env.observations["policy"].clone(),
        "rewards": transition.rewards.torch.clone(),
        "terminated": transition.terminated.torch.clone(),
        "truncated": transition.truncated.torch.clone(),
        "episode_length": env.episode_length_buf.clone(),
    }


def _assert_same(expected: dict[str, torch.Tensor], actual: dict[str, torch.Tensor]) -> None:
    for name, value in expected.items():
        assert torch.equal(value, actual[name]), name


def _make(num_envs: int = 64):
    env = make_env(num_envs=num_envs, episode_length_s=0.1)
    env.reset()
    return env


def test_recorded_rollout_matches_step():
    """A graph of policy forwards and recorded steps, replayed twice, ends where stepping the environment does."""
    stepped, recorded = _make(), _make()
    try:
        assert recorded.steps_recordable
        policy = _policy(recorded.num_envs, recorded.actions.torch.shape[1])
        # Both step once eagerly, which loads the kernels that recording needs.
        stepped.step(policy(stepped.observations["policy"]))
        recorded.record_step(policy(recorded.observations["policy"]))
        recorded.advance(1, replayed=False)

        obs = recorded.observations["policy"]

        def rollout() -> None:
            for _ in range(STEPS):
                recorded.record_step(policy(obs))

        graph = recorded.capture(rollout)
        for _ in range(2):
            for _ in range(STEPS):
                stepped.step(policy(stepped.observations["policy"]))
            wp.capture_launch(graph)
            recorded.advance(STEPS)
            _assert_same(_state(stepped), _state(recorded))
            assert recorded.observations["policy"].abs().sum() > 0  # The worlds moved: not a comparison of zeros
        assert recorded.common_step_counter == stepped.common_step_counter == 1 + 2 * STEPS
    finally:
        stepped.close()
        recorded.close()


def test_capture_runs_nothing():
    """Recording a rollout leaves the worlds where they were until the graph replays."""
    env = _make()
    try:
        env.record_step()
        env.advance(1, replayed=False)
        before = _state(env)
        graph = env.capture(lambda: [env.record_step() for _ in range(STEPS)])
        _assert_same(before, _state(env))
        wp.capture_launch(graph)
        assert not torch.equal(before["episode_length"], env.episode_length_buf)
    finally:
        env.close()


def test_capture_needs_a_first_step():
    env = _make()
    try:
        with pytest.raises(RuntimeError, match="Step the environment once"):
            env.capture(env.record_step)
    finally:
        env.close()


def test_steps_not_recordable_without_capture():
    env = make_env(capture=False)
    try:
        env.reset()
        env.record_step()  # Eager steps still run.
        env.advance(1, replayed=False)
        assert not env.steps_recordable
        with pytest.raises(RuntimeError, match="steps_recordable"):
            env.capture(env.record_step)
    finally:
        env.close()


class _EagerStepBackend(AnalyticBackend):
    """Point masses whose step a CUDA graph cannot hold, as a simulator that steps on the host."""

    def __init__(self, cfg, decimation: int):
        super().__init__(cfg, decimation)
        self.capabilities = Capabilities(step_capturable=False)


@configclass
class _EagerStepSimulatorCfg(AnalyticSimulatorCfg):
    class_type: type = _EagerStepBackend


def test_steps_not_recordable_with_an_uncapturable_simulator():
    """A simulator whose step a graph cannot hold keeps its environment stepping, but not recording."""
    env = make_env(simulator=_EagerStepSimulatorCfg(num_envs=8, physics_dt=0.01, device=DEVICE))
    try:
        env.reset()
        env.step(torch.zeros(8, 1, device=DEVICE))
        assert not env.steps_recordable
        with pytest.raises(RuntimeError, match="steps_recordable"):
            env.capture(env.record_step)
    finally:
        env.close()


def test_steps_not_recordable_with_external_terms():
    """External terms exchange with their workers on the host at each step, which a recorded step skips."""
    import dataclasses

    from isaaclab_experimental import mdp2
    from test_simulator_env import point_mass_task, robot

    term = dataclasses.replace(mdp2.ExternalTerm(compute=lambda joint_pos: 2.0 * joint_pos), shape=("worlds", "joints"))
    task = point_mass_task()
    task.observations["policy"]["model"] = mdp2.Observation(term, inputs={"joint_pos": robot.joint_pos})
    env = make_env()
    try:
        env.update_task(task)
        env.step(torch.zeros(8, 1, device=DEVICE))
        assert not env.steps_recordable
        with pytest.raises(RuntimeError, match="steps_recordable"):
            env.capture(env.record_step)
    finally:
        env.close()
