# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Focused tests for RL-library benchmark adapter behavior."""

import importlib
import sys
from types import SimpleNamespace

import pytest
import torch

from isaaclab.benchmark.entrypoints.backends.sb3 import benchmark_train_sb3 as train_sb3
from isaaclab.benchmark.entrypoints.backends.skrl import benchmark_play_skrl as play_skrl
from isaaclab.benchmark.entrypoints.backends.skrl import benchmark_train_skrl as train_skrl

# Benchmark tests run in the nightly tier.
pytestmark = pytest.mark.nightly

_TASK = "Isaac-Cartpole-Direct"


@pytest.mark.parametrize("library", ["rsl_rl", "rl_games", "skrl", "sb3"])
@pytest.mark.parametrize("workflow", ["play", "train"])
def test_adapters_validate_workload_arguments(library: str, workflow: str, monkeypatch, capsys):
    """Adapters reject workloads that cannot produce timing samples and accept the synchronized-step flag."""
    module = importlib.import_module(
        f"isaaclab.benchmark.entrypoints.backends.{library}.benchmark_{workflow}_{library}"
    )

    def parse(*args: str):
        argv = ["--task", _TASK, *args, "--headless"]
        monkeypatch.setattr(sys, "argv", ["benchmark", *argv])
        return module._parse_args(argv)[0]

    workload = "--num_steps" if workflow == "play" else "--max_iterations"
    for argv, message in (
        ([workload, "0"], f"argument {workload}: must be greater than zero"),
        (["--warmup_steps", "-1"], "argument --warmup_steps: must be non-negative"),
    ):
        with pytest.raises(SystemExit) as exc_info:
            parse(*argv)
        assert exc_info.value.code == 2
        assert message in capsys.readouterr().err
    assert parse("--measure_sync_step").measure_sync_step is True
    if workflow == "play":
        # Play warm-up adds calls without consuming the measured workload.
        args = parse("--num_steps", "2", "--warmup_steps", "3")
        assert (args.num_steps, args.warmup_steps) == (2, 3)


def test_sb3_iteration_time_includes_policy_update(monkeypatch: pytest.MonkeyPatch):
    """Test that SB3 reports collection time separately from the full training iteration."""
    timestamps = iter([1_000_000_000, 1_000_000_000, 3_000_000_000, 6_000_000_000])
    monkeypatch.setattr(train_sb3.time, "perf_counter_ns", lambda: next(timestamps))

    callback = train_sb3._build_benchmark_callback_class()()
    callback.model = SimpleNamespace(ep_info_buffer=[])
    callback._on_training_start()
    callback._on_rollout_start()
    callback._on_rollout_end()
    callback._on_training_end()

    assert callback.collection_times_s == [2.0]
    assert callback.iter_times_s == [5.0]


def test_skrl_reward_uses_episode_return_tracking(monkeypatch: pytest.MonkeyPatch):
    """Test that SKRL records its canonical total-reward metric at rollout boundaries."""
    from skrl.trainers.torch import SequentialTrainer

    class FakeEnv:
        num_agents = 1

        def step(self, actions):
            return None, torch.tensor([1.0]), None, None, {}

    class FakeAgent:
        cfg = SimpleNamespace(rollouts=2)

        def __init__(self):
            self.tracking_data = {}

        def post_interaction(self, *, timestep: int, timesteps: int) -> None:
            self.tracking_data.clear()

    def run_two_steps(trainer) -> None:
        for timestep in range(2):
            trainer.env.step(None)
            trainer.agents.tracking_data = {
                "Reward / Total reward (mean)": [10.0, 20.0],
                "Episode / Total timesteps (mean)": [5.0, 7.0],
            }
            trainer.agents.post_interaction(timestep=timestep, timesteps=2)

    monkeypatch.setattr(SequentialTrainer, "train", run_two_steps)
    timestamps = iter([1_000_000_000, 3_000_000_000, 6_000_000_000, 6_000_000_000])
    monkeypatch.setattr(train_skrl.time, "perf_counter_ns", lambda: next(timestamps))
    trainer_class = train_skrl._build_benchmark_trainer_class()
    trainer = trainer_class.__new__(trainer_class)
    trainer.env = FakeEnv()
    trainer.agents = FakeAgent()
    trainer.cfg = SimpleNamespace(timesteps=2)
    trainer.num_simultaneous_agents = 1
    trainer.collection_times_s = []
    trainer.iter_times_s = []
    trainer.iter_rewards = []
    trainer.iter_ep_lengths = []

    trainer.train()

    assert trainer.collection_times_s == [2.0]
    assert trainer.iter_times_s == [5.0]
    assert trainer.iter_rewards == [15.0]


def test_skrl_parser_rejects_unimplemented_modes():
    """Test that SKRL rejects modes which cannot emit complete benchmark metrics."""
    unsupported = [("--ml_framework", "jax"), ("--algorithm", "IPPO")]

    for option, value in unsupported:
        with pytest.raises(SystemExit):
            train_skrl._parse_args(["--task", "unused", option, value])


def test_skrl_parsers_leave_algorithm_to_canonical_config():
    """Benchmark adapters do not impose PPO when the task's canonical config may use another algorithm."""
    for adapter in (train_skrl, play_skrl):
        args, _ = adapter._parse_args(["--task", "unused"])
        assert args.agent is args.algorithm is None
