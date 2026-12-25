# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The simulator backend conformance checks, on the reference backends."""

import dataclasses

import pytest
import torch
from isaaclab_experimental import mdp2
from isaaclab_experimental.envs import MDP2RLEnv, MDP2RLEnvCfg
from isaaclab_experimental.mdp2 import mdp
from isaaclab_experimental.simulators import AnalyticSimulatorCfg, conformance
from test_batched import CounterCfg, counter, everything
from test_simulator_env import point_mass_task

DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"


def analytic_env(num_envs: int, capture: bool, seed: int, episode_streams: bool = False) -> MDP2RLEnv:
    cfg = MDP2RLEnvCfg(
        simulator=AnalyticSimulatorCfg(num_envs=num_envs, physics_dt=0.01, device=DEVICE),
        decimation=2,
        task=point_mass_task(episode_length_s=0.1),
        capture=capture,
        seed=seed,
        episode_streams=episode_streams,
    )
    return MDP2RLEnv(cfg)


def counter_env(num_envs: int, capture: bool, seed: int, episode_streams: bool = False) -> MDP2RLEnv:
    task = mdp2.TaskCfg(
        actions={"rate": mdp2.DirectAction(counter.rate, scale=1.0)},
        observations={
            "policy": {
                "count": mdp2.Observation(mdp.joint_pos, inputs={"joint_pos": counter.count, "joint_ids": everything})
            }
        },
        rewards={
            "small": mdp2.Reward(
                mdp.joint_pos_target_l2,
                inputs={"joint_pos": counter.count, "joint_ids": everything},
                params={"target": 0.0},
                weight=-1.0,
            )
        },
        terminations={"time_out": mdp2.TimeLimit(episode_length_s=0.1)},
    )
    sim = CounterCfg(num_envs=num_envs, physics_dt=0.01, device=DEVICE)
    return MDP2RLEnv(
        MDP2RLEnvCfg(
            simulator=sim, decimation=2, task=task, capture=capture, seed=seed, episode_streams=episode_streams
        )
    )


BACKENDS = {"analytic": analytic_env, "counter": counter_env}


@pytest.mark.parametrize("check", conformance.CHECKS, ids=lambda check: check.__name__)
@pytest.mark.parametrize("backend", list(BACKENDS))
def test_conformance(backend, check):
    if check in conformance.CUDA_CHECKS and not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    check(BACKENDS[backend])


class ResetsEverything(CounterCfg().class_type):
    """Broken: resets every world, whatever the mask."""

    def reset_worlds(self, mask, keys):
        super().reset_worlds(torch.ones_like(mask), keys)


class SeedsFromHost(CounterCfg().class_type):
    """Broken: draws its episode starts from the host RNG instead of the scene keys."""

    def reset_worlds(self, mask, keys):
        super().reset_worlds(mask, torch.randint(0, 100, keys.shape, dtype=torch.int32, device=keys.device))


class ResetsNothing(CounterCfg().class_type):
    """Broken: its reset does nothing."""

    def reset_worlds(self, mask, keys):
        pass


class HiddenStateIgnoresMask(CounterCfg().class_type):
    """Broken: a hidden gain, not exposed as a field, restarts in every world at any reset."""

    def declare(self):
        entities = super().declare()
        self.gain = torch.ones(self.num_envs, 1, dtype=torch.float64, device=self.sim_device)
        return entities

    def step(self, substeps):
        self.count += self.rate.double() * substeps * self.gain
        self.gain += 0.1 * substeps

    def reset_worlds(self, mask, keys):
        super().reset_worlds(mask, keys)
        self.gain.fill_(1.0)


def broken_env(class_type):
    def make(num_envs, capture, seed, episode_streams=False):
        env_cfg = counter_env(1, False, 0).cfg
        sim = dataclasses.replace(env_cfg.simulator, num_envs=num_envs, class_type=class_type)
        return MDP2RLEnv(
            dataclasses.replace(env_cfg, simulator=sim, capture=capture, seed=seed, episode_streams=episode_streams)
        )

    return make


@pytest.mark.parametrize(
    ("broken", "check"),
    [
        (ResetsEverything, conformance.check_reset_only_masked),
        (ResetsEverything, conformance.check_reset_empty_mask),
        (SeedsFromHost, conformance.check_episode_streams_world_independent),
        (ResetsNothing, conformance.check_reset_restarts_state),
        (HiddenStateIgnoresMask, conformance.check_reset_restarts_state),
    ],
    ids=[
        "reset-ignores-mask",
        "empty-reset-ignores-mask",
        "host-rng-episode-streams",
        "reset-does-nothing",
        "hidden-state-ignores-mask",
    ],
)
def test_checks_catch_broken_backends(broken, check):
    with pytest.raises(AssertionError):
        check(broken_env(broken))
