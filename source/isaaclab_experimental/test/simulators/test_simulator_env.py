# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""MDP2 environments on a simulator backend: no SimulationContext, no USD stage."""

import pytest
import torch
import warp as wp
from isaaclab_experimental import mdp2
from isaaclab_experimental.envs import MDP2RLEnv, MDP2RLEnvCfg
from isaaclab_experimental.mdp2 import mdp
from isaaclab_experimental.simulators import AnalyticSimulatorCfg

DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"
robot = mdp2.Entity("robot")
joints = robot.joints(".*")


def point_mass_task(episode_length_s: float = 1.0) -> mdp2.TaskCfg:
    return mdp2.TaskCfg(
        actions={"effort": mdp2.DirectAction(robot.joint_effort_target, subset=joints, scale=1.0)},
        observations={
            "policy": {
                "pos": mdp2.Observation(mdp.joint_pos, inputs={"joint_pos": robot.joint_pos, "joint_ids": joints}),
                "vel": mdp2.Observation(mdp.joint_vel, inputs={"joint_vel": robot.joint_vel, "joint_ids": joints}),
            }
        },
        rewards={
            "stay": mdp2.Reward(
                mdp.joint_pos_target_l2,
                inputs={"joint_pos": robot.joint_pos, "joint_ids": joints},
                params={"target": 0.0},
                weight=-1.0,
            )
        },
        terminations={"time_out": mdp2.TimeLimit(episode_length_s=episode_length_s)},
    )


def make_env(num_envs: int = 8, capture: bool = True, simulator=None, episode_length_s: float = 1.0) -> MDP2RLEnv:
    cfg = MDP2RLEnvCfg(
        simulator=simulator or AnalyticSimulatorCfg(num_envs=num_envs, physics_dt=0.01, device=DEVICE),
        decimation=2,
        task=point_mass_task(episode_length_s),
        capture=capture,
        seed=3,
    )
    return MDP2RLEnv(cfg)


def test_env_runs_without_simulation_context():
    from isaaclab.sim import SimulationContext

    env = make_env()
    try:
        assert SimulationContext.instance() is None
        obs, _ = env.reset()
        assert obs["policy"].shape == (8, 2)
        for _ in range(5):
            obs, rew, term, trunc, _ = env.step(torch.ones(8, 1, device=DEVICE))
        assert rew.shape == (8,) and torch.isfinite(rew).all()
        assert env.step_dt == pytest.approx(0.02)
        # semi-implicit Euler, effort 1, dt 0.01, 10 substeps: x = dt^2 * (1 + 2 + ... + 10)
        torch.testing.assert_close(obs["policy"][:, 0], torch.full((8,), 1e-4 * 55, device=DEVICE))
    finally:
        env.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="capture needs CUDA")
def test_captured_matches_eager():
    actions = [torch.full((8, 1), 0.1 * (i + 1), device=DEVICE) for i in range(60)]
    traces = []
    for capture in (False, True):
        env = make_env(capture=capture)
        try:
            env.reset(seed=3)
            traces.append(torch.stack([env.step(a)[0]["policy"].clone() for a in actions]))
            assert env.is_captured == capture
        finally:
            env.close()
    torch.testing.assert_close(traces[0], traces[1], rtol=0, atol=0)


class KeyRecordingBackend(AnalyticSimulatorCfg.class_type):
    """The analytic backend, recording the keys of each reset."""

    def __init__(self, cfg, decimation):
        super().__init__(cfg, decimation)
        self.resets: list[tuple[torch.Tensor, torch.Tensor | None]] = []

    def reset(self, mask, keys):
        super().reset(mask, keys)
        self.resets.append((wp.to_torch(mask).clone(), None if keys is None else wp.to_torch(keys).clone()))


def test_backend_receives_scene_keys():
    simulator = AnalyticSimulatorCfg(num_envs=4, physics_dt=0.01, device=DEVICE)
    simulator.class_type = KeyRecordingBackend
    env = make_env(num_envs=4, capture=False, simulator=simulator, episode_length_s=0.04)
    try:
        env.reset(seed=11)
        for _ in range(6):
            env.step(torch.zeros(4, 1, device=DEVICE))
        resets = env.simulator.resets
        assert len(resets) >= 3
        for mask, keys in resets:
            assert keys is not None and keys.dtype == torch.int32 and keys.shape == (4,)
        # The time limit of 2 steps resets every world every other step: each reset brings new keys.
        assert not torch.equal(resets[1][1], resets[2][1])
    finally:
        env.close()
