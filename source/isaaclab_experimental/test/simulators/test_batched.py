# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""BatchedSimulator: views of the simulator's own state, masks and keys, and simulators on another device."""

import pytest
import torch
from isaaclab_experimental import mdp2
from isaaclab_experimental.envs import MDP2RLEnv, MDP2RLEnvCfg, SimulatorCfg
from isaaclab_experimental.mdp2 import mdp
from isaaclab_experimental.simulators import BatchedSimulator, FieldSpec

from isaaclab.utils import configclass

CUDA = torch.cuda.is_available()
DEVICE = "cuda:0" if CUDA else "cpu"


class CounterSimulator(BatchedSimulator):
    """Per world, a float64 count that grows by a float32 rate per physics step; a reset sets it to the key mod 100."""

    def declare(self):
        device = self.sim_device
        self.count = torch.zeros(self.num_envs, 1, dtype=torch.float64, device=device)
        self.rate = torch.zeros(self.num_envs, 1, dtype=torch.float32, device=device)
        fields = {
            "count": FieldSpec(self.count, mdp2.FieldSchema(("c",))),
            "rate": FieldSpec(self.rate, mdp2.FieldSchema(("c",), writable=True)),
        }
        return {"counter": ({"c": ("n",)}, fields)}

    def step(self, substeps):
        self.count += self.rate.double() * substeps

    def reset_worlds(self, mask, keys):
        mask = torch.as_tensor(mask, device=self.sim_device)
        keys = None if keys is None else torch.as_tensor(keys, device=self.sim_device)
        start = torch.zeros_like(self.count) if keys is None else (keys.double() % 100.0)[:, None]
        self.count.copy_(torch.where(mask[:, None], start, self.count))


class HostResetCounter(CounterSimulator):
    reset_input = "host"


@configclass
class CounterCfg(SimulatorCfg):
    class_type: type = CounterSimulator
    sim_device: str | None = None


counter = mdp2.Entity("counter")
everything = mdp2.SubsetSelector("counter", "c", (".*",))


def counter_env(sim_device=None, device=DEVICE, capture=True, num_envs=6, class_type=CounterSimulator):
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
    sim = CounterCfg(num_envs=num_envs, physics_dt=0.01, device=device, sim_device=sim_device, class_type=class_type)
    return MDP2RLEnv(MDP2RLEnvCfg(simulator=sim, decimation=2, task=task, capture=capture, seed=4))


def test_views_zero_copy_and_mirrors():
    backend = CounterSimulator(CounterCfg(num_envs=4, physics_dt=0.01, device=DEVICE), 3)
    assert backend.decimation == 3  # subclasses size streams and fused steps with it
    rate, count = (backend.scene_data.data("counter", name).torch for name in ("rate", "count"))
    assert rate.data_ptr() == backend.rate.data_ptr()  # float32 on the env device: the simulator's own array
    assert count.dtype == torch.float32 and count.data_ptr() != backend.count.data_ptr()  # float64: mirrored
    rate.fill_(2.0)
    backend.simulate(lambda: None)  # A control step of 3 physics steps
    assert backend.count.tolist() == [[6.0]] * 4 and count.tolist() == [[6.0]] * 4


class FusedCounter(CounterSimulator):
    """Steps a whole control step in one call, recording the physics steps of each call."""

    fuses_substeps = True

    def step(self, substeps):
        self.calls = [*getattr(self, "calls", []), substeps]
        super().step(substeps)


def test_fused_substeps_step_once_per_control_step():
    fused = FusedCounter(CounterCfg(num_envs=2, physics_dt=0.01, device=DEVICE), 3)
    fused.scene_data.data("counter", "rate").torch.fill_(2.0)
    fused.simulate(lambda: None)
    assert fused.calls == [3] and fused.count.tolist() == [[6.0]] * 2


def test_reset_gets_mask_and_keys():
    import warp as wp

    backend = CounterSimulator(CounterCfg(num_envs=4, physics_dt=0.01, device=DEVICE), 2)
    backend.count.fill_(7.0)
    mask = wp.from_torch(torch.tensor([True, False, True, False], device=DEVICE))
    keys = wp.from_torch(torch.tensor([101, 102, 103, 104], dtype=torch.int32, device=DEVICE))
    backend.reset(mask, keys)
    assert backend.count[:, 0].tolist() == [1.0, 7.0, 3.0, 7.0]
    assert backend.scene_data.data("counter", "count").torch[:, 0].tolist() == [1.0, 7.0, 3.0, 7.0]


def test_capabilities():
    same = CounterSimulator(CounterCfg(num_envs=2, physics_dt=0.01, device=DEVICE), 2).capabilities
    host = HostResetCounter(CounterCfg(num_envs=2, physics_dt=0.01, device=DEVICE), 2).capabilities
    assert same.step_capturable == CUDA and same.reset_capturable == CUDA
    assert host.step_capturable == CUDA and not host.reset_capturable
    if CUDA:
        other = CounterSimulator(CounterCfg(num_envs=2, physics_dt=0.01, device=DEVICE, sim_device="cpu"), 2)
        assert not other.capabilities.step_capturable and not other.capabilities.reset_capturable


def rollout(env, steps=40):
    obs, _ = env.reset(seed=4)
    trace = []
    for i in range(steps):
        obs = env.step(torch.full((env.num_envs, 1), 0.5 + 0.1 * (i % 3), device=env.device))[0]
        trace.append(obs["policy"].cpu().clone())
    return torch.stack(trace)


@pytest.mark.skipif(not CUDA, reason="needs CUDA")
def test_captured_equals_eager():
    traces = []
    for capture in (False, True):
        env = counter_env(capture=capture)
        try:
            traces.append(rollout(env))
            assert env.is_captured == capture
        finally:
            env.close()
    assert torch.equal(*traces)


@pytest.mark.skipif(not CUDA, reason="needs CUDA")
def test_cpu_simulator_gpu_env():
    traces = []
    for sim_device, device in (("cpu", "cuda:0"), (None, "cpu")):
        env = counter_env(sim_device=sim_device, device=device)
        try:
            assert not env.simulator.capabilities.step_capturable
            traces.append(rollout(env))
        finally:
            env.close()
    assert torch.equal(*traces)


@pytest.mark.skipif(not CUDA, reason="needs CUDA")
def test_host_reset_runs_between_graphs():
    traces = []
    for class_type in (CounterSimulator, HostResetCounter):
        env = counter_env(class_type=class_type)
        try:
            traces.append(rollout(env))
        finally:
            env.close()
    assert torch.equal(*traces)


class Float64State(BatchedSimulator):
    """A writable float64 state that the simulation integrates by 1e-9 per physics step from 1.0."""

    def declare(self):
        self.x = torch.ones(self.num_envs, 1, dtype=torch.float64, device=self.sim_device)
        return {"body": ({"c": ("n",)}, {"x": FieldSpec(self.x, mdp2.FieldSchema(("c",), writable=True))})}

    def step(self, substeps):
        self.x += 1e-9 * substeps

    def reset_worlds(self, mask, keys):
        self.x.copy_(torch.where(torch.as_tensor(mask, device=self.sim_device)[:, None], 1.0, self.x))


def test_writable_float64_state_keeps_its_precision():
    """Mirrors push only what the MDP wrote: unwritten float64 state is not rounded to float32 each step."""
    backend = Float64State(CounterCfg(num_envs=3, physics_dt=0.01, device=DEVICE), 1)
    for _ in range(100):
        backend.simulate(lambda: None)
    expected = torch.tensor(1.0, dtype=torch.float64)
    for _ in range(100):
        expected = expected + 1e-9
    assert torch.equal(backend.x.cpu(), expected.expand(3, 1))


def test_mdp_writes_reach_float64_state():
    """What the MDP writes into a mirror, by actions or at commits, reaches the storage, only where it wrote."""
    import warp as wp

    backend = Float64State(CounterCfg(num_envs=3, physics_dt=0.01, device=DEVICE), 1)
    view = backend.scene_data.data("body", "x").torch
    view[1] = 5.0  # an event writes world 1
    backend.scene_data.commit(wp.from_torch(torch.tensor([False, True, False], device=DEVICE)), [])
    assert backend.x[:, 0].tolist() == [1.0, 5.0, 1.0]
    view[2] = 7.0  # an action writes world 2 before a step
    backend.simulate(lambda: None)
    assert backend.x[:, 0].tolist() == [1.0 + 1e-9, 5.0 + 1e-9, 7.0 + 1e-9]
