# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""CUDA-graph capture safety for warp MDP terms.

The manager call switch runs every manager graph-captured by default
(``ManagerCallSwitch.DEFAULT_CONFIG``), so a warp MDP term that is not capture-safe is not an
edge case — it is the normal execution path. A captured graph records launch topology and
pointer values and replays them, so a term must launch a fixed dim, touch only buffers that
were allocated before capture and never move, and do all of its work in kernels: host-side
Python between launches is simply not replayed.

Capture-and-replay alone cannot prove that. Replaying against unchanged memory re-reads the
same still-valid bytes, so a term that baked a stale pointer or a stale scalar still looks
correct. Every term here is therefore captured, then has its input buffers overwritten
**in place**, then replayed, and the result is compared against the stable implementation on
the *new* data.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable
from functools import partial
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import warp as wp

wp.init()
pytestmark = pytest.mark.skipif(not wp.is_cuda_available(), reason="CUDA device required")

import isaaclab_experimental.deprecated.envs.mdp.rewards as warp_rew
import isaaclab_experimental.deprecated.envs.mdp.terminations as warp_term
import isaaclab_tasks_experimental.deprecated.core.locomotion.mdp.rewards as warp_loco_rew
import isaaclab_tasks_experimental.deprecated.core.velocity.mdp.rewards as warp_velocity_rew
from parity_helpers import (
    DEVICE,
    NUM_BODIES,
    NUM_ENVS,
    MockArticulation,
    MockArticulationData,
    MockCommandManager,
    MockPoseCommandManager,
    MockScene,
    MockSensorCfg,
    MockTerminationManager,
    assert_close,
    assert_equal,
    copy_np_to_wp,
    make_pose_command_term,
    mutate_body_data,
    proxy_array,
)

import isaaclab.envs.mdp.rewards as stable_rew
import isaaclab.envs.mdp.terminations as stable_term
from isaaclab.managers.manager_term_cfg import RewardTermCfg, TerminationTermCfg

import isaaclab_tasks.core.velocity.mdp.rewards as stable_velocity_rew


@dataclasses.dataclass(frozen=True)
class CaptureCase:
    """One term, wired up and ready to be captured.

    Attributes:
        warp_fn: The warp term, already instantiated when it is a class term.
        stable_fn: The stable counterpart, called as ``stable_fn(stable_env, **params)``.
        warp_env: Environment passed to the warp term.
        stable_env: Environment passed to the stable term; may be the same object.
        params: Term parameters forwarded to both sides.
        mutate: Overwrites every input buffer in place, so replay sees new values.
        after_replay: Asserts the term's side effects landed during replay, given the replayed
            output. A term whose stateful write moved to host code would pass the output
            comparison and fail here.
    """

    warp_fn: Callable
    stable_fn: Callable
    warp_env: object
    stable_env: object
    params: dict
    mutate: Callable[[], None]
    after_replay: Callable[[torch.Tensor], None] | None = None


@dataclasses.dataclass(frozen=True)
class CaptureSpec:
    """Declares how to exercise one warp MDP term under capture.

    Attributes:
        name: The term's ``__name__``, used as the test id.
        modality: ``"reward"`` (float32 output) or ``"termination"`` (bool output).
        build: Builds a fresh :class:`CaptureCase`; called once per test.
    """

    name: str
    modality: str
    build: Callable[[], CaptureCase]
    expect_nonzero: bool = True
    """Whether the mutated inputs should produce a non-zero expectation.

    Guards against a comparison that holds trivially. Set ``False`` only for terms whose
    output is a constant by design, such as a pure-metric term that writes zeros.
    """


# ---------------------------------------------------------------------------
# Case builders
# ---------------------------------------------------------------------------


def _build_is_terminated_term() -> CaptureCase:
    """A reward term reading the termination manager's per-term done columns."""
    manager = MockTerminationManager()
    manager.term_dones[::3] = True
    manager.time_outs[:] = manager.term_dones[:, -1]
    env = SimpleNamespace(termination_manager=manager, num_envs=NUM_ENVS, device=DEVICE)
    params = {"term_keys": ["success", "fell_over"]}

    def mutate() -> None:
        rng = np.random.RandomState(404)
        fresh = torch.tensor(rng.rand(NUM_ENVS, len(manager.active_terms)) < 0.6, device=DEVICE)
        manager.term_dones[:] = fresh
        manager.time_outs[:] = fresh[:, -1]
        wp.synchronize()

    return CaptureCase(
        warp_fn=warp_rew.is_terminated_term(
            RewardTermCfg(func=warp_rew.is_terminated_term, weight=1.0, params=params), env
        ),
        stable_fn=stable_rew.is_terminated_term(
            RewardTermCfg(func=stable_rew.is_terminated_term, weight=1.0, params=params), env
        ),
        warp_env=env,
        stable_env=env,
        params=params,
        mutate=mutate,
    )


def _build_pose_command_success() -> CaptureCase:
    """A termination term reading articulation buffers plus a cached command view."""
    art_data = MockArticulationData(num_bodies=NUM_BODIES)
    scene = MockScene(
        {"robot": MockArticulation(art_data, num_bodies=NUM_BODIES)},
        wp.array(np.zeros((NUM_ENVS, 3), dtype=np.float32), dtype=wp.vec3f, device=DEVICE),
    )
    command = make_pose_command_term(scene["robot"])
    env = SimpleNamespace(
        scene=scene,
        command_manager=MockPoseCommandManager(command),
        num_envs=NUM_ENVS,
        device=DEVICE,
    )
    params = {"command_name": "ee_pose"}

    def mutate() -> None:
        # both the articulation state and the command buffer move, so a stale view of either
        # (the term caches a warp alias of the command tensor at init) shows up on replay
        mutate_body_data(art_data)
        fresh = make_pose_command_term(scene["robot"], seed=505)
        command.pose_command_b[:] = fresh.pose_command_b
        # cleared so the replay has to rewrite it: the sticky write lives in the kernel, and a
        # host-side equivalent would simply not run on replay
        command._succeeded.zero_()
        wp.synchronize()

    def after_replay(out_torch) -> None:
        assert_equal(command._succeeded, out_torch)

    return CaptureCase(
        after_replay=after_replay,
        warp_fn=warp_term.pose_command_success(
            TerminationTermCfg(func=warp_term.pose_command_success, params=params), env
        ),
        stable_fn=stable_term.pose_command_success,
        warp_env=env,
        stable_env=env,
        params=params,
        mutate=mutate,
    )


def _build_terminated_penalty() -> CaptureCase:
    """A reward term reading the termination manager's aggregate terminated flag."""
    manager = MockTerminationManager()
    manager.terminated[::4] = True
    env = SimpleNamespace(termination_manager=manager, num_envs=NUM_ENVS, device=DEVICE, step_dt=0.02)

    def mutate() -> None:
        rng = np.random.RandomState(606)
        manager.terminated[:] = torch.tensor(rng.rand(NUM_ENVS) < 0.5, device=DEVICE)
        wp.synchronize()

    return CaptureCase(
        warp_fn=warp_loco_rew.terminated_penalty,
        stable_fn=stable_rew.terminated_penalty,
        warp_env=env,
        stable_env=env,
        params={},
        mutate=mutate,
    )


def _build_survival_success_rate() -> CaptureCase:
    """A pure-metric reward term: the output is zeros, the work happens on reset."""
    manager = MockTerminationManager()
    env = SimpleNamespace(termination_manager=manager, num_envs=NUM_ENVS, device=DEVICE, step_dt=0.02)
    cfg = RewardTermCfg(func=warp_loco_rew.survival_success_rate, weight=0.0, params={})

    def mutate() -> None:
        manager.time_outs[:] = True
        wp.synchronize()

    return CaptureCase(
        warp_fn=warp_loco_rew.survival_success_rate(cfg, env),
        stable_fn=stable_rew.survival_success_rate(
            RewardTermCfg(func=stable_rew.survival_success_rate, weight=0.0, params={}), env
        ),
        warp_env=env,
        stable_env=env,
        params={},
        mutate=mutate,
    )


def _build_base_height_l2(terrain: bool) -> CaptureCase:
    art_data = MockArticulationData(num_bodies=NUM_BODIES)
    hits = np.random.default_rng(17).normal(size=(NUM_ENVS, 4, 3)).astype(np.float32)
    hits[::2, 0, 2] = np.inf
    hits[::3, 1, 2] = -np.inf
    hits[::5, :, 2] = np.nan  # No finite hits: use the flat-ground target.
    ray_hits = proxy_array(hits, dtype=wp.vec3f, device=DEVICE)
    scene = {
        "robot": MockArticulation(art_data),
        "height_scanner": SimpleNamespace(data=SimpleNamespace(ray_hits_w=ray_hits)),
    }
    env = SimpleNamespace(scene=scene, num_envs=NUM_ENVS, device=DEVICE)
    params = dict(target_height=0.35, sensor_cfg=MockSensorCfg("height_scanner") if terrain else None)

    def mutate():
        mutate_body_data(art_data)
        copy_np_to_wp(ray_hits, hits + 0.3)

    return CaptureCase(warp_rew.base_height_l2, stable_rew.base_height_l2, env, env, params, mutate)


def _build_feet_air_time_variance(body_ids=(0, 2)) -> CaptureCase:
    rng = np.random.default_rng(23)
    air = rng.uniform(0.0, 1.0, (NUM_ENVS, NUM_BODIES)).astype(np.float32)
    contact = rng.uniform(0.0, 1.0, air.shape).astype(np.float32)
    data = SimpleNamespace(
        last_air_time=proxy_array(air, device=DEVICE), last_contact_time=proxy_array(contact, device=DEVICE)
    )
    scene = SimpleNamespace(sensors={"contact_sensor": SimpleNamespace(data=data)})
    command = torch.tensor(rng.normal(size=(NUM_ENVS, 3)), dtype=torch.float32, device=DEVICE)
    command[::2, :2] = 0.0  # Yaw-only commands must not incur this penalty.
    command[1, :2] = torch.tensor([0.06, 0.07], device=DEVICE)
    env = SimpleNamespace(
        scene=scene, command_manager=MockCommandManager(command, None), num_envs=NUM_ENVS, device=DEVICE
    )
    params = dict(command_name="vel", sensor_cfg=MockSensorCfg(body_ids=list(body_ids)), max_time=0.5)

    def mutate():
        copy_np_to_wp(data.last_air_time, 1.0 - air)
        copy_np_to_wp(data.last_contact_time, 1.0 - contact)
        command.copy_(command.roll(1, dims=0))

    return CaptureCase(
        warp_velocity_rew.feet_air_time_variance, stable_velocity_rew.feet_air_time_variance, env, env, params, mutate
    )


CAPTURE_SPECS: list[CaptureSpec] = [
    CaptureSpec("is_terminated_term", "reward", _build_is_terminated_term),
    CaptureSpec("pose_command_success", "termination", _build_pose_command_success),
    CaptureSpec("terminated_penalty", "reward", _build_terminated_penalty),
    CaptureSpec("survival_success_rate", "reward", _build_survival_success_rate, expect_nonzero=False),
    CaptureSpec("base_height_l2", "reward", partial(_build_base_height_l2, terrain=False)),
    CaptureSpec("base_height_l2", "reward", partial(_build_base_height_l2, terrain=True)),
    CaptureSpec("feet_air_time_variance", "reward", _build_feet_air_time_variance),
]


@pytest.mark.parametrize("spec", CAPTURE_SPECS, ids=lambda spec: spec.name)
def test_term_is_capture_safe(spec: CaptureSpec):
    """Capture the term, overwrite its inputs in place, replay, and match stable on the new data."""
    case = spec.build()
    dtype = wp.float32 if spec.modality == "reward" else wp.bool
    out = wp.zeros((NUM_ENVS,), dtype=dtype, device=DEVICE)

    case.warp_fn(case.warp_env, out, **case.params)  # warm-up outside the capture
    with wp.ScopedCapture() as capture:
        case.warp_fn(case.warp_env, out, **case.params)

    case.mutate()
    wp.capture_launch(capture.graph)
    actual = wp.to_torch(out).clone()

    # Side effects are checked before the stable reference runs. The stable terms write the same
    # shared state they are being compared against — ``compute_success`` ORs into the command's
    # sticky buffer — so calling the reference first would repair exactly what this asserts.
    if case.after_replay is not None:
        case.after_replay(actual)

    expected = case.stable_fn(case.stable_env, **case.params)
    if spec.modality == "reward":
        assert_close(actual, expected)
    else:
        assert_equal(actual, expected)
    if spec.expect_nonzero:
        assert expected.any(), "mutated inputs produced a degenerate expectation; the replay proves little"


def test_feet_air_time_variance_requires_two_feet():
    case = _build_feet_air_time_variance(body_ids=[0])
    with pytest.raises(RuntimeError, match="at least two bodies"):
        case.stable_fn(case.stable_env, **case.params)
    with pytest.raises(RuntimeError, match="at least two bodies"):
        case.warp_fn(case.warp_env, wp.empty(NUM_ENVS, dtype=wp.float32, device=DEVICE), **case.params)


def test_survival_success_rate_reset_is_capture_safe():
    """The metric is produced by ``reset()``, not ``__call__``, so capture it separately.

    ``__call__`` writes constant zeros; capturing only that would leave the counting kernels
    and the persistent metric view unexercised, and a host-side ``.item()`` readback — which is
    what the stable term does and what cannot survive capture — would go unnoticed.
    """
    manager = MockTerminationManager()
    env = SimpleNamespace(termination_manager=manager, num_envs=NUM_ENVS, device=DEVICE, step_dt=0.02)
    term = warp_loco_rew.survival_success_rate(
        RewardTermCfg(func=warp_loco_rew.survival_success_rate, weight=0.0, params={}), env
    )
    env_mask = wp.array(np.ones(NUM_ENVS, dtype=bool), dtype=wp.bool, device=DEVICE)
    metric = term.reset(env_mask)["Metrics/success_rate"]

    manager.time_outs[:] = False
    manager.time_outs[: NUM_ENVS // 4] = True
    term.reset(env_mask)  # warm-up outside the capture
    with wp.ScopedCapture() as capture:
        term.reset(env_mask)

    # a different survival fraction must show up through the same persistent view on replay
    manager.time_outs[:] = False
    manager.time_outs[: NUM_ENVS // 2] = True
    wp.synchronize()
    wp.capture_launch(capture.graph)
    wp.synchronize()

    assert metric.item() == pytest.approx(0.5), "replayed reset did not recompute the metric on device"


def test_survival_success_rate_reports_nan_for_an_empty_reset():
    """An empty selection must not publish a real 0% sample; stable's mean of nothing is NaN."""
    manager = MockTerminationManager()
    env = SimpleNamespace(termination_manager=manager, num_envs=NUM_ENVS, device=DEVICE, step_dt=0.02)
    term = warp_loco_rew.survival_success_rate(
        RewardTermCfg(func=warp_loco_rew.survival_success_rate, weight=0.0, params={}), env
    )
    empty = wp.array(np.zeros(NUM_ENVS, dtype=bool), dtype=wp.bool, device=DEVICE)

    metric = term.reset(empty)["Metrics/success_rate"]
    wp.synchronize()

    expected = torch.tensor([], device=DEVICE).mean()
    assert torch.isnan(metric) == torch.isnan(expected), "empty reset must match the stable empty-mean result"
