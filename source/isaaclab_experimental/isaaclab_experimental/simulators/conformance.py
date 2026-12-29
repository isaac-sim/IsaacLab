# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Conformance checks for simulator backends, to run on any backend with a task on it.

Each check takes ``make_env(num_envs, capture, seed, episode_streams=False)``, which returns an
:class:`~isaaclab_experimental.envs.MDP2RLEnv` on the backend under test, with a time limit of a few steps so that
episodes end during the checks, and raises :class:`AssertionError` on a violation::

    @pytest.mark.parametrize("check", conformance.CHECKS)
    def test_my_backend(check):
        check(make_my_env)
"""

from __future__ import annotations

from collections.abc import Callable

import torch
import warp as wp

from isaaclab.utils.warp import ProxyArray

MakeEnv = Callable[..., object]
STEPS = 24


def _actions(env, step: int) -> torch.Tensor:
    """Deterministic actions in [-1, 1], different per step and per world."""
    worlds = torch.arange(env.num_envs, device=env.device, dtype=torch.float32)[:, None]
    columns = torch.arange(env.mdp.action_dim, device=env.device, dtype=torch.float32)[None, :]
    return torch.sin(0.7 * step + 1.3 * worlds + 0.4 * columns)


def _flat(obs) -> torch.Tensor:
    """All observations of a step, (worlds, columns)."""
    parts = []
    for value in obs.values():
        parts += [v.reshape(v.shape[0], -1) for v in value.values()] if isinstance(value, dict) else [value]
    return torch.cat([p.reshape(p.shape[0], -1).float() for p in parts], dim=1)


def _fields(env) -> dict[str, torch.Tensor]:
    """Copies of every scene field, by ``entity.field``."""
    data, schema = env.simulator.scene_data, env.simulator.scene_data.schema
    return {
        f"{entity}.{field}": data.data(entity, field).torch.clone()
        for entity, entity_schema in schema.entities.items()
        for field in entity_schema.fields
    }


def _rollout(env, seed: int, steps: int = STEPS, options=None) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Observations and rewards of each step, and the number of steps at which some world's episode ended."""
    obs, _ = env.reset(seed=seed, options=options)
    observations, rewards, ended = [], [], 0
    for step in range(steps):
        obs, reward, terminated, truncated, _ = env.step(_actions(env, step))
        observations.append(_flat(obs).cpu().clone())
        rewards.append(reward.cpu().clone())
        ended += int((terminated | truncated).any())
    return torch.stack(observations), torch.stack(rewards), ended


def _evolve(env, steps: int = 3, first: int = 0) -> None:
    """Apply actions and step the simulation only, without the MDP's resets, which a step runs for every world (with
    an empty mask when no episode ends): a backend that ignores the mask would otherwise look reset all along."""
    for step in range(first, first + steps):
        env.actions.torch.copy_(_actions(env, step))
        env._simulate()


def _reset(env, mask: torch.Tensor) -> None:
    """Reset the worlds of ``mask`` through the environment's reset work, as a step's resets run."""
    for _, work in env._reset_work(ProxyArray(wp.from_torch(mask.to(env.device)))):
        work()


def check_schema_shapes(make_env: MakeEnv) -> None:
    """Every field has shape (num_envs, *sizes of its dimensions) and dtype float32, on the environment's device."""
    env = make_env(4, False, 0)
    try:
        schema = env.simulator.scene_data.schema
        assert schema.num_worlds == env.num_envs
        for entity, entity_schema in schema.entities.items():
            for field, field_schema in entity_schema.fields.items():
                value = env.simulator.scene_data.data(entity, field).torch
                expected = (env.num_envs, *(len(entity_schema.names[dim]) for dim in field_schema.dims))
                assert tuple(value.shape) == expected, f"{entity}.{field}: {tuple(value.shape)} != {expected}"
                assert value.dtype == torch.float32, f"{entity}.{field}: {value.dtype}"
                assert value.device == torch.device(env.device), f"{entity}.{field}: on {value.device}"
    finally:
        env.close()


def check_reset_only_masked(make_env: MakeEnv) -> None:
    """A simulator reset changes the fields of the masked worlds only, whatever the keys of the others; an environment
    reset also leaves their episode lengths."""
    env = make_env(6, False, 1)
    try:
        env.reset(seed=1)
        _evolve(env)
        before = _fields(env)
        mask = torch.tensor([True, False, False, True, False, True], device=env.device)
        keys = torch.randint(-(2**31), 2**31 - 1, (6,), dtype=torch.int32, device=env.device)
        env.simulator.reset(wp.from_torch(mask), wp.from_torch(keys))
        after = _fields(env)
        for name in before:
            assert torch.equal(before[name][~mask], after[name][~mask]), f"{name} changed in unmasked worlds"
        env.step(_actions(env, 0))
        _evolve(env)
        lengths = env.state.episode_length.torch.clone()
        _reset(env, mask)
        assert torch.equal(env.state.episode_length.torch[~mask], lengths[~mask])
        assert (env.state.episode_length.torch[mask] == 0).all()
    finally:
        env.close()


def check_reset_empty_mask(make_env: MakeEnv) -> None:
    """A reset of no world changes nothing."""
    env = make_env(4, False, 2)
    try:
        env.reset(seed=2)
        _evolve(env)
        before, lengths = _fields(env), env.state.episode_length.torch.clone()
        _reset(env, torch.zeros(4, dtype=torch.bool))
        after = _fields(env)
        for name in before:
            assert torch.equal(before[name], after[name]), f"{name} changed with an empty mask"
        assert torch.equal(env.state.episode_length.torch, lengths)
    finally:
        env.close()


def check_reset_full_mask(make_env: MakeEnv) -> None:
    """A reset of every world, as when all worlds time out together, restarts all of them."""
    env = make_env(4, False, 3)
    try:
        env.reset(seed=3)
        for step in range(3):
            env.step(_actions(env, step))
        _reset(env, torch.ones(4, dtype=torch.bool))
        assert (env.state.episode_length.torch == 0).all()
        obs, *_ = env.step(_actions(env, 0))
        assert torch.isfinite(_flat(obs)).all()
    finally:
        env.close()


def check_reset_restarts_state(make_env: MakeEnv) -> None:
    """A reset restarts the whole simulation of the masked worlds, hidden state included, and leaves the rest of the
    others': after a masked reset with keys K and more steps, the masked worlds match a run whose worlds all reset
    with K from the start, and the unmasked worlds match a run without the reset. Needs a deterministic backend."""
    mask = torch.tensor([True, False, True, False])
    keys = torch.tensor([1234567, -42, 987654321, 7], dtype=torch.int32)

    def run(evolve_first: bool, reset: torch.Tensor | None) -> dict[str, torch.Tensor] | None:
        env = make_env(4, False, 11)
        try:
            if not env.simulator.capabilities.deterministic:
                return None
            env.reset(seed=11)
            if evolve_first:
                _evolve(env, 4)
            if reset is not None:
                env.simulator.reset(wp.from_torch(reset.to(env.device)), wp.from_torch(keys.to(env.device)))
            _evolve(env, 5, first=100)
            return _fields(env)
        finally:
            env.close()

    reset_mid = run(True, mask)
    if reset_mid is None:
        return
    reset_first = run(False, torch.ones(4, dtype=torch.bool))
    no_reset = run(True, None)
    for name in reset_mid:
        a, b, c = (x.cpu() for x in (reset_mid[name], reset_first[name], no_reset[name]))
        assert torch.equal(a[mask], b[mask]), f"{name}: the reset did not restart the masked worlds"
        assert torch.equal(a[~mask], c[~mask]), f"{name}: the reset changed the unmasked worlds' state"
    assert any(
        not torch.equal(reset_mid[n][mask.to(reset_mid[n].device)], no_reset[n][mask.to(no_reset[n].device)])
        for n in reset_mid
    ), "the check is vacuous: resetting changed nothing observable"


def check_seed_determinism(make_env: MakeEnv) -> None:
    """The same seed and actions give the same observations and rewards, bit for bit, where the backend says so."""
    runs = []
    for _ in range(2):
        env = make_env(4, False, 5)
        try:
            if not env.simulator.capabilities.deterministic:
                return
            runs.append(_rollout(env, seed=5))
        finally:
            env.close()
    (obs_a, rew_a, ended), (obs_b, rew_b, _) = runs
    assert ended > 0, "no episode ended during the check: shorten the time limit"
    assert torch.equal(obs_a, obs_b) and torch.equal(rew_a, rew_b)


def check_episode_streams_world_independent(make_env: MakeEnv) -> None:
    """With episode streams, an episode gives the same observations in whichever world runs it, for the same
    actions: episode 5 in world 0 of one run and in world 1 of another."""
    traces = []
    for first in (5, 4):
        env = make_env(2, False, 9, episode_streams=True)
        try:
            obs, _ = env.reset(seed=9, options={"episode_number": first})
            world = 5 - first
            trace = [_flat(obs)[world].cpu().clone()]
            for step in range(3):  # within the first episode
                actions = _actions(env, step)[:1].expand(env.num_envs, -1).contiguous()  # same actions in every world
                obs, *_ = env.step(actions)
                trace.append(_flat(obs)[world].cpu().clone())
            traces.append(torch.stack(trace))
        finally:
            env.close()
    assert torch.equal(*traces)


def check_capture_matches_eager(make_env: MakeEnv) -> None:
    """Captured steps compute what eager steps compute, bit for bit, also when worlds reset inside replayed steps."""
    runs = []
    for capture in (False, True):
        env = make_env(4, capture, 7)
        try:
            runs.append(_rollout(env, seed=7))
            assert env.is_captured == capture
        finally:
            env.close()
    (obs_a, rew_a, ended), (obs_b, rew_b, _) = runs
    assert ended > 1, "no episode ended during the captured steps: shorten the time limit"
    assert torch.equal(obs_a, obs_b), (obs_a - obs_b).abs().max()
    assert torch.equal(rew_a, rew_b)


def check_claimed_zero_copy(make_env: MakeEnv) -> None:
    """Fields that a BatchedSimulator keeps as float32 on the environment's device are its own arrays."""
    from .batched import BatchedSimulator  # noqa: PLC0415

    env = make_env(4, False, 0)
    try:
        simulator = env.simulator
        if not isinstance(simulator, BatchedSimulator):
            return
        for entity, (_, fields) in simulator.entities.items():
            for name, spec in fields.items():
                view = simulator.scene_data.data(entity, name).torch
                if simulator._same(spec.storage):
                    assert view.data_ptr() == spec.storage.data_ptr(), f"{entity}.{name} is copied"
    finally:
        env.close()


CHECKS = (
    check_schema_shapes,
    check_reset_only_masked,
    check_reset_empty_mask,
    check_reset_full_mask,
    check_reset_restarts_state,
    check_seed_determinism,
    check_episode_streams_world_independent,
    check_capture_matches_eager,
    check_claimed_zero_copy,
)
CUDA_CHECKS = (check_capture_matches_eager,)
"""Checks that need CUDA."""


def run_all(make_env: MakeEnv) -> None:
    """Run every check, those that need CUDA only on a CUDA environment."""
    for check in CHECKS:
        if check in CUDA_CHECKS and not torch.cuda.is_available():
            continue
        check(make_env)
