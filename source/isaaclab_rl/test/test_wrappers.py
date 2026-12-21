# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Integration tests for reinforcement learning environment wrappers."""

from collections import Counter
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import pytest
import torch
from tensordict import TensorDict

pytestmark = pytest.mark.integration

_NUM_ENVS = 2
_EPISODE_STEPS = 3


def _wrap_env(library: str, env: Any, device: str | None = None) -> Any:
    if library == "rsl_rl":
        from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper

        return RslRlVecEnvWrapper(env)
    if library == "rl_games":
        from isaaclab_rl.rl_games import RlGamesVecEnvWrapper

        return RlGamesVecEnvWrapper(env, "cuda:0", 100, 100)
    if library == "sb3":
        from isaaclab_rl.sb3 import Sb3VecEnvWrapper

        return Sb3VecEnvWrapper(env)
    if library == "skrl":
        from isaaclab_rl.skrl import SkrlVecEnvWrapper

        return SkrlVecEnvWrapper(env)
    if library == "torchrl":
        pytest.importorskip("torchrl")
        from isaaclab_rl.torchrl import IsaacLabTorchRLWrapper

        return IsaacLabTorchRLWrapper(env, device=device)
    raise ValueError(f"Unsupported RL library: {library}")


@pytest.fixture
def raw_env(library: str, task: str, finite_horizon: bool, compute_final_obs: bool) -> Iterator[Any]:
    import gymnasium as gym
    from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg

    from isaaclab.app import launch_simulation

    import isaaclab_tasks  # noqa: F401
    from isaaclab_tasks.utils.parse_cfg import parse_env_cfg

    cfg = parse_env_cfg(task, device="cuda:0", num_envs=_NUM_ENVS)
    cfg.sim.physics = NewtonCfg(solver_cfg=MJWarpSolverCfg())
    cfg.episode_length_s = _EPISODE_STEPS * cfg.decimation * cfg.sim.dt
    cfg.seed = 42
    cfg.is_finite_horizon = finite_horizon
    cfg.compute_final_obs = compute_final_obs
    if library in ("rsl_rl", "rl_games", "sb3") and task == "Isaac-Cartpole" and not finite_horizon:
        from isaaclab.managers import TerminationTermCfg

        def simultaneous_failure(env: Any) -> torch.Tensor:
            return (env.episode_length_buf >= _EPISODE_STEPS) & (torch.arange(env.num_envs, device=env.device) == 0)

        cfg.terminations.simultaneous_failure = TerminationTermCfg(func=simultaneous_failure)
    with launch_simulation(cfg):
        env = gym.make(task, cfg=cfg)
        try:
            yield env
        finally:
            env.close()


# Only the RSL-RL wrapper branches on manager-based vs direct envs, so the task rotates across rows
# instead of crossing every library.
@pytest.mark.parametrize(
    ("library", "finite_horizon", "task", "wrapper_device", "compute_final_obs"),
    [
        ("rsl_rl", False, "Isaac-Cartpole", None, False),
        ("rsl_rl", True, "Isaac-Cartpole-Direct", None, True),
        ("rl_games", False, "Isaac-Cartpole", None, False),
        ("sb3", False, "Isaac-Cartpole", None, False),
        ("sb3", True, "Isaac-Cartpole-Direct", None, False),
        ("skrl", False, "Isaac-Cartpole-Direct", None, False),
        ("torchrl", False, "Isaac-Cartpole", None, True),
        ("torchrl", True, "Isaac-Cartpole-Direct", "cpu", True),
        ("torchrl", False, "Isaac-Cartpole", "cpu", False),
    ],
)
def test_wrapper_reset_step_and_timeout(
    library: str, finite_horizon: bool, task: str, wrapper_device: str | None, compute_final_obs: bool, raw_env: Any
) -> None:
    if library == "sb3":
        assert not raw_env.unwrapped.single_action_space.is_bounded("both")
    env = _wrap_env(library, raw_env, device=wrapper_device)
    if library == "sb3":
        env.fast_variant = not finite_horizon
        # SB3 sees normalized bounds without modifying the underlying environment.
        np.testing.assert_array_equal(env.action_space.low, -1.0)
        np.testing.assert_array_equal(env.action_space.high, 1.0)
        assert not raw_env.unwrapped.single_action_space.is_bounded("both")
    _assert_finite(env.reset())
    if library == "torchrl":
        from torchrl.envs.utils import check_env_specs

        check_env_specs(env)
        with torch.inference_mode():
            rollout = env.rollout(_EPISODE_STEPS + 1, break_when_any_done=False)
        for value in rollout.values(include_nested=True, leaves_only=True):
            assert value.device == env.device
        _assert_finite(rollout.exclude(("next", "policy")))
        rewards = rollout["next", "reward"]
        dones = rollout["next", "done"]
        assert rewards.shape[:2] == dones.shape[:2] == (_NUM_ENVS, _EPISODE_STEPS + 1)
        assert torch.equal(dones, rollout["next", "terminated"] | rollout["next", "truncated"])
        assert bool(dones.any()), "The short episode must exercise automatic reset"
        assert bool(rollout["next", "truncated"].any()) is not finite_horizon
        next_obs = rollout["next", "policy"]
        if compute_final_obs:
            _assert_finite(next_obs)
        else:
            assert torch.equal(torch.isnan(next_obs), dones.expand_as(next_obs))
            _assert_finite(next_obs[~dones.squeeze(-1)])
        return
    if library == "rsl_rl":
        _assert_observation_buffer(env)
    saw_done = False
    with torch.inference_mode():
        for step in range(_EPISODE_STEPS + 1):
            actions = torch.zeros((_NUM_ENVS, 1), device=raw_env.unwrapped.device)
            transition = env.step(actions.cpu().numpy() if library == "sb3" else actions)
            _assert_finite(transition)
            _, rewards, dones, *extras = transition
            assert rewards.shape[0] == dones.shape[0] == _NUM_ENVS
            if library == "skrl":
                dones = dones | extras[0]
            saw_done |= bool(dones.any())
            if library == "rsl_rl":
                _assert_observation_buffer(env)
                if compute_final_obs and bool(dones.any()):
                    assert isinstance(extras[0]["final_obs"], TensorDict)
                    assert extras[0]["final_obs"].batch_size == torch.Size([_NUM_ENVS])
            if library in ("rsl_rl", "rl_games"):
                assert ("time_outs" in extras[0]) is not finite_horizon
                if not finite_horizon:
                    assert extras[0]["time_outs"].tolist() == [False, step == _EPISODE_STEPS - 1]
            elif library == "sb3" and bool(dones.any()):
                for index in np.flatnonzero(dones):
                    assert extras[0][index]["terminal_observation"] is not None
                    assert extras[0][index]["TimeLimit.truncated"] is (False, not finite_horizon)[index]
    assert saw_done, "The short episode must exercise automatic reset"


@pytest.mark.parametrize(
    ("library", "task", "finite_horizon", "compute_final_obs"), [("torchrl", "Isaac-Cartpole", False, True)]
)
def test_torchrl_compiled_ppo_updates_policy(raw_env: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Graph replay must keep updating the same policy that is saved for playback."""
    pytest.importorskip("torchrl")
    from torchrl.objectives import ClipPPOLoss

    from isaaclab_rl.torchrl import IsaacLabTorchRLWrapper, make_actor, train_ppo

    from isaaclab_tasks.core.cartpole.agents.torchrl_ppo_cfg import CartpolePPOCfg

    compile_module = torch.compile
    replay = torch.cuda.CUDAGraph.replay
    replays: Counter[torch.cuda.CUDAGraph] = Counter()

    def record_replay(graph: torch.cuda.CUDAGraph) -> None:
        replay(graph)
        replays[graph] += 1

    def observe_compile(model: Any = None, **kwargs: Any) -> Any:
        compiled = compile_module(model, **kwargs)
        if isinstance(model, ClipPPOLoss):
            # Count only loss replays, excluding any CUDA graphs used by the simulator.
            compiled.forward = patch.object(torch.cuda.CUDAGraph, "replay", record_replay)(compiled.forward)
        return compiled

    monkeypatch.setattr(torch, "compile", observe_compile)
    env = IsaacLabTorchRLWrapper(raw_env)
    cfg = CartpolePPOCfg(compile_loss=True, num_steps_per_env=8, max_iterations=2, save_interval=1)
    playback = make_actor(env, cfg)
    trained = train_ppo(env, cfg, str(tmp_path))
    assert any(count > 1 for count in replays.values()), "Expected a PPO loss graph to be reused across minibatches"

    first = torch.load(tmp_path / "model_1.pt", map_location="cpu", weights_only=True)
    last = torch.load(tmp_path / "model_2.pt", map_location="cpu", weights_only=True)
    playback.load_state_dict(last)
    assert any(not torch.equal(first[key], last[key]) for key in first)
    torch.testing.assert_close(playback.state_dict(), trained.cpu().state_dict())


def test_torchrl_actor_uses_unbatched_action_bounds() -> None:
    """Bounded policies must support minibatches whose size differs from the environment batch."""
    from types import SimpleNamespace

    pytest.importorskip("torchrl")
    from torchrl.data import Bounded, Composite, Unbounded

    from isaaclab_rl.torchrl import make_actor

    env = SimpleNamespace(
        batch_size=torch.Size([2]),
        action_spec=Bounded(low=-2.0, high=2.0, shape=(2, 1)),
        action_spec_unbatched=Bounded(low=-2.0, high=2.0, shape=(1,)),
        observation_spec=Composite(policy=Unbounded(shape=(2, 4)), shape=(2,)),
    )
    cfg = SimpleNamespace(actor_hidden_dims=[8], activation="ELU", init_noise_std=1.0)

    actor = make_actor(env, cfg)
    batch = TensorDict({"policy": torch.randn(6, 4)}, batch_size=[6])

    assert actor(batch)["action"].shape == (6, 1)


def test_rl_games_obs_groups_default_missing_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    """Explicit RL-Games observation groups take the defaults for the keys they omit."""
    from types import SimpleNamespace

    import gymnasium

    pytest.importorskip("rl_games")
    from isaaclab_rl.rl_games import rl_games as rl_games_wrapper

    monkeypatch.setattr(rl_games_wrapper, "check_env_type", lambda *args, **kwargs: None)
    box = gymnasium.spaces.Box(-1.0, 1.0, (2,))
    space = gymnasium.spaces.Dict({"policy": box, "camera": box, "critic": box})
    env = SimpleNamespace(unwrapped=SimpleNamespace(single_observation_space=space, device="cpu"))

    def wrap(obs_groups: dict[str, list[str]]) -> dict[str, list[str]]:
        return rl_games_wrapper.RlGamesVecEnvWrapper(env, "cpu", 10.0, 1.0, obs_groups)._obs_groups

    assert wrap({"obs": ["policy", "camera"]}) == {"obs": ["policy", "camera"], "states": ["critic"]}
    assert wrap({"states": []}) == {"obs": ["policy"], "states": []}
    with pytest.raises(ValueError, match="state"):
        wrap({"obs": ["policy"], "state": ["camera"]})


def _assert_observation_buffer(env: Any) -> None:
    observations = env.get_observations()
    assert isinstance(observations, TensorDict)
    assert set(observations.keys()) == set(env.unwrapped.obs_buf)
    for key, value in env.unwrapped.obs_buf.items():
        torch.testing.assert_close(observations[key], value)


def test_rsl_rl_wrapper_reports_invalid_unwrapped_type() -> None:
    """Validation errors identify the unsupported unwrapped environment."""
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper

    class UnsupportedEnv:
        pass

    class OuterEnv:
        unwrapped = UnsupportedEnv()

    with pytest.raises(ValueError, match="UnsupportedEnv") as exc_info:
        RslRlVecEnvWrapper(OuterEnv())

    assert "OuterEnv" not in str(exc_info.value)


def _assert_finite(data: Any) -> None:
    if isinstance(data, torch.Tensor):
        assert torch.isfinite(data).all()
    elif isinstance(data, np.ndarray):
        assert np.isfinite(data).all()
    elif isinstance(data, (Mapping, TensorDict)):
        for value in data.values():
            _assert_finite(value)
    elif isinstance(data, (list, tuple)):
        for value in data:
            _assert_finite(value)
