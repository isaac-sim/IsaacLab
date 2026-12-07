# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Unit tests for manager-based RL environments."""

from __future__ import annotations

from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import pytest
import torch

from isaaclab.envs import DirectMARLEnv, DirectRLEnv, ManagerBasedEnv, ManagerBasedRLEnv, ManagerBasedRLEnvCfg
from isaaclab.managers import ObservationGroupCfg, ObservationManager, ObservationTermCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.utils import configclass, replace, to_dict, update_from_dict

pytestmark = pytest.mark.unit


def configured_step(self, action):
    self.common_step_counter += 1
    return {"policy": action}, action.sum(dim=-1), self.reset_buf, self.reset_buf, {}


@configclass
class ConfiguredStepCfg(ManagerBasedRLEnvCfg):
    step_fn = configured_step


@pytest.mark.kitless
def test_configured_step_owns_execution_per_environment(monkeypatch):
    """A configured step receives its environment and bypasses the default stepping pipeline."""

    def initialize_base(env, cfg):
        env.cfg = cfg
        env._is_closed = True
        env.sim = SimpleNamespace(get_setting=lambda path: False)

    monkeypatch.setattr(ManagerBasedEnv, "__init__", initialize_base)

    cfg = ConfiguredStepCfg(decimation=2, scene=InteractiveSceneCfg(num_envs=2, env_spacing=1.0))
    reference = to_dict(cfg)["step_fn"]
    cfg = replace(cfg, step_fn=None)
    update_from_dict(cfg, {"step_fn": reference})
    cfg.sim.device = "cpu"
    env = ManagerBasedRLEnv(cfg)
    default_cfg = replace(cfg, step_fn=None, autoreset=False)
    default_env = ManagerBasedRLEnv(default_cfg)

    action = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    observations, rewards, terminated, truncated, extras = env.step(action)

    assert observations["policy"] is action
    torch.testing.assert_close(rewards, torch.tensor([3.0, 7.0]))
    assert not terminated.any() and not truncated.any()
    assert extras == {}
    assert env.common_step_counter == 1
    assert default_env.common_step_counter == 0
    assert default_env.step.__func__ is ManagerBasedRLEnv.step
    assert env.metadata["autoreset_mode"] == gym.vector.AutoresetMode.SAME_STEP
    assert default_env.metadata["autoreset_mode"] == gym.vector.AutoresetMode.DISABLED
    from functools import partial

    with pytest.raises(ValueError, match="module-level"):
        replace(cfg, step_fn=partial(configured_step)).validate_config()


def _make_env_with_policy_obs_terms(
    num_envs: int,
    terms: list[tuple[str, tuple[int, ...], tuple[float, float] | None]],
) -> ManagerBasedRLEnv:
    """Build an uninitialized env whose observation manager stubs drive space setup.

    Args:
        num_envs: Number of vectorized environments.
        terms: Non-concatenated policy observation terms as ``(name, shape, clip)``
            where ``clip`` is ``(low, high)`` or ``None``.

    Returns:
        An uninitialized :class:`~isaaclab.envs.ManagerBasedRLEnv` ready for
        :meth:`~isaaclab.envs.ManagerBasedRLEnv._configure_gym_env_spaces`.
    """
    term_names = [name for name, _, _ in terms]
    term_dims = [shape for _, shape, _ in terms]
    term_cfgs = [SimpleNamespace(clip=clip) for _, _, clip in terms]

    env = object.__new__(ManagerBasedRLEnv)
    env._is_closed = True
    env.scene = SimpleNamespace(num_envs=num_envs)
    env.observation_manager = SimpleNamespace(
        active_terms={"policy": term_names},
        group_obs_concatenate={"policy": False},
        group_obs_dim={"policy": term_dims},
        _group_obs_term_cfgs={"policy": term_cfgs},
    )
    env.action_manager = SimpleNamespace(action_term_dim=[0])
    return env


def test_non_concatenated_obs_groups_contain_all_terms():
    """Non-concatenated observation groups expose every term in the Dict space (issue #3133).

    Before the fix, only the last term in each non-concatenated group would be present
    in the observation space Dict. This test ensures all terms are correctly included.
    """
    terms = [
        ("image", (4, 5, 3), (0.0, 1.0)),
        ("matrix", (2, 3), (-2.0, 2.0)),
        ("vector", (3,), None),
    ]
    env = _make_env_with_policy_obs_terms(num_envs=2, terms=terms)
    ManagerBasedRLEnv._configure_gym_env_spaces(env)

    assert isinstance(env.observation_space, gym.spaces.Dict)
    policy_space = env.observation_space.spaces["policy"]
    assert isinstance(policy_space, gym.spaces.Dict)

    expected_policy_terms = ["image", "matrix", "vector"]
    assert list(policy_space.spaces) == expected_policy_terms
    for term_name in expected_policy_terms:
        assert isinstance(policy_space.spaces[term_name], gym.spaces.Box)


def test_obs_space_follows_clip_constraint():
    """Observation space bounds reflect the clip constraint on each non-concatenated term."""
    terms = [
        ("vector", (3,), None),
        ("matrix", (2, 3), (-2.0, 2.0)),
        ("image", (4, 5, 3), (0.0, 1.0)),
    ]
    expected_shapes = {
        "vector": (2, 3),
        "matrix": (2, 2, 3),
        "image": (2, 4, 5, 3),
    }
    term_clips = {name: clip for name, _, clip in terms}
    env = _make_env_with_policy_obs_terms(num_envs=2, terms=terms)
    ManagerBasedRLEnv._configure_gym_env_spaces(env)

    for group_name, group_space in env.observation_space.spaces.items():
        assert isinstance(group_space, gym.spaces.Dict)
        for term_name, term_space in group_space.spaces.items():
            clip = term_clips[term_name]
            low = -np.inf if clip is None else clip[0]
            high = np.inf if clip is None else clip[1]
            assert isinstance(term_space, gym.spaces.Box), (
                f"Expected Box space for {term_name} in {group_name}, got {type(term_space)}"
            )
            assert term_space.shape == expected_shapes[term_name]
            assert np.all(term_space.low == low)
            assert np.all(term_space.high == high)


@pytest.mark.parametrize(
    "env_kind,rendering", [("manager", False), ("manager", True), ("direct", True), ("marl", True)]
)
def test_resets_publish_current_observations_and_owned_terminal_samples(env_kind: str, rendering: bool) -> None:
    """Reset sources share one forward/render boundary and preserve only the current terminal sample."""
    cls = {"manager": ManagerBasedRLEnv, "direct": DirectRLEnv, "marl": DirectMARLEnv}[env_kind]
    env = object.__new__(cls)
    env._is_closed = True
    env.cfg = SimpleNamespace(
        decimation=1,
        sim=SimpleNamespace(render_interval=1, dt=0.01),
        compute_final_obs=True,
        autoreset=True,
        action_noise_model=None,
        observation_noise_model=None,
        events=True,
    )
    agents = ["a", "b"] if env_kind == "marl" else [None]
    state = torch.tensor([[10.0], [20.0]])
    poses = state.clone()
    calls = []
    manual_reset_requested = []
    reset_reasons = []

    def extras_of(agent):
        return env.extras[agent] if agent else env.extras

    def reset(ids) -> None:
        calls.append("reset")
        state[ids] = -1
        for agent in agents:
            task_terminated = env.terminated_dict[agent] if agent else env.reset_terminated
            task_timeouts = env.time_out_dict[agent] if agent else env.reset_time_outs
            reset_reasons.append((task_terminated.tolist(), task_timeouts.tolist()))
            extras_of(agent)["log"] = {"episode": 1}

    def simulate(**kwargs) -> None:
        state.add_(1)
        poses.copy_(state)

    def forward() -> None:
        poses.copy_(state)
        calls.append("forward")

    def render(**kwargs) -> None:
        calls.append("render")

    env.sim = SimpleNamespace(
        device="cpu",
        needs_visualization_step=rendering,
        is_playing=lambda: True,
        consume_reset_request=lambda: manual_reset_requested.pop() if manual_reset_requested else False,
        step=simulate,
        forward=forward,
        step_visualization=render,
    )
    env.scene = SimpleNamespace(
        num_envs=2,
        write_data_to_sim=lambda: calls.append("write"),
        update=lambda **kwargs: None,
        reset_to=lambda *args, **kwargs: None,
    )
    env.video_recorders = []
    env._physics_handles_decimation = False
    env._physics_handles_actions = False
    env._sim_step_counter = env.common_step_counter = 0
    env.episode_length_buf = torch.zeros(2, dtype=torch.long)
    env.reset_buf = torch.zeros(2, dtype=torch.bool)
    env.reset_terminated = torch.zeros(2, dtype=torch.bool)
    env.reset_time_outs = torch.zeros(2, dtype=torch.bool)
    env._reset_idx = reset
    env.event_manager = SimpleNamespace(
        active_terms=["interval"], available_modes=["interval"], apply=lambda **kw: None
    )
    env.extras = {agent: {} for agent in agents} if env_kind == "marl" else {}
    # an extras entry the step does not own must survive steps and resets
    sentinel = object()
    for agent in agents:
        extras_of(agent)["user"] = sentinel
    done = torch.zeros(2, dtype=torch.bool)
    timeout = torch.zeros(2, dtype=torch.bool)
    reward = torch.zeros(2)
    actions = torch.zeros(2, 1)
    if env_kind == "manager":
        group = ObservationGroupCfg()
        group.value = ObservationTermCfg(func=lambda env: state)
        env.observation_manager = ObservationManager({"policy": group}, env)

        env.action_manager = SimpleNamespace(process_action=lambda action: None, apply_action=lambda: None)
        env.termination_manager = SimpleNamespace(compute=lambda: done | timeout, terminated=done, time_outs=timeout)
        env.reward_manager = SimpleNamespace(compute=lambda **kwargs: reward)
        env.command_manager = SimpleNamespace(compute=lambda **kwargs: None)
    else:
        env._pre_physics_step = lambda actions: None
        env._apply_action = lambda: None
        if env_kind == "direct":
            env._get_dones = lambda: (done, timeout)
            env._get_rewards = lambda: reward
            # the task returns its live state buffer, which the reset overwrites
            env._get_observations = lambda: {"policy": state}
        else:
            env.cfg.possible_agents = env.possible_agents = agents
            env._get_dones = lambda: ({a: done for a in agents}, {a: timeout for a in agents})
            env._get_rewards = lambda: {a: reward for a in agents}
            env._get_observations = lambda: {a: state for a in agents}
            actions = {a: torch.zeros(2, 1) for a in agents}

    def terminal(agent):
        torch.testing.assert_close(poses, state)
        obs = extras_of(agent)["final_obs"]
        return obs if env_kind == "marl" else obs["policy"]

    if env_kind == "manager":
        # Caller-owned resets leave the completed transition and UI request available for capture.
        env.cfg.autoreset = False
        done[0] = True
        manual_reset_requested.append(True)
        obs, _, terminated, _, extras = env.step(actions)
        torch.testing.assert_close(obs["policy"], torch.tensor([[11.0], [21.0]]))
        assert terminated[0] and "final_obs" not in extras
        assert env.common_step_counter == 1
        assert env.sim.consume_reset_request()
        env.reset(env_ids=torch.tensor([0]))
        torch.testing.assert_close(state, torch.tensor([[-1.0], [21.0]]))
        state[:] = torch.tensor([[10.0], [20.0]])
        env.cfg.autoreset = True

    # step 1 ends env 0's episode: its terminal observation is the post-physics state, unaffected by the reset
    done[0] = True
    env.step(actions)
    for agent in agents:
        torch.testing.assert_close(terminal(agent), torch.tensor([[11.0], [21.0]]))
    assert calls.count("write") == 1
    assert calls.count("reset") == calls.count("forward") == 1
    assert calls.count("render") == int(rendering)  # Reset never advances the viewer.
    # step 2 has no reset, so no terminal observation or image remains from step 1
    done[0] = False
    if env_kind != "marl":
        env.extras["images"] = {"tag": sentinel}
    env.step(actions)
    for agent in agents:
        assert "final_obs" not in extras_of(agent)
        assert "images" not in extras_of(agent)
        assert extras_of(agent)["user"] is sentinel
    # an explicit reset after an autoreset step drops the terminal observation but keeps the reset's log
    done[0] = True
    env.step(actions)
    assert all("final_obs" in extras_of(agent) for agent in agents)
    if env_kind != "marl":
        env.extras["images"] = {"tag": sentinel}
    calls.clear()
    _, extras = env.reset()
    assert "write" not in calls
    for agent in agents:
        assert "final_obs" not in extras_of(agent)
        assert "images" not in extras_of(agent)
        assert extras_of(agent)["log"] == {"episode": 1}
        assert extras_of(agent)["user"] is sentinel
    # External truncation must not change the task's own end reasons during reset.
    for task_terminated, task_timeout in ((False, False), (True, False), (False, True)):
        done[:] = torch.tensor([task_terminated, False])
        timeout[:] = torch.tensor([task_timeout, False])
        manual_reset_requested.append(True)
        state[:] = torch.tensor([[30.0], [40.0]])
        calls.clear()
        _, _, terminated, truncated, _ = env.step(actions)
        for agent in agents:
            torch.testing.assert_close(terminal(agent), torch.tensor([[31.0], [41.0]]))
            torch.testing.assert_close(
                terminated[agent] if agent else terminated, torch.tensor([task_terminated, False])
            )
            torch.testing.assert_close(
                truncated[agent] if agent else truncated, torch.tensor([not task_terminated, True])
            )
        assert reset_reasons[-len(agents) :] == [([task_terminated, False], [task_timeout, False])] * len(agents)
        assert env.reset_buf.tolist() == [task_terminated or task_timeout, False]
        assert calls.count("write") == 1
        assert calls.count("reset") == calls.count("forward") == 1
        assert calls.count("render") == int(rendering)
    # reset_to does the same for manager-based environments
    if env_kind == "manager":
        env.step(actions)
        assert "final_obs" in env.extras
        env.reset_to({}, None)
        assert "final_obs" not in env.extras
        assert env.extras["user"] is sentinel


@pytest.mark.parametrize(
    ("env_class", "episode_length_s", "dt", "decimation", "expected_steps"),
    [
        # multiples of the step time whose floating-point quotient lands just above the integer
        (ManagerBasedRLEnv, 3.6, 0.005, 6, 120),
        (DirectRLEnv, 7.2, 0.01, 3, 240),
        (DirectMARLEnv, 8.3, 1 / 120, 2, 498),
        # a multiple of the step time that already divides to the integer
        (ManagerBasedRLEnv, 20.0, 0.005, 4, 1000),
        # a partial step still rounds up, also when it is ten nanoseconds long
        (DirectRLEnv, 1.0, 0.03, 1, 34),
        (DirectMARLEnv, 20.0 + 1e-8, 0.005, 4, 1001),
    ],
)
def test_max_episode_length_counts_whole_steps(
    env_class: type, episode_length_s: float, dt: float, decimation: int, expected_steps: int
) -> None:
    """An episode length that is a multiple of the step time does not gain a step from floating-point division."""
    env = object.__new__(env_class)
    env._is_closed = True
    env.cfg = SimpleNamespace(episode_length_s=episode_length_s, decimation=decimation, sim=SimpleNamespace(dt=dt))

    assert env.max_episode_length == expected_steps


@pytest.mark.parametrize("automatic,manual", [(True, False), (False, True), (True, True)])
def test_step_forwards_reset_state_before_observations(automatic: bool, manual: bool):
    """Both reset routes reconcile derived poses exactly once before observations read them."""
    calls = []
    env = object.__new__(ManagerBasedRLEnv)
    env._is_closed = True
    env.cfg = SimpleNamespace(
        decimation=1, sim=SimpleNamespace(dt=0.01, render_interval=1), compute_final_obs=False, autoreset=True
    )
    env.scene = SimpleNamespace(num_envs=2, write_data_to_sim=lambda: None, update=lambda dt: None)
    env.sim = SimpleNamespace(
        device="cpu",
        is_rendering=False,
        step=lambda render: None,
        consume_reset_request=lambda: manual,
        forward=lambda: calls.append("forward"),
    )
    env._physics_handles_decimation = False
    env._physics_handles_actions = False
    env.render_enabled = False
    env._sim_step_counter = 0
    env.episode_length_buf = torch.zeros(2, dtype=torch.long)
    env.common_step_counter = 0
    env.extras = {}
    env.action_manager = SimpleNamespace(process_action=lambda action: None, apply_action=lambda: None)

    env.termination_manager = SimpleNamespace(
        compute=lambda: torch.tensor([automatic, False]),
        terminated=torch.tensor([automatic, False]),
        time_outs=torch.zeros(2, dtype=torch.bool),
    )
    env.reward_manager = SimpleNamespace(compute=lambda dt: torch.zeros(2))
    env._reset_idx = lambda ids: calls.append("reset")
    env.command_manager = SimpleNamespace(compute=lambda dt: None)
    env.event_manager = SimpleNamespace(active_terms={})
    env.video_recorders = []
    env.observation_manager = SimpleNamespace(compute=lambda update_history: calls.append("observe") or {})

    env.step(torch.zeros(2, 1))
    assert calls[-1] == "observe"
    assert calls.count("forward") == 1
    assert max(i for i, call in enumerate(calls) if call == "reset") < calls.index("forward") < calls.index("observe")
