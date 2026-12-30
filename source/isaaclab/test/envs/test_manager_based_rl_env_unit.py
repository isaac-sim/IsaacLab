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

from isaaclab.envs import DirectMARLEnv, DirectRLEnv, ManagerBasedRLEnv
from isaaclab.envs.mdp.commands.commands_cfg import UniformVelocityCommandCfg
from isaaclab.envs.mdp.observations import generated_commands
from isaaclab.managers import CommandManager, ObservationGroupCfg, ObservationManager, ObservationTermCfg

pytestmark = pytest.mark.unit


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
        if env_kind == "manager":
            tracking_errors.append(command.reset(ids)["error_vel_yaw"])
        for agent in agents:
            task_terminated = env.terminated_dict[agent] if agent else env.reset_terminated
            task_timeouts = env.time_out_dict[agent] if agent else env.reset_time_outs
            reset_reasons.append((task_terminated.tolist(), task_timeouts.tolist()))
            extras_of(agent)["log"] = {"episode": 1}

    def simulate(**kwargs) -> None:
        state.add_(1)
        poses.copy_(state)
        if env_kind == "manager":
            data.pose_version += 1

    def forward() -> None:
        poses.copy_(state)
        if env_kind == "manager":
            data.pose_version += 1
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

    class Scene(SimpleNamespace):
        def __getitem__(self, name):
            return getattr(self, name)

    env.scene = Scene(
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
        # A zero heading target projects to a yaw rate that depends on the current pose.
        data = SimpleNamespace(
            pose_version=0,
            heading_w=SimpleNamespace(torch=poses[:, 0]),
            root_lin_vel_b=SimpleNamespace(torch=torch.zeros(2, 3)),
            root_ang_vel_b=SimpleNamespace(torch=torch.zeros(2, 3)),
        )
        env.scene.robot = SimpleNamespace(data=data)
        env.sim.vis_marker_registry = SimpleNamespace(clear_debug_vis_callback=lambda term: None)
        cfg = UniformVelocityCommandCfg(
            asset_name="robot",
            heading_command=True,
            rel_heading_envs=1.0,
            rel_standing_envs=0.0,
            resampling_time_range=(0.03, 0.03),
            ranges=UniformVelocityCommandCfg.Ranges(
                lin_vel_x=(0.0, 0.0), lin_vel_y=(0.0, 0.0), ang_vel_z=(-2.0, 2.0), heading=(0.0, 0.0)
            ),
        )
        env.command_manager = CommandManager(SimpleNamespace(velocity=cfg), env)
        tracking_errors = []
        command = env.command_manager.get_term("velocity")
        command.reset()
        group = ObservationGroupCfg()
        group.value = ObservationTermCfg(func=lambda env: state)
        target = ObservationGroupCfg()
        target.velocity = ObservationTermCfg(func=generated_commands, params={"command_name": "velocity"})
        env.observation_manager = ObservationManager({"policy": group, "target": target}, env)
        env.recorder_manager = SimpleNamespace(
            record_pre_step=lambda: None,
            record_post_step=lambda: None,
            record_post_physics_decimation_step=lambda: None,
            record_pre_reset=lambda ids: None,
            record_post_reset=lambda ids: torch.testing.assert_close(poses[ids], state[ids]),
        )
        env.action_manager = SimpleNamespace(process_action=lambda action: None, apply_action=lambda: None)
        env.termination_manager = SimpleNamespace(compute=lambda: done | timeout, terminated=done, time_outs=timeout)
        env.reward_manager = SimpleNamespace(compute=lambda **kwargs: reward)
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

    # step 1 ends env 0's episode: its terminal observation is the post-physics state, unaffected by the reset
    done[0] = True
    env.step(actions)
    for agent in agents:
        torch.testing.assert_close(terminal(agent), torch.tensor([[11.0], [21.0]]))
    assert calls.count("write") == 1
    assert calls.count("reset") == calls.count("forward") == 1
    assert calls.count("render") == int(rendering)  # Reset never advances the viewer.
    if env_kind == "manager":
        # Yaw 11 radians gives a wrapped heading error of 4π - 11. Reset sets yaw to -1.
        assert env.extras["final_obs"]["target"][0, 2].item() == pytest.approx(4 * np.pi - 11)
        assert tracking_errors[-1].item() == pytest.approx(4 * np.pi - 11)
        torch.testing.assert_close(command.time_left, torch.tensor([0.03, 0.02]))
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
    if env_kind == "manager":
        # Only env 1 expires. Reset gave env 0 a new deadline before its previous one fired.
        assert command.command_counter.tolist() == [1, 2]
        torch.testing.assert_close(command.time_left, torch.tensor([0.03, 0.03]))
    assert all("final_obs" in extras_of(agent) for agent in agents)
    if env_kind != "marl":
        env.extras["images"] = {"tag": sentinel}
    calls.clear()
    obs, extras = env.reset()
    if env_kind == "manager":
        torch.testing.assert_close(obs["target"][:, 2], torch.ones(2))
    assert "write" not in calls
    for agent in agents:
        assert "final_obs" not in extras_of(agent)
        assert "images" not in extras_of(agent)
        assert extras_of(agent)["log"] == {"episode": 1}
        assert extras_of(agent)["user"] is sentinel
    if env_kind == "manager":
        # Repeated reads reuse the command until its target or the robot pose changes.
        assert env.command_manager.get_command("velocity") is command.command
        command.cfg.ranges.heading = (0.25, 0.25)
        command.reset([0])
        torch.testing.assert_close(command.command[:, 2], torch.tensor([1.25, 1.0]))
        poses.zero_()
        data.pose_version += 1
        torch.testing.assert_close(command.command[:, 2], torch.tensor([0.25, 0.0]))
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
        env.scene.reset_to = lambda *args, **kwargs: state.fill_(3.0)
        obs, _ = env.reset_to({}, None)
        torch.testing.assert_close(obs["target"][:, 2], torch.full((2,), -2.0))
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
