# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for an Isaac Capture device as the input of an MDP2 task, on Cartpole with a stand-in device."""

import time
from typing import Any

import gymnasium as gym
import isaaclab_tasks_experimental  # noqa: F401
import isaaclab_teleop.teleop_input
import pytest
import torch
from isaaclab_experimental import mdp2
from isaaclab_experimental.envs import MDP2RLEnv
from isaaclab_teleop import ControlEvents, teleop_action

from isaaclab.utils import replace

from isaaclab_tasks.utils import resolve_task_config

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="Newton needs a GPU")

TASK = "Isaac-Cartpole-MDP2"
NUM_ENVS = 2
RUNNING, PAUSED, RESET = ControlEvents(), ControlEvents(is_active=False), ControlEvents(should_reset=True)


class Device:
    """Stands in for an :class:`~isaaclab_teleop.IsaacTeleopDevice`: each poll plays the next ``(action, events)``
    frame, and the last one again from then on."""

    def __init__(self, frames: list[tuple[torch.Tensor | None, ControlEvents]]) -> None:
        self.frames, self.polls, self.calls = frames, 0, []
        self.last_control_events = RUNNING

    def __enter__(self) -> None:
        self.calls.append("enter")

    def __exit__(self, *exc) -> None:
        self.calls.append("exit")

    def request_start(self) -> None:
        self.calls.append("start")

    def notify_reset(self) -> None:
        self.calls.append("notify_reset")

    def reset(self) -> None:
        self.calls.append("reset")

    def advance(self) -> torch.Tensor | None:
        action, self.last_control_events = self.frames[min(self.polls, len(self.frames) - 1)]
        self.polls += 1
        return action


def make_env(
    monkeypatch: pytest.MonkeyPatch, device: Device, teleop: mdp2.Action | None = None, **kwargs: Any
) -> tuple[MDP2RLEnv, dict[str, Any]]:
    """Return Cartpole with ``device`` giving its cart action through ``teleop``, or through a new action built
    with ``kwargs``, and the options the device was created with."""
    options = {}
    monkeypatch.setattr(
        isaaclab_teleop.teleop_input, "create_isaac_teleop_device", lambda cfg, **given: options.update(given) or device
    )
    env_cfg, _ = resolve_task_config(TASK, None, overrides=["physics=newton_mjwarp"])
    env_cfg.sim.device = "cuda:0"
    env_cfg.scene.num_envs = NUM_ENVS
    teleop = teleop or teleop_action(object(), {"cart": mdp2.actions.joint_effort}, **kwargs)
    env_cfg.task = replace(env_cfg.task, actions={**env_cfg.task.actions, "teleop": teleop})
    return gym.make(TASK, cfg=env_cfg).unwrapped, options


def frame(*values: float) -> torch.Tensor:
    """Return a device action of these values."""
    return torch.tensor(values, device="cuda:0")


def test_operator_gives_the_action_that_the_task_scales(monkeypatch):
    """The step waits while the device has no frame or the operator has paused; the task's action then scales the
    operator's as it does a policy's. The device runs on the simulation's device and visualizers, closes with the
    environment, and starts anew for a second environment of the same action."""
    teleop = teleop_action(object(), {"cart": mdp2.actions.joint_effort})
    device = Device([(None, RUNNING), (frame(0.25), PAUSED), (frame(0.5), ControlEvents(is_active=True))])
    env, options = make_env(monkeypatch, device, teleop)
    try:
        env.reset()
        env.step(torch.zeros(NUM_ENVS, 1, device=env.device))
        assert device.polls == 3
        assert (env.state.actions.torch == 0.5).all()
        assert (env.scene["robot"].data.joint_effort_target.torch[:, 0] == 50.0).all()
        assert options["sim_device"] == env.device and options["visualizers"] is env.sim.visualizers
        assert device.calls == ["enter", "start", "notify_reset"]  # The episodes that the reset started
    finally:
        env.close()
    assert device.calls[-1] == "exit"

    again = Device([(frame(0.25), RUNNING)])
    env, _ = make_env(monkeypatch, again, teleop)
    try:
        env.reset()
        env.step(torch.zeros(NUM_ENVS, 1, device=env.device))
        assert (env.state.actions.torch == 0.25).all()
        assert again.calls == ["enter", "start", "notify_reset"]
    finally:
        env.close()


def test_operator_reset_resets_every_world_where_the_next_step_starts(monkeypatch):
    """The step in which the operator asks for a reset still runs; the next one starts new episodes, of which the
    device is told once. The steps start no faster than real time."""
    device = Device([(frame(0.5), RUNNING), (frame(0.5), RESET), (frame(0.5), RUNNING)])
    env, _ = make_env(monkeypatch, device)
    try:
        env.reset()
        lengths = []
        for _ in range(3):
            env.step(torch.zeros(NUM_ENVS, 1, device=env.device))
            lengths.append(env.episode_length_buf.tolist())
        assert lengths == [[1, 1], [2, 2], [1, 1]]
        assert device.calls == ["enter", "start", "notify_reset", "reset", "notify_reset"]
        # These steps replay as a graph in a fraction of the time they last, so they take that long only by waiting.
        start = time.monotonic()
        for _ in range(8):
            env.step(torch.zeros(NUM_ENVS, 1, device=env.device))
        assert time.monotonic() - start >= 6.5 * env.step_dt
    finally:
        env.close()


def test_retarget_turns_the_device_action_into_the_columns_of_every_world(monkeypatch):
    """``retarget`` gets the device's action and the inputs it names, and gives the action of each world."""
    seen = []

    def retarget(action: torch.Tensor, joint_pos: torch.Tensor) -> torch.Tensor:
        seen.append((action.tolist(), tuple(joint_pos.shape)))
        return 2.0 * action[:1].repeat(joint_pos.shape[0], 1)

    device = Device([(frame(0.25, 9.0), RUNNING)])
    env, _ = make_env(monkeypatch, device, inputs={"joint_pos": mdp2.Entity("robot").joint_pos}, retarget=retarget)
    try:
        env.reset()
        env.step(torch.zeros(NUM_ENVS, 1, device=env.device))
        assert seen == [([0.25, 9.0], (NUM_ENVS, 2))]
        assert (env.state.actions.torch == 0.5).all()
    finally:
        env.close()
