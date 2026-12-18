# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for an Isaac Capture device as the input of an MDP2 task, on Cartpole with a stand-in device."""

import time
from types import SimpleNamespace
from typing import Any

import gymnasium as gym
import isaaclab_tasks_experimental  # noqa: F401
import isaaclab_teleop.teleop_input
import pytest
import torch
from isaaclab_experimental import mdp2
from isaaclab_experimental.envs import MDP2RLEnv
from isaaclab_teleop import ControlEvents, IsaacTeleopCfg, XrCameraFeedCfg, requested_reset, teleop_action

from isaaclab.utils import replace

from isaaclab_tasks.utils import resolve_task_config

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="Newton needs a GPU")

TASK = "Isaac-Cartpole-MDP2"
NUM_ENVS = 2
RUNNING, PAUSED = ControlEvents(), ControlEvents(is_active=False)
RESET = ControlEvents(should_reset=True, is_active=False)  # A device pauses with the reset that it asks for
ENGAGED = ControlEvents(is_active=True)
CFG = IsaacTeleopCfg(pipeline_builder=lambda: None)  # The stand-in device takes the place of its pipeline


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
    monkeypatch: pytest.MonkeyPatch,
    device: Device,
    teleop: mdp2.Action | None = None,
    ends_episodes: bool = False,
    **kwargs: Any,
) -> tuple[MDP2RLEnv, dict[str, Any]]:
    """Return Cartpole with ``device`` giving its cart action through ``teleop``, or through a new action built
    with ``kwargs``, and the options the device was created with. With ``ends_episodes``, the operator's reset ends
    the episodes as a termination of the task."""
    options = {}
    monkeypatch.setattr(
        isaaclab_teleop.teleop_input, "create_isaac_teleop_device", lambda cfg, **given: options.update(given) or device
    )
    env_cfg, _ = resolve_task_config(TASK, None, overrides=["physics=newton_mjwarp"])
    env_cfg.sim.device = "cuda:0"
    env_cfg.scene.num_envs = NUM_ENVS
    teleop = teleop or teleop_action(CFG, {"cart": mdp2.actions.joint_effort}, **kwargs)
    terminations = {"operator_reset": requested_reset(teleop)} if ends_episodes else {}
    env_cfg.task = replace(
        env_cfg.task,
        actions={**env_cfg.task.actions, "teleop": teleop},
        terminations={**env_cfg.task.terminations, **terminations},
    )
    return gym.make(TASK, cfg=env_cfg).unwrapped, options


def frame(*values: float) -> torch.Tensor:
    """Return a device action of these values."""
    return torch.tensor(values, device="cuda:0")


def test_operator_gives_the_action_that_the_task_scales(monkeypatch):
    """The step waits while the device has no frame or the operator has paused; the task's action then scales the
    operator's as it does a policy's. The device runs on the simulation's device and visualizers, closes with the
    environment, and starts anew for a second environment of the same action. A second use in the environment
    that has the action is refused, and leaves the first one's device as it was."""
    teleop = teleop_action(CFG, {"cart": mdp2.actions.joint_effort})
    device = Device([(None, RUNNING), (frame(0.25), PAUSED), (frame(0.5), ENGAGED)])
    env, options = make_env(monkeypatch, device, teleop)
    try:
        env.reset()
        env.step(torch.zeros(NUM_ENVS, 1, device=env.device))
        assert device.polls == 3
        assert (env.state.actions.torch == 0.5).all()
        assert (env.scene["robot"].data.joint_effort_target.torch[:, 0] == 50.0).all()
        assert options["sim_device"] == env.device and options["visualizers"] is env.sim.visualizers
        assert device.calls == ["enter", "start", "notify_reset"]  # The episodes that the reset started
        with pytest.raises(ValueError, match="already part of this environment's task"):
            # As the task of a second group of worlds, or an update of the task that changes the action, would
            teleop.term.init(SimpleNamespace(scene_data=env.scene_data, num_worlds=NUM_ENVS), step_dt=env.step_dt)
        env.step(torch.zeros(NUM_ENVS, 1, device=env.device))
        assert device.polls == 4 and "exit" not in device.calls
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


@pytest.mark.parametrize("ends_episodes", [False, True])
def test_operator_reset_starts_new_episodes_in_every_world(monkeypatch, ends_episodes):
    """The step in which the operator asks for a reset runs at once, with the action that the task last got and not
    with what the device gives with the reset, and the device is paused from then on. The worlds then reset where
    the next step starts, or, with the termination in the task, their episodes end in that step as time-outs;
    building the termination for another task changes neither. The next step waits for the operator to engage
    again. The device is told of the new episodes once, and is not asked to reset, which it would echo. The steps
    start no faster than real time."""
    device = Device(
        [(frame(0.5), RUNNING), (frame(-0.75), RESET), (None, PAUSED), (None, PAUSED), (frame(0.25), ENGAGED)]
    )
    teleop = teleop_action(CFG, {"cart": mdp2.actions.joint_effort})
    requested_reset(teleop)  # As a variant of the task with the termination would, before this one is built
    env, _ = make_env(monkeypatch, device, teleop, ends_episodes=ends_episodes)
    try:
        env.reset()
        lengths, ended, polls, actions = [], [], [], []
        for _ in range(3):
            _, _, terminated, truncated, _ = env.step(torch.zeros(NUM_ENVS, 1, device=env.device))
            lengths.append(env.episode_length_buf.tolist())
            ended.append((bool(terminated.any()), bool(truncated.all())))
            polls.append(device.polls)
            actions.append(float(env.state.actions.torch[0, 0]))
        assert polls == [1, 2, 5]
        # A world whose episode ended in the step has its action cleared.
        assert actions == [0.5, 0.0 if ends_episodes else 0.5, 0.25]
        assert lengths == ([[1, 1], [0, 0], [1, 1]] if ends_episodes else [[1, 1], [2, 2], [1, 1]])
        assert ended == [(False, False), (False, ends_episodes), (False, False)]
        assert device.calls == ["enter", "start", "notify_reset", "notify_reset"]
        # These steps replay as a graph in a fraction of the time they last, so they take that long only by waiting.
        start = time.monotonic()
        for _ in range(8):
            env.step(torch.zeros(NUM_ENVS, 1, device=env.device))
        assert time.monotonic() - start >= 6.5 * env.step_dt
    finally:
        env.close()


def test_retarget_turns_the_device_action_into_the_columns_of_every_world(monkeypatch):
    """``retarget`` gets the device's action and the inputs it names, and gives the action of each world, which
    has to be finite, or None to pass a frame over. An operator who does not start active controls the task once
    the device says so. A device that shows camera feeds in a headset is refused, as a headset shows none for an
    MDP2 task, and so is one with a check of its actions, which the action would not apply."""
    with pytest.raises(ValueError, match="camera feeds"):
        teleop_action(replace(CFG, xr_camera_feeds=[XrCameraFeedCfg(camera_name="wrist")]), {})
    with pytest.raises(ValueError, match="does not apply \\['action_validator'\\]"):
        teleop_action(replace(CFG, action_validator=lambda action: "rejected"), {})
    seen = []

    def retarget(action: torch.Tensor, joint_pos: torch.Tensor) -> torch.Tensor | None:
        seen.append((action.tolist(), tuple(joint_pos.shape)))
        return None if action[1] == 0.0 else 2.0 * action[:1].repeat(joint_pos.shape[0], 1)

    frames = [(frame(0.1, 9.0), RUNNING), (frame(0.75, 0.0), ENGAGED), (frame(0.25, 9.0), RUNNING)]
    device = Device([*frames, (frame(float("nan"), 9.0), RUNNING)])
    inputs = {"joint_pos": mdp2.Entity("robot").joint_pos, "joint_vel": mdp2.Entity("robot").joint_vel}
    env, _ = make_env(monkeypatch, device, inputs=inputs, retarget=retarget, start_active=False)
    try:
        env.reset()
        env.step(torch.zeros(NUM_ENVS, 1, device=env.device))
        assert [action for action, _ in seen] == [[0.75, 0.0], [0.25, 9.0]] and "start" not in device.calls
        assert seen[-1][1] == (NUM_ENVS, 2)
        assert (env.state.actions.torch == 0.5).all()
        with pytest.raises(ValueError, match="must be finite"):
            env.step(torch.zeros(NUM_ENVS, 1, device=env.device))
    finally:
        env.close()


def test_steps_start_a_control_step_apart_and_the_device_follows_the_first_world(monkeypatch):
    """Without a simulator: a step starts no sooner than one control step after the last one was due. A late step
    is not caught up with, while one that is a little late does not delay the next. The device is told of an
    episode's start in the first world only, also of one that started while the action did not run. A wait ends
    the program once the last viewer closed, and a device action that is not finite is refused before
    ``retarget`` can hide that. Closing lets go of the task, so the action serves the next one."""
    clock, running, posted = [0.0], [True], []
    device = Device([(torch.tensor([0.5]), RUNNING)])
    monkeypatch.setattr(isaaclab_teleop.teleop_input, "create_isaac_teleop_device", lambda cfg, **given: device)
    monkeypatch.setattr(isaaclab_teleop.teleop_input, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    sim = SimpleNamespace(device="cpu", visualizers=(), is_running=lambda: running[0])
    ctx = SimpleNamespace(scene_data=SimpleNamespace(sim=sim), num_worlds=2)
    clamped = lambda action: action.clamp(-1.0, 1.0).repeat(2, 1)  # noqa: E731
    term = teleop_action(CFG, {"cart": mdp2.actions.joint_effort}, retarget=clamped).term

    def poll(at: float, step: int, lengths: list[int]) -> torch.Tensor | None:
        """Poll the action at a time [s], where the step of this number starts with these episode lengths."""
        clock[0] = at
        return term.compute(post=posted.append, episode_length=torch.tensor(lengths), steps=torch.tensor([step] * 2))

    term.init(ctx, step_dt=0.01)
    term.start()
    assert poll(0.0, 0, [0, 0]).tolist() == [[0.5], [0.5]]
    assert poll(0.005, 1, [1, 1]) is None and device.polls == 1  # Too early, so the device is not polled
    assert poll(0.019, 1, [1, 0]) is not None  # Late, and only the second world started an episode
    assert poll(0.02, 2, [0, 1]) is None  # Not when it was due before the late step, but a step after that one
    assert poll(0.029, 2, [0, 1]) is not None
    assert poll(0.0395, 3, [1, 2]) is not None  # A little late, which does not make the next one late
    assert poll(0.0485, 4, [2, 3]) is None and poll(0.049, 4, [2, 3]) is not None
    assert device.calls == ["enter", "start", "notify_reset", "notify_reset"]
    assert poll(0.0595, 9, [3, 3]) is not None  # After steps of another stage of the task, in which an episode started
    assert device.calls[-1] == "notify_reset" and len(device.calls) == 5

    device.frames = [(None, PAUSED)]
    assert poll(0.07, 10, [4, 4]) is None
    running[0] = False
    with pytest.raises(SystemExit):
        poll(0.08, 10, [4, 4])
    device.frames = [(torch.tensor([float("inf")]), ENGAGED)]
    with pytest.raises(ValueError, match="action of the device must be finite"):
        poll(0.09, 10, [4, 4])
    term.close()
    assert device.calls[-1] == "exit" and not posted
    term.init(ctx, step_dt=0.01)  # The same simulation again, as nothing uses the action now
