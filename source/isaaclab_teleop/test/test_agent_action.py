# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for an external agent as the input of an MDP2 task, on Cartpole with the client over a socket."""

import socket
import threading
import time
from collections.abc import Callable
from typing import Any

import gymnasium as gym
import isaaclab_tasks_experimental  # noqa: F401
import pytest
import torch
from isaaclab_experimental import mdp2
from isaaclab_experimental.envs import MDP2RLEnv
from isaaclab_teleop import AgentClient, AgentError, agent_action, requested_reset
from isaaclab_teleop.agent_client import encode_message, read_message

from isaaclab.utils import replace

from isaaclab_tasks.utils import resolve_task_config

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="Newton needs a GPU")

TASK = "Isaac-Cartpole-MDP2"
NUM_ENVS = 2
CALLER = 0.25  # The action that the program stepping the task passes, as a policy would


def make_agent(**options: Any) -> tuple[mdp2.Action, int]:
    """Return an action through which an agent gives Cartpole's cart action, and the port that the agent connects
    to."""
    with socket.create_server(("127.0.0.1", 0)) as free:
        port = free.getsockname()[1]
    options.setdefault("inputs", {"joint_pos": mdp2.Entity("robot").joint_pos})
    agent = agent_action(
        {"cart": mdp2.actions.joint_effort}, 1, action_description="cart effort", port=port, timeout=30.0, **options
    )
    return agent, port


def make_env(agent: mdp2.Action, ends_episodes: bool = False) -> MDP2RLEnv:
    """Return Cartpole with ``agent`` giving its cart action. With ``ends_episodes``, the agent's reset ends the
    episodes as a termination of the task."""
    env_cfg, _ = resolve_task_config(TASK, None, overrides=["physics=newton_mjwarp"])
    env_cfg.sim.device = "cuda:0"
    env_cfg.scene.num_envs = NUM_ENVS
    terminations = {"agent_reset": requested_reset(agent)} if ends_episodes else {}
    env_cfg.task = replace(
        env_cfg.task,
        actions={**env_cfg.task.actions, "agent": agent},
        terminations={**env_cfg.task.terminations, **terminations},
    )
    return gym.make(TASK, cfg=env_cfg).unwrapped


def run_agent(port: int, script: Callable[[AgentClient], Any], stop: bool = True) -> tuple[threading.Thread, dict]:
    """Start ``script`` with a connected client in a thread, which stops the stepping program when it is done, or
    only disconnects without ``stop``."""
    outcome = {}

    def agent() -> None:
        with AgentClient(port=port, timeout_s=30.0) as client:
            try:
                outcome["result"] = script(client)
            except BaseException as error:
                outcome["error"] = error
            if stop:
                client.stop()

    thread = threading.Thread(target=agent, daemon=True)
    thread.start()
    return thread, outcome


def step_until_stopped(env: MDP2RLEnv, thread: threading.Thread, outcome: dict) -> Any:
    """Step the task as a program would until the agent stops it, and return what the agent's script returned."""
    with pytest.raises(SystemExit) as stopped:
        while True:
            env.step(torch.full((NUM_ENVS, 1), CALLER, device=env.device))
    assert stopped.value.code == 0
    thread.join(timeout=30.0)
    if "error" in outcome:
        raise outcome["error"]
    return outcome["result"]


def test_agent_reads_the_task_and_gives_its_action_for_the_steps_it_asks():
    """The agent reads the first world's observations and gives one action, which ``retarget`` turns into the action
    of each world and the task's own action scales; a waiting task steps only for the agent's commands."""

    def retarget(action: torch.Tensor, cart: torch.Tensor) -> torch.Tensor:
        """Return the agent's effort for the first world and its opposite for the second."""
        given.append((tuple(action.shape), cart.tolist()))
        return action * torch.tensor([[1.0], [-1.0]], device=action.device)

    def script(agent: AgentClient):
        info, before = agent.describe(), agent.observe()
        acted = agent.act([0.5], steps=3, observe=True)
        actions = env.state.actions.torch.clone()
        effort = env.scene["robot"].data.joint_effort_target.torch[:, 0].clone()
        return info, before, acted, actions, effort, agent.status()

    given = []
    robot = mdp2.Entity("robot")
    agent, port = make_agent(
        inputs={"joint_pos": robot.joint_pos, "cart": robot.joints("slider_to_cart")}, retarget=retarget
    )
    env = make_env(agent)
    try:
        env.reset()
        info, before, acted, actions, effort, status = step_until_stopped(env, *run_agent(port, script))
    finally:
        env.close()
    assert info["action"] == {"dim": 1, "description": "cart effort"} and info["wait"]
    # The agent reads the fields; the joints of the cart are for ``retarget`` alone.
    assert info["observation_shapes"] == {"joint_pos": [2]} and info["step_dt"] == pytest.approx(env.step_dt)
    assert list(before) == ["joint_pos"] and before["joint_pos"].shape == (2,)
    assert (info["step"], info["episodes"]) == (0, 0)
    assert (acted["applied_steps"], acted["step"], acted["episode_step"], acted["reset"]) == (3, 3, 3, False)
    assert acted["observations"]["joint_pos"][0] != before["joint_pos"][0]  # The cart moved
    assert given[0] == ((1,), [0])
    assert actions.flatten().tolist() == [0.5, -0.5] and effort.tolist() == [50.0, -50.0]
    assert status["step"] == 3  # No step ran between the agent's requests


def test_invalid_requests_are_refused_and_the_connection_goes_on():
    """A request that the task cannot serve gets an error, and the agent can go on with the next one. An action
    that ``retarget`` turns into one that is not finite ends the task, which tells the agent so as it closes."""

    def script(agent: AgentClient):
        errors = []
        for request in (
            lambda: agent.act([0.5, 0.5]),
            lambda: agent.act([float("nan")]),
            lambda: agent.act([0.5], steps=None),
            lambda: agent.observe(["joint_vel"]),
        ):
            with pytest.raises(AgentError) as refused:
                request()
            errors.append(str(refused.value))
        return errors, agent.act([0.5])["applied_steps"], agent.act([3e38])["stopped"]

    agent, port = make_agent(retarget=lambda action: (2.0 * action).repeat(NUM_ENVS, 1))
    env = make_env(agent)
    try:
        env.reset()
        thread, outcome = run_agent(port, script, stop=False)
        with pytest.raises(RuntimeError) as failed:
            while True:
                env.step(torch.full((NUM_ENVS, 1), CALLER, device=env.device))
        assert str(failed.value.__cause__) == "The action that 'retarget' returned must be finite."
    finally:
        env.close()
    thread.join(timeout=30.0)
    if "error" in outcome:
        raise outcome["error"]
    errors, applied, stopped = outcome["result"]
    expected = (
        "Actions have shape (2,)",
        "Actions must be finite",
        "A held command never completes",
        "Observations must be a list of names among ['joint_pos']",
    )
    assert all(error.startswith(start) for error, start in zip(errors, expected, strict=True)), errors
    assert applied == 1 and stopped


@pytest.mark.parametrize("ends_episodes", [False, True])
def test_episodes_end_by_the_agent_and_by_the_task(ends_episodes: bool):
    """The agent's reset starts new episodes after one more step, as a reset of the environment or as a termination
    of the task that times the episodes out, and an episode that the task ends cuts the agent's command short; both
    report the episode that ended."""

    def script(agent: AgentClient):
        agent.act([0.0], steps=2)
        asked = agent.reset()
        pushed = agent.act([1.0], steps=1000)  # The cart leaves its range long before
        return asked, pushed

    agent, port = make_agent()
    env = make_env(agent, ends_episodes)
    try:
        env.reset()
        asked, pushed = step_until_stopped(env, *run_agent(port, script))
    finally:
        env.close()
    assert (asked["reset"], asked["applied_steps"], asked["episodes"], asked["episode_step"]) == (True, 1, 1, 0)
    assert asked["last_episode"] == {"index": 0, "length": 3, "terminated": False, "time_out": ends_episodes}
    assert pushed["reset"] and pushed["applied_steps"] < 1000 and pushed["episodes"] == 2
    assert pushed["last_episode"] == {
        "index": 1,
        "length": pushed["applied_steps"],
        "terminated": True,
        "time_out": False,
    }


def test_task_that_does_not_wait_steps_on_and_takes_the_latest_command():
    """Without waiting, the steps go on in real time with the caller's action until the agent's first command, which
    then holds until the next one. The reply of a command comes when its steps have run with it. Every step starts
    no sooner than its time, also after one that work of the action, here a slow ``retarget``, held back for
    longer than four of them. The agent's reset ends the episodes as a termination of the task. An agent that
    floods the task while a command of its own runs is disconnected, and the program ends when its agent
    disconnects, if the action says so."""
    slow = []

    def retarget(action: torch.Tensor) -> torch.Tensor:
        """Give every world the agent's action, after more than four control steps for the first one of 0.75."""
        if float(action[0]) == 0.75 and not slow:
            slow.append(True)
            time.sleep(0.07)
        return action.repeat(NUM_ENVS, 1)

    def script(agent: AgentClient):
        first = agent.status()["step"]
        agent.act([0.5], steps=None, wait=False)
        replaced, asked = agent.act([0.75], steps=6), agent.reset()
        # While its last command runs, the agent sends more than the task queues for it.
        agent._connection.sendall(encode_message({"op": "act", "steps": 1000}, {"actions": [0.25]}) + bytes(1200000))
        try:
            refused = read_message(agent._connection)[0]
        except OSError:  # The task closed the connection with bytes of the agent unread, which resets it
            refused = {"ok": False}
        return first, replaced, asked, refused

    agent, port = make_agent(on_missing=mdp2.OnMissing.HOLD, stop_on_disconnect=True, retarget=retarget)
    env = make_env(agent, ends_episodes=True)
    try:
        env.reset()
        for _ in range(3):
            env.step(torch.full((NUM_ENVS, 1), CALLER, device=env.device))
        assert (env.state.actions.torch == CALLER).all()
        thread, outcome = run_agent(port, script, stop=False)
        seen, ends, start = [], [], time.monotonic()
        with pytest.raises(SystemExit):
            for _ in range(2000):  # The agent disconnects long before
                env.step(torch.full((NUM_ENVS, 1), CALLER, device=env.device))
                seen.append(float(env.state.actions.torch[0, 0]))
                ends.append(time.monotonic())
        elapsed = time.monotonic() - start
        thread.join(timeout=30.0)
    finally:
        env.close()
    if "error" in outcome:
        raise outcome["error"]
    first, replaced, asked, refused = outcome["result"]
    assert first >= 3  # The steps before the agent connected
    # Three steps ran before the first that is seen, so these are the steps that had run when the reply came.
    ran = seen[: replaced["step"] - 3]
    # Each action holds from the step after its command until the next command's.
    assert sorted(set(ran), key=ran.index) == [CALLER, 0.5, 0.75]
    assert ran.count(0.75) == replaced["applied_steps"] == 6 and not replaced["reset"]
    assert asked["reset"] and asked["last_episode"]["time_out"] and not asked["last_episode"]["terminated"]
    # The task dropped the agent, which ended the program, long before the agent's last command was complete.
    assert not refused["ok"] and len(seen) - (asked["step"] - 3) <= 12
    assert elapsed >= (len(seen) - 1.5) * env.step_dt  # No step started before its time
    # Nor did steps make up for a late one in a burst: any five in a row took at least two steps' time.
    assert min(late - early for early, late in zip(ends, ends[5:])) >= 2 * env.step_dt


def test_requests_take_effect_although_their_agent_disconnects_at_once():
    """Requests that an agent sends together are answered in order. A reset and a stop take effect although the
    agent is gone before the task reads them, and the action then serves a second environment."""

    def send(*messages: bytes, replies: int = 0) -> list[dict[str, Any]]:
        """Send ``messages`` in one write once the task listens, return the headers of as many ``replies``, and
        disconnect."""
        deadline = time.monotonic() + 30.0
        while True:
            try:
                connection = socket.create_connection(("127.0.0.1", port), timeout=30.0)
                break
            except ConnectionRefusedError:  # The task listens from its first step on
                if time.monotonic() > deadline:
                    raise
                time.sleep(0.05)
        with connection:
            connection.sendall(b"".join(messages))
            return [read_message(connection)[0] for _ in range(replies)]

    def step() -> None:
        env.step(torch.full((NUM_ENVS, 1), CALLER, device=env.device))

    agent, port = make_agent()
    env = make_env(agent)
    try:
        env.reset()
        act = encode_message({"op": "act", "steps": 2}, {"actions": [0.5]})
        answered = []
        together = threading.Thread(
            target=lambda: answered.extend(send(act, encode_message({"op": "status"}), replies=2)), daemon=True
        )
        together.start()
        step()
        step()
        threading.Thread(target=send, args=(encode_message({"op": "reset", "wait": False}),), daemon=True).start()
        step()  # Answers the first agent where it starts, then runs for the reset, whose agent is gone
        together.join(timeout=30.0)
        assert [(reply.get("applied_steps"), reply["step"]) for reply in answered] == [(2, 2), (None, 2)]
        assert env.episode_length_buf.tolist() == [3, 3]
        with pytest.raises(RuntimeError, match="Build one action"):
            agent.term.start()  # As a second task group that uses the same action would
        threading.Thread(target=send, args=(encode_message({"op": "stop"}),), daemon=True).start()
        with pytest.raises(SystemExit) as stopped:
            for _ in range(3):
                step()
        assert stopped.value.code == 0
        assert env.episode_length_buf.tolist() == [1, 1]  # The reset started new episodes, of which one step ran
    finally:
        env.close()

    env = make_env(agent)
    try:
        env.reset()
        thread, outcome = run_agent(
            port, lambda client: (client.status()["episodes"], client.act([0.5])["applied_steps"])
        )
        assert step_until_stopped(env, thread, outcome) == (0, 1)
    finally:
        env.close()
