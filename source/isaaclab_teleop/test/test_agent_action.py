# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for an external agent as the input of an MDP2 task, on Cartpole with the client over a socket."""

import socket
import threading
import time
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any

import gymnasium as gym
import isaaclab_tasks_experimental  # noqa: F401
import isaaclab_teleop.agent_input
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


def make_env(agent: mdp2.Action, ends_episodes: bool = False, budget: int | None = None) -> MDP2RLEnv:
    """Return Cartpole with ``agent`` giving its cart action. With ``ends_episodes``, the agent's reset ends the
    episodes as a termination of the task. With ``budget``, the task runs that many episodes."""
    env_cfg, _ = resolve_task_config(TASK, None, overrides=["physics=newton_mjwarp"])
    env_cfg.sim.device = "cuda:0"
    env_cfg.scene.num_envs = NUM_ENVS
    env_cfg.episode_budget = budget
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
        for _ in range(20000):  # More steps than a script of these tests asks for, so that none goes on forever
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
        with pytest.raises(ValueError, match="The action that 'retarget' returned must be finite."):
            for _ in range(20000):
                env.step(torch.full((NUM_ENVS, 1), CALLER, device=env.device))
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
        while agent.status()["step"] < first + 2:  # Steps ran with the held command before the next one replaces it
            pass
        replaced, asked = agent.act([0.75], steps=6), agent.reset()
        # While its last command runs, the agent sends more than the task queues for it.
        flood = encode_message({"op": "act", "steps": 1000}, {"actions": [0.25]}) + bytes(1200000)
        try:
            agent._connection.sendall(flood)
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
    assert not refused["ok"] and len(seen) - (asked["step"] - 3) < 200
    assert elapsed >= (len(seen) - 1.5) * env.step_dt  # No step started before its time
    # Nor did steps make up for a late one in a burst: any five in a row took at least two steps' time.
    assert min(late - early for early, late in zip(ends, ends[5:])) >= 2 * env.step_dt


def test_requests_take_effect_although_their_agent_disconnects_at_once():
    """Requests that an agent sends together are answered in order. A reset and a stop take effect although the
    agent is gone before the task reads them, and the stop ends the program before another step runs. A second
    use in the environment that has the action is refused, and the action then serves a second environment."""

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
        with pytest.raises(ValueError, match="already part of this environment's task"):
            # As the task of a second group of worlds, or an update of the task that changes the action, would
            agent.term.init(SimpleNamespace(scene_data=env.scene_data, num_worlds=NUM_ENVS), step_dt=env.step_dt)
        threading.Thread(target=send, args=(encode_message({"op": "stop"}),), daemon=True).start()
        with pytest.raises(SystemExit) as stopped:
            for _ in range(3):
                step()
        assert stopped.value.code == 0
        # The reset started new episodes, and the stop ended the program before a step of them ran.
        assert env.episode_length_buf.tolist() == [0, 0]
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


def test_reset_completes_when_an_episode_budget_starts_no_new_episode():
    """With a budget of one episode, the agent's reset ends that episode as a termination of the task and no new
    one starts: the reset still completes, and reports the episode once."""

    def script(agent: AgentClient):
        agent.act([0.0], steps=2)
        return agent.reset(), agent.act([0.0], steps=2)

    agent, port = make_agent()
    env = make_env(agent, ends_episodes=True, budget=1)
    try:
        env.reset()
        asked, after = step_until_stopped(env, *run_agent(port, script))
        completed = env.episodes_completed
    finally:
        env.close()
    assert (asked["reset"], asked["applied_steps"], asked["episodes"], asked["episode_step"]) == (True, 1, 1, 3)
    assert asked["last_episode"] == {"index": 0, "length": 3, "terminated": False, "time_out": True}
    assert (after["reset"], after["applied_steps"], after["episodes"], after["episode_step"]) == (False, 2, 1, 5)
    assert completed == 1


class Task:
    """Stands in for the task of an agent action, without a simulator: its fields, which :meth:`run_step` moves on
    as a step of two worlds would, and its simulation, whose physics steps count the steps that ran."""

    def __init__(self, agent: mdp2.Action, observed: int = 2) -> None:
        self.term, self.posted, self.physics_steps, self.running = agent.term, [], 0, True
        self.server = agent.term.compute.__self__
        self.fields = {
            "steps": torch.zeros(2, dtype=torch.int32),
            "episode_length": torch.zeros(2, dtype=torch.int32),
            "terminated": torch.zeros(2, dtype=torch.bool),
            "time_out": torch.zeros(2, dtype=torch.bool),
            "joint_pos": torch.zeros(2, observed),
        }
        sim = SimpleNamespace(
            device="cpu", is_running=lambda: self.running, get_physics_step_count=lambda: self.physics_steps
        )
        self.ctx = SimpleNamespace(scene_data=SimpleNamespace(sim=sim), num_worlds=2, inputs=self.fields)
        self.term.init(self.ctx, step_dt=0.01)
        self.term.start()

    def poll(self) -> torch.Tensor | None:
        """Call the action where a step starts, with copies of the fields, as the task does."""
        fields = {name: field.clone() for name, field in self.fields.items()}
        return self.term.compute(post=self.posted.append, step_dt=0.01, **fields)

    def poll_until(self, done: Callable[[torch.Tensor | None], bool]) -> torch.Tensor | None:
        """Call the action until what it returns is ``done``, as a step that waits does, and return that."""
        for _ in range(2000):
            if done(columns := self.poll()):
                return columns
            time.sleep(0.001)
        raise TimeoutError("The action did not get to what the test waits for.")

    def run_step(self) -> None:
        """Move the fields and the simulation on by the step that the action was last called for."""
        self.physics_steps += 4
        self.fields["steps"] += 1
        self.fields["episode_length"] += 1
        self.fields["joint_pos"] += 0.5


def connect(port: int) -> socket.socket:
    """Return a connection of an agent to the task on ``port``, which a test reads from without waiting long."""
    connection = socket.create_connection(("127.0.0.1", port), timeout=10.0)
    connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    return connection


def test_replies_count_the_steps_that_ran_and_a_stop_ends_the_program_before_a_step():
    """Without a simulator: a waiting task gives the command's action until its steps ran, counting a step only once
    its physics ran, and replies with what the agent observes after them. A stop ends the program at once, with no
    further action and nothing left for a later step. A task that closes after a command's last step still gives
    its reply, with the observations after that step and the episode that ended in it, and lets go of the task."""
    agent, port = make_agent()
    task = Task(agent)
    with connect(port) as connection:
        connection.sendall(encode_message({"op": "act", "steps": 1, "observe": True}, {"actions": [0.5]}))
        assert task.poll_until(lambda columns: columns is not None).tolist() == [[0.5], [0.5]]
        assert task.poll().tolist() == [[0.5], [0.5]]  # The step did not run, as when it failed: asked again
        task.run_step()
        assert task.poll() is None  # The step ran, so the command is complete and the task waits for the next
        reply, observations = read_message(connection)
        assert (reply["applied_steps"], reply["step"], reply["stopped"]) == (1, 1, False)
        assert observations["joint_pos"].tolist() == [0.5, 0.5]

        connection.sendall(encode_message({"op": "stop"}))
        with pytest.raises(SystemExit):
            task.poll_until(lambda columns: columns is not None)
        assert read_message(connection)[0]["stopped"] and not task.posted
    task.term.close()

    agent, port = make_agent()
    task = Task(agent)
    with connect(port) as connection:
        connection.sendall(encode_message({"op": "act", "steps": 1, "observe": ["joint_pos"]}, {"actions": [0.25]}))
        assert task.poll_until(lambda columns: columns is not None).tolist() == [[0.25], [0.25]]
        task.run_step()
        task.term.close()
        reply, observations = read_message(connection)
        assert (reply["applied_steps"], reply["step"], reply["stopped"]) == (1, 1, True)
        assert observations["joint_pos"].tolist() == [0.5, 0.5] and not reply["reset"]

    agent, port = make_agent()
    task = Task(agent)
    with connect(port) as connection:
        connection.sendall(encode_message({"op": "reset"}))
        assert task.poll_until(lambda columns: columns is not None).tolist() == [[0.0], [0.0]]
        task.run_step()
        task.fields["time_out"].fill_(True)  # The step ended the episodes, as the termination of a reset does
        task.fields["episode_length"].zero_()
        task.term.close()
        reply = read_message(connection)[0]
        assert (reply["reset"], reply["stopped"], reply["episodes"], reply["step"]) == (True, True, 1, 1)
        assert reply["last_episode"] == {"index": 0, "length": 1, "terminated": False, "time_out": True}
    task.term.init(task.ctx, step_dt=0.01)  # The same simulation again, as nothing uses the action now


def test_task_that_does_not_wait_bounds_what_one_step_does_for_its_agent(monkeypatch):
    """Without a simulator: a task that does not wait gives a held command once, which the task then keeps in the
    worlds that go on with their episode, and starts its steps a control step apart without catching up with a
    late one. One step answers a
    few requests only, takes no more bytes than a few requests' worth, and drops an agent that does not finish a
    request or does not take its reply in time."""
    clock, slept = [100.0], []

    def sleep(duration: float) -> None:
        slept.append(round(duration, 6))
        clock[0] += duration

    monkeypatch.setattr(isaaclab_teleop.agent_input, "time", SimpleNamespace(monotonic=lambda: clock[0], sleep=sleep))
    monkeypatch.setattr(isaaclab_teleop.agent_input, "_QUEUED_BYTES_MAX", 4096)
    agent, port = make_agent(on_missing=mdp2.OnMissing.HOLD)
    task = Task(agent, observed=4_000_000)  # An observation that no socket buffer takes at once

    def dropped(connection: socket.socket) -> bool:
        """Poll the task and return whether it closed ``connection``, discarding what it sent before."""
        task.poll()
        connection.settimeout(0.05)
        try:
            while connection.recv(1 << 20):
                pass
        except TimeoutError:
            return False
        except OSError:
            pass
        return True

    with connect(port) as connection:
        connection.sendall(encode_message({"op": "act", "steps": None, "wait": False}, {"actions": [0.5]}))
        assert task.poll_until(lambda columns: columns is not None).tolist() == [[0.5], [0.5]]
        assert read_message(connection)[0]["ok"]
        task.run_step()
        clock[0] += 0.019  # A late step, after which the next one does not catch up
        assert task.poll() is None and slept == []
        task.run_step()
        clock[0] += 0.001
        assert task.poll() is None and slept == [0.009]
        task.run_step()
        clock[0] += 0.0105  # A little late, which does not make the next one late
        assert task.poll() is None and slept == [0.009]
        task.run_step()
        clock[0] += 0.005
        assert task.poll() is None and slept == [0.009, 0.0045]

        connection.sendall(encode_message({"op": "status"}) * 40)
        time.sleep(0.2)  # Until the requests are there to read
        task.poll()
        connection.settimeout(0.2)
        answered = bytearray()
        try:
            while True:
                answered += connection.recv(1 << 16)
        except TimeoutError:
            pass
        assert len(answered) == 16 * len(encode_message({"ok": True, **task.server._state}))
        for _ in range(3):
            task.poll()
        connection.settimeout(10.0)
        assert all(read_message(connection)[0]["ok"] for _ in range(24))

        # A request that is as long as the task queues is taken; one byte more is refused.
        filler = encode_message({"op": "status", "pad": "x" * 4096})
        connection.sendall(filler[:4096])
        time.sleep(0.2)
        assert not dropped(connection)
        connection.sendall(filler[4096:4097])
        time.sleep(0.2)
        assert dropped(connection)

    with connect(port) as connection:
        connection.sendall(b"\x00\x00")  # The start of a request that never completes
        time.sleep(0.2)
        assert not dropped(connection)
        clock[0] += 11.0
        assert dropped(connection)

    with connect(port) as connection:
        connection.sendall(encode_message({"op": "observe"}))  # A reply that the agent does not read
        time.sleep(0.2)
        task.poll()
        assert task.server._out  # More than the socket took
        clock[0] += 11.0
        task.poll()
        assert task.server._connection is None
    task.term.close()
