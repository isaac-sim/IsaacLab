# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""An external agent as the input of an MDP2 task's actions."""

from __future__ import annotations

import logging
import socket
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from isaaclab_experimental import mdp2
from isaaclab_experimental.mdp2.terms import hook_arguments

from .agent_client import DEFAULT_PORT, PROTOCOL_VERSION, decode_message, encode_message
from .reset_request import ResetRequest

if TYPE_CHECKING:
    from isaaclab.sim import SimulationContext

logger = logging.getLogger(__name__)

_EPISODE_FIELDS = {
    "episode_length": mdp2.episode_length,
    "steps": mdp2.steps,
    "terminated": mdp2.terminated,
    "time_out": mdp2.time_out,
}
"""The fields from which the server tells the agent how the task's steps and episodes go."""

_REPLY_TIMEOUT_S = 10.0
"""Longest that the agent may take to read a reply, or to finish a request that it began, before it is disconnected
[s]."""

_QUEUED_BYTES_MAX = 1 << 20
"""Most that an agent may have sent without an answer, which bounds one request as well [bytes]."""

_READ_BYTES = 1 << 16
"""Most that one look at the socket reads [bytes]."""

_CATCH_UP = 0.1
"""How late a step may start, as a part of a control step, without making the step after it late too."""

_REQUESTS_PER_LOOK = 16
"""Most requests that one look at the socket answers, so that an agent that keeps sending holds no step back."""


def agent_action(
    outputs: Mapping[str, mdp2.FieldSelector],
    action_dim: int,
    *,
    inputs: Mapping[str, mdp2.FieldSelector | mdp2.SubsetSelector | mdp2.Entity] = MappingProxyType({}),
    retarget: Callable[..., torch.Tensor] | None = None,
    action_description: str = "",
    host: str = "127.0.0.1",
    port: int = DEFAULT_PORT,
    on_missing: mdp2.OnMissing = mdp2.OnMissing.WAIT,
    timeout: float | None = None,
    real_time: bool = True,
    stop_on_disconnect: bool = False,
) -> mdp2.Action:
    """Return an action of an MDP2 task through which an agent in another process gives other actions of the task.

    The action is an :class:`~isaaclab_experimental.mdp2.ExternalTerm` that serves one agent at a time over a
    socket, with :class:`~isaaclab_teleop.AgentClient` as its client, and stands in for the policy for
    the actions that ``outputs`` names. It holds one socket, so a task uses it once, and an update of the task
    keeps it as it is: build one action for each use.

    .. code-block:: python

        actions = {
            "arm": mdp2.DirectAction(robot.joint_pos_target, ...),
            "agent": agent_action({"arm": mdp2.actions.arm}, 7, inputs={"joint_pos": robot.joint_pos}),
        }

    The agent reads the fields among ``inputs`` of the first world as its observations, and the steps and
    episodes that its replies count are that world's; every world gets its action. Its ``reset`` request resets
    every world where the next step starts, or ends their episodes in its step if
    :func:`~isaaclab_teleop.requested_reset` is among the task's terminations. Its ``stop`` request ends the
    program that steps the task, with :class:`SystemExit`, before another step's physics.

    The action looks at its socket in the thread that steps, where each step starts, and answers a few requests
    at a time without waiting. There is no authentication: whoever can reach the address can read the named
    fields, give the named actions, reset the task and end its program. Other users of the machine can reach a
    loopback address, so run the task on a host that is trusted, and keep the loopback address unless the
    network is trusted too.

    Args:
        outputs: The actions of the task that the agent gives, by a name each, as in ``mdp2.actions.arm``.
        action_dim: The width of the agent's action vector: the number of columns of these actions, or what
            ``retarget`` takes.
        inputs: The fields that the agent reads, by the name it reads each under, and the subsets and scene entities
            that only ``retarget`` reads. The action reads ``mdp2.episode_length``, ``mdp2.steps``,
            ``mdp2.terminated`` and ``mdp2.time_out`` itself, under these names.
        retarget: Called for each step of a command with the agent's action, a tensor of shape ``(action_dim,)``,
            and the ``inputs`` that it names; returns the columns of the named actions for every world, shape
            ``(num_worlds, columns)``, which must be finite. With it the agent gives its action in units of its own,
            such as joint targets in radians for an action that the task scales. A step that has to run before the
            agent's first command gets an action of zeros. Without it, every world gets the agent's action as it is.
        action_description: The layout and units of the action vector, which ``describe`` reports as it is.
        host: The address to listen on, IPv4 or IPv6.
        port: The port to listen on.
        on_missing: With ``WAIT``, a step waits, without advancing the physics, until the agent has a command for
            it, which gives the agent all the time it needs; it ends the program if the last viewer closes
            meanwhile. With ``HOLD``, the steps go on: a command applies from the step after it arrives until the
            next one replaces it, and a world keeps the caller's action until the first command of its episode.
            With ``retarget``, which then runs every step for every world, a command goes on in a world that
            starts an episode, and ``retarget`` holds each step back for as long as it takes. A command of several
            steps that another one replaces before a step started is never applied. The steps of a command are
            those that ran with it.
        timeout: The longest that a step waits for the agent [s] before it raises; None waits without limit.
        real_time: Whether a task that does not wait for its agent starts each of its steps no sooner than one
            control step of time after the last one was due, so that the agent's commands reach the task at its
            own speed; a step that starts late by more than a tenth of a control step is not caught up with. A
            waiting task takes its pace from its agent.
        stop_on_disconnect: Whether the program that steps the task ends when its agent disconnects, also while a
            command of the agent runs, such as for a simulator that the agent's process started. Otherwise the
            task listens for the next agent, and a task that does not wait goes on with what it holds.
    """
    waits = on_missing is mdp2.OnMissing.WAIT
    server = _AgentServer(
        action_dim,
        action_description,
        tuple(name for name, selector in inputs.items() if isinstance(selector, mdp2.FieldSelector)),
        tuple(inputs),
        retarget,
        host,
        port,
        waits=waits,
        paced=real_time and not waits,
        stop_on_disconnect=stop_on_disconnect,
    )
    term = mdp2.ExternalTerm(
        compute=server.compute,
        shape=("worlds", 0),
        on_missing=on_missing,
        # In the thread that steps, which paces a task that does not wait and can end the program before a step.
        executor=mdp2.Executor.INLINE,
        timeout=timeout,
        init=server.bind,
        start=server.start,
        close=server.close,
    )
    return mdp2.Action(
        term, inputs={**inputs, **_EPISODE_FIELDS}, outputs=dict(outputs), params={"step_dt": mdp2.step_dt}
    )


@dataclass
class _Command:
    """An ``act`` or ``reset`` request, which spans control steps."""

    action: np.ndarray
    steps: int | None  # The number of steps that apply it; None until the episode ends or it is replaced
    wait: bool  # Whether its reply waits for its completion, which holds the agent's later requests back
    observe: list[str] | bool = False
    given: bool = False  # Whether the task holds its action, which it then keeps without being given it again
    applied: int = 0  # The steps that ran with it


class _AgentServer:
    """The socket of one :func:`agent_action`, and the command that its agent last gave.

    ``compute`` runs in the thread that steps the task, where each step starts, and never waits: a task that waits
    for its agent calls it again until it has a command, and a task that does not wait calls it once.
    """

    def __init__(
        self,
        action_dim: int,
        description: str,
        names: tuple[str, ...],
        arguments: tuple[str, ...],
        retarget: Callable | None,
        host: str,
        port: int,
        waits: bool,
        paced: bool,
        stop_on_disconnect: bool,
    ) -> None:
        self._action_dim, self._description = action_dim, description
        self._names = names  # The inputs that the agent reads
        self._arguments, self._retarget = arguments, retarget  # The inputs that retarget may name
        self._host, self._port, self._waits = host, port, waits
        self._paced, self._stop_on_disconnect = paced, stop_on_disconnect
        self.resets = ResetRequest()
        self._step_dt = 0.0  # Duration of one control step [s]
        self._sim: SimulationContext | None = None  # The simulation of the task that the action is part of
        self._live: Mapping[str, torch.Tensor] = {}  # The task's fields as they are now, by the names of the inputs
        self._server: socket.socket | None = None
        self._connection: socket.socket | None = None
        self._clear()

    def bind(self, ctx: mdp2.TermContext, step_dt: float) -> None:
        """Keep the simulation of the task and the duration of its control step. A task config keeps its terms, so
        every environment of the config binds this object anew, one after another; a second use in the environment
        that has it is refused, before it changes anything."""
        sim = ctx.scene_data.sim
        if self._sim is sim:
            raise ValueError(
                "This agent action is already part of this environment's task. It holds one socket: build one"
                " action, with 'agent_action', for each use, and keep it as it is in an update of the task."
            )
        self._sim, self._step_dt, self._live = sim, step_dt, ctx.inputs
        self.resets.bind(ctx)

    def start(self) -> None:
        """Listen for an agent."""
        if self._server is not None:
            raise RuntimeError("This agent action still runs in an environment that was not closed.")
        self._clear()
        family = socket.AF_INET6 if ":" in self._host else socket.AF_INET
        self._server = socket.create_server((self._host, self._port), family=family, backlog=1)
        self._server.setblocking(False)
        mode = "waits for its agent" if self._waits else "steps without waiting for its agent"
        address = self._server.getsockname()
        logger.info(f"The agent action listens on {address[0]}:{address[1]} and {mode}.")

    def compute(self, post: Callable, **inputs: Any) -> torch.Tensor | None:
        """Serve the agent's requests and return the action of its command for every world, or None while it has
        given none or the task holds what it got."""
        self._post, self._inputs = post, inputs
        step, length = int(inputs["steps"].flatten()[0]), int(inputs["episode_length"][0])
        if self._paced:
            self._pace()  # This call is of one step of a task that does not wait
        self._step = step
        self._settle()
        ended = self._follow_episode(step, length)
        command = self._command
        if command is not None and (ended or (command.steps is not None and command.applied >= command.steps)):
            self._command = None
            if command.wait:
                reply = {"applied_steps": command.applied, "reset": ended, "stopped": False}
                self._send(reply, self._observations(command.observe) if command.observe else None)
        self._serve()
        if self._stopping:
            raise SystemExit(0)  # Before the physics of the step that starts, as the agent asked or as it left
        command = self._command
        if command is None and not (self._waits and self._resetting):
            if self._waits and not self._sim.is_running():
                raise SystemExit(0)  # The last viewer closed while the step waited, which no later step could see
            return None  # A waiting step asks again, and one that does not wait keeps what it has
        if command is not None:
            self._last = command.action
            self._owed = self._sim.get_physics_step_count()
            if command.given:
                return None  # The task holds the columns, in the worlds that did not start an episode since
            command.given = not self._waits and self._retarget is None
        action = torch.as_tensor(self._last, device=self._sim.device)
        if self._retarget is None:
            return action.repeat(len(inputs["episode_length"]), 1)
        named = {name: inputs[name] for name in self._arguments}
        columns = self._retarget(action, **hook_arguments(self._retarget, named))
        if not torch.isfinite(columns).all():
            raise ValueError("The action that 'retarget' returned must be finite.")
        return columns

    def close(self) -> None:
        """Give an agent whose command waits for its reply that reply, with the steps that ran, close the sockets,
        and let go of the task, which another environment may then take the place of."""
        try:
            command = self._command
            if self._connection is not None and command is not None and command.wait:
                self._settle()
                # The reply tells of the step that ran last, if the task's fields can still be read: the episode
                # that ended in it, and what the agent observes after it if that completes the command.
                current = self._refresh()
                ended = current and self._follow_episode(
                    int(self._inputs["steps"].flatten()[0]), int(self._inputs["episode_length"][0])
                )
                complete = current and (ended or (command.steps is not None and command.applied >= command.steps))
                observations = self._observations(command.observe) if complete and command.observe else None
                self._send({"applied_steps": command.applied, "reset": ended, "stopped": True}, observations)
            if self._connection is not None and self._out:
                self._connection.settimeout(1.0)  # The last reply, which no later call would send on
                self._connection.sendall(self._out)
        except OSError:
            pass
        finally:
            for endpoint in (self._connection, self._server):
                if endpoint is not None:
                    endpoint.close()
            self._connection = self._server = self._sim = None
            self._live = {}
            self.resets.release()
            self._clear()

    def _clear(self) -> None:
        """Forget the agent's requests and the episodes of the last run, with what they kept of the task."""
        self._buffer = bytearray()  # What the agent sent and has no answer to yet
        self._buffer_since: float | None = None  # When a request that is not complete yet began to wait [s]
        self._out = bytearray()  # What the agent has not taken of its replies yet
        self._out_since: float | None = None  # When that began to wait [s]
        self._command: _Command | None = None
        self._last = np.zeros(self._action_dim, dtype=np.float32)  # The action of a step without a new one
        self._post: Callable | None = None
        self._stopping = False  # Whether the program ends where the next step starts
        self._resetting = False  # Whether a reset that the agent asked for has not ended its episodes yet
        self._inputs: dict[str, Any] = {}
        self._step = 0
        self._owed: int | None = None  # The simulation's physics steps before a step that the command is given for
        self._next_start = 0.0  # The time before which a paced task does not start its next step [s]
        self._episode_start: int | None = None
        self._ended_step: int | None = None  # The step at whose start an episode's end was last counted
        self._state: dict[str, Any] = {"step": 0, "episode_step": 0, "episodes": 0, "last_episode": None}

    def _pace(self) -> None:
        """Hold the step that starts back until one control step after the last one was due. A step that starts
        late by more than a part of a control step is not caught up with: the next one is due after it."""
        wait = self._next_start - time.monotonic()
        if wait > 0.0:
            time.sleep(wait)
        now = time.monotonic()
        late = now - self._next_start >= _CATCH_UP * self._step_dt
        self._next_start = (now if late else self._next_start) + self._step_dt

    def _settle(self) -> None:
        """Count the step that the command was last given for, if its physics ran since. A step that failed, or
        that the program did not get to, is not counted."""
        if self._owed is not None and self._command is not None and self._sim.get_physics_step_count() > self._owed:
            self._command.applied += 1
        self._owed = None

    def _follow_episode(self, step: int, length: int) -> bool:
        """Return whether an episode of the first world ended since the last step, counting it once however often
        the step calls. It ended if a new one started, or if the task says so, as for the last episode of a
        budget, after which none starts."""
        flags = {name: bool(self._inputs[name][0]) for name in ("terminated", "time_out")}
        restarted = self._episode_start not in (None, step - length)
        ended = step != self._ended_step and (restarted or any(flags.values()))
        if ended:
            self._ended_step = step
            finished = step - length - self._episode_start if restarted else length
            # How an episode ended is known in the step after it, or while the task still says so.
            known = flags if length == 0 or any(flags.values()) else dict.fromkeys(flags)
            episode = {"index": self._state["episodes"], "length": finished, **known}
            self._state.update(episodes=episode["index"] + 1, last_episode=episode)
            self._resetting = False
        self._episode_start = step - length
        self._state.update(step=step, episode_step=length)
        return ended

    def _refresh(self) -> bool:
        """Take the task's fields as they are now, for a reply that no step follows, and return whether they could
        be read: an update of the task keeps the action without binding it to the new fields."""
        live = self._live
        if "steps" not in live or int(live["steps"].flatten()[0]) < self._step:
            return False
        self._inputs = {**self._inputs, **live}
        return True

    def _serve(self) -> None:
        """Take what the agent sent and answer a few of its requests, without waiting, up to a command whose reply
        is pending."""
        if self._connection is None:
            self._accept()
        self._read()
        self._flush()
        for _ in range(_REQUESTS_PER_LOOK):
            # A reply that the agent has not taken, and a command whose reply is pending, hold later requests back.
            if self._connection is None or self._out or (self._command is not None and self._command.wait):
                return
            try:
                message = decode_message(self._buffer)
            except ValueError as error:
                self._refuse(str(error))
                return
            if message is None:
                break
            header, arrays, consumed = message
            del self._buffer[:consumed]
            self._handle(header, arrays)
        # A request that the agent began and does not finish holds the socket, which serves one agent.
        now = time.monotonic()
        if not self._buffer:
            self._buffer_since = None
        elif self._buffer_since is None:
            self._buffer_since = now
        elif now - self._buffer_since > _REPLY_TIMEOUT_S:
            self._refuse("The request was not completed in time.")

    def _accept(self) -> None:
        """Take the agent that connects, if one does."""
        try:
            self._connection, peer = self._server.accept()
        except OSError:
            return
        self._connection.setblocking(False)
        self._connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        logger.info(f"Agent connected from {peer[0]}:{peer[1]}.")

    def _read(self) -> None:
        """Take some of what the agent sent, also while a command of its own runs, so that an agent that has gone
        is noticed. An agent that closed its connection, or that sent more than a few requests' worth, is dropped."""
        if self._connection is None:
            return
        try:
            chunk = self._connection.recv(_READ_BYTES)
        except BlockingIOError:
            return
        except OSError:
            chunk = b""
        if not chunk:
            self._drop()
            return
        self._buffer += chunk
        if len(self._buffer) > _QUEUED_BYTES_MAX:
            self._refuse("Too many bytes sent ahead of their replies.")

    def _send(self, reply: dict[str, Any], arrays: dict[str, np.ndarray] | None = None) -> None:
        """Queue a reply with the counters that every reply carries, and send what the agent takes of it."""
        if self._connection is None:
            return
        try:
            message = encode_message({"ok": True, **reply, **self._state}, arrays)
        except ValueError as error:  # Observations that a message cannot carry
            message = encode_message({"ok": False, "error": str(error), **self._state})
        self._out += message
        self._flush()

    def _flush(self) -> None:
        """Send what the agent takes of its replies, without waiting; an agent that takes too long is dropped."""
        if self._connection is None or not self._out:
            self._out_since = None
            return
        try:
            sent = self._connection.send(self._out)
        except BlockingIOError:
            sent = 0
        except OSError:
            self._drop()
            return
        del self._out[:sent]
        now = time.monotonic()
        if not self._out:
            self._out_since = None
        elif self._out_since is None:
            self._out_since = now
        elif now - self._out_since > _REPLY_TIMEOUT_S:
            self._drop()

    def _refuse(self, error: str) -> None:
        """Tell the agent what is wrong with what it sent, and disconnect it."""
        self._send({"ok": False, "error": error})
        self._drop()

    def _drop(self) -> None:
        """Disconnect the agent, whose command and unread requests end with its connection."""
        if self._connection is None:
            return
        logger.info("Agent disconnected.")
        self._connection.close()
        self._connection, self._command = None, None
        self._buffer.clear()
        self._out.clear()
        self._buffer_since = self._out_since = None
        self._stopping = self._stopping or self._stop_on_disconnect

    def _handle(self, header: dict[str, Any], arrays: dict[str, np.ndarray]) -> None:
        """Answer one request, or take it as the command of the next steps."""
        operation = header.get("op")
        try:
            if operation == "describe":
                self._send(self._describe())
            elif operation == "status":
                self._send({})
            elif operation == "observe":
                self._send({}, self._observations(self._observed(header.get("groups"))))
            elif operation in ("act", "reset"):
                self._command = self._parse_command(operation, header, arrays)
                if operation == "reset":
                    self.resets.ask(self._post)
                    self._resetting = True
                if not self._command.wait:
                    self._send({})
            elif operation == "stop":
                self._send({"stopped": True})
                self._stopping = True
            else:
                raise ValueError(f"Unknown operation {operation!r}.")
        except (TypeError, ValueError) as error:
            self._send({"ok": False, "error": str(error)})

    def _parse_command(self, operation: str, header: dict[str, Any], arrays: dict[str, np.ndarray]) -> _Command:
        """Return the command of an ``act`` or ``reset`` request, or raise ValueError for what is wrong with it."""
        steps, wait, observe = header.get("steps", 1), header.get("wait", True), header.get("observe", False)
        if type(wait) is not bool:
            raise ValueError("'wait' must be a boolean.")
        if not isinstance(observe, bool):
            observe = self._observed(observe)
        if operation == "reset":
            # The episode goes on until the environment resets, which completes the request: a waiting step runs
            # with the last action, and a task that does not wait keeps what it has.
            return _Command(self._last, None, wait, observe, given=not self._waits)
        if steps is not None and (type(steps) is not int or steps < 1):
            raise ValueError("'steps' must be a positive integer, or null to hold the command.")
        if steps is None and wait:
            raise ValueError("A held command never completes; send it with wait=false.")
        if "actions" not in arrays:
            raise ValueError("'act' requires an 'actions' array.")
        action = np.array(arrays["actions"], dtype=np.float32)  # A copy: the message's arrays are read-only
        if action.shape not in ((self._action_dim,), (1, self._action_dim)):
            raise ValueError(f"Actions have shape {action.shape}; expected ({self._action_dim},).")
        if not np.isfinite(action).all():
            raise ValueError("Actions must be finite.")
        return _Command(action.reshape(self._action_dim), steps, wait, observe)

    def _observed(self, names: Any = None) -> list[str]:
        """Return the names of the observations that a request asks for, all of them without names, or raise
        ValueError for a name that the agent does not read."""
        if names is None or names is True:
            return list(self._names)
        if not isinstance(names, list) or any(name not in self._names for name in names):
            raise ValueError(f"Observations must be a list of names among {list(self._names)}.")
        return names

    def _observations(self, names: list[str] | bool) -> dict[str, np.ndarray]:
        """Return the first world's row of the named observations, or of all of them."""
        return {name: self._inputs[name][0].cpu().numpy() for name in self._observed(names)}

    def _describe(self) -> dict[str, Any]:
        """Return what an agent needs to know before its first command."""
        shapes = {name: list(self._inputs[name].shape[1:]) for name in self._names}
        action = {"dim": self._action_dim, "description": self._description}
        return {
            "protocol": PROTOCOL_VERSION,
            "action": action,
            "observation_shapes": shapes,
            "step_dt": self._inputs["step_dt"],
            "wait": self._waits,
        }
