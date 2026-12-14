# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""An external agent as the input of an MDP2 task's actions."""

from __future__ import annotations

import logging
import select
import socket
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

import numpy as np
from isaaclab_experimental import mdp2

from .agent_client import DEFAULT_PORT, PROTOCOL_VERSION, decode_message, encode_message

logger = logging.getLogger(__name__)

_EPISODE_FIELDS = {
    "episode_length": mdp2.episode_length,
    "steps": mdp2.steps,
    "terminated": mdp2.terminated,
    "time_out": mdp2.time_out,
}
"""The fields from which the server tells the agent how the task's steps and episodes go."""

_WAIT_SLICE_S = 0.05
"""Longest that a ``compute`` of a waiting task looks at its sockets before it reports no command [s]."""

_SEND_TIMEOUT_S = 10.0
"""Longest a reply may take before the agent is disconnected [s]."""


def agent_action(
    outputs: Mapping[str, mdp2.FieldSelector],
    action_dim: int,
    *,
    inputs: Mapping[str, mdp2.FieldSelector] = MappingProxyType({}),
    action_description: str = "",
    host: str = "127.0.0.1",
    port: int = DEFAULT_PORT,
    on_missing: mdp2.OnMissing = mdp2.OnMissing.WAIT,
    timeout: float | None = None,
) -> mdp2.Action:
    """Return an action of an MDP2 task through which an agent in another process gives other actions of the task.

    The action is an :class:`~isaaclab_experimental.mdp2.ExternalTerm` that serves one agent at a time over a
    socket, with :class:`~isaaclab_teleop.AgentClient` as its client, and stands in for the policy for
    the actions that ``outputs`` names:

    .. code-block:: python

        actions = {
            "arm": mdp2.DirectAction(robot.joint_pos_target, ...),
            "agent": agent_action({"arm": mdp2.actions.arm}, 7, inputs={"joint_pos": robot.joint_pos}),
        }

    The agent reads ``inputs`` of the first world as its observations, and every world gets its action. Its
    ``reset`` request resets every world, and its ``stop`` request ends the program that steps the task. Anyone who
    can reach the address can drive the named actions, so keep the loopback address unless the network is trusted.

    Args:
        outputs: The actions of the task that the agent gives, by a name each, as in ``mdp2.actions.arm``.
        action_dim: The number of columns of these actions, which is the width of the agent's action vector.
        inputs: The fields that the agent reads, by the name it reads each under. The action reads
            ``mdp2.episode_length``, ``mdp2.steps``, ``mdp2.terminated`` and ``mdp2.time_out`` itself, under
            these names.
        action_description: The layout and units of the action vector, which ``describe`` reports as it is.
        host: The address to listen on.
        port: The port to listen on.
        on_missing: With ``WAIT``, a step waits, without advancing the physics, until the agent has a command for
            it, which gives the agent all the time it needs. With ``HOLD``, the steps go on: a command applies from
            the step after it arrives until the next one replaces it, and a world keeps the caller's action until
            the first command of its episode.
        timeout: The longest that a step waits for the agent [s] before it raises; None waits without limit.
    """
    server = _AgentServer(
        action_dim, action_description, tuple(inputs), host, port, waits=on_missing is mdp2.OnMissing.WAIT
    )
    term = mdp2.ExternalTerm(
        compute=server.compute,
        shape=("worlds", 0),
        on_missing=on_missing,
        timeout=timeout,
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
    start: int  # The step counter where the first step that applies it starts
    until: int | None  # The step counter at which it is complete; None until the episode ends or it is replaced
    wait: bool  # Whether its reply waits for its completion, which holds the agent's later requests back
    observe: list[str] | bool = False


def _stop(env: Any) -> None:
    """End the program that steps the task, as the agent asked. Launchers close the environment on the way out."""
    raise SystemExit(0)


class _AgentServer:
    """The socket of one :func:`agent_action`, and the command that its agent last gave.

    ``compute`` runs in the worker thread of the action's term, so the sockets have one user, and it returns at
    once or after a short look at the sockets, so the environment can close while a task waits for its agent.
    """

    def __init__(
        self, action_dim: int, description: str, names: tuple[str, ...], host: str, port: int, waits: bool
    ) -> None:
        self._action_dim, self._description, self._names = action_dim, description, names
        self._host, self._port, self._waits = host, port, waits
        self._server: socket.socket | None = None
        self._connection: socket.socket | None = None
        self._clear()

    def start(self) -> None:
        """Listen for an agent. A task config keeps its terms, so every environment of the config starts this
        object anew."""
        self._clear()
        self._server = socket.create_server((self._host, self._port), backlog=1)
        self._server.setblocking(False)
        mode = "waits for its agent" if self._waits else "steps without waiting for its agent"
        address = self._server.getsockname()
        logger.info(f"The agent action listens on {address[0]}:{address[1]} and {mode}.")

    def compute(self, post: Callable, **inputs: Any) -> np.ndarray | None:
        """Serve the agent's requests and return the action of its command for every world, or None while it has
        given none."""
        self._post, self._inputs = post, inputs
        step, length = int(inputs["steps"].flatten()[0]), int(inputs["episode_length"][0])
        self._step = step
        # A new episode starts at another step than the last one did, however many steps the calls are apart.
        ended = self._episode_start not in (None, step - length)
        if ended:
            flags = {name: bool(inputs[name][0]) if length == 0 else None for name in ("terminated", "time_out")}
            episode = {"index": self._state["episodes"], "length": step - length - self._episode_start, **flags}
            self._state.update(episodes=episode["index"] + 1, last_episode=episode)
            self._resetting = False
        self._episode_start = step - length
        self._state.update(step=step, episode_step=length)

        command = self._command
        if command is not None and (ended or (command.until is not None and step >= command.until)):
            self._command = None
            if command.wait:
                reply = {"applied_steps": step - command.start, "reset": ended, "stopped": False}
                self._send(reply, self._observations(command.observe) if command.observe else None)
        self._serve(_WAIT_SLICE_S if self._waits and self._command is None and not self._owes_step() else 0.0)
        if self._command is not None:
            self._last = self._command.action
        elif not self._owes_step():
            return None  # A waiting step asks again, and a holding one keeps the action that it has
        return np.tile(self._last, (len(inputs["episode_length"]), 1))

    def close(self) -> None:
        """Tell an agent whose reply is pending that the task stopped, and close the sockets."""
        if self._command is not None and self._command.wait:
            self._send({"applied_steps": self._step - self._command.start, "reset": False, "stopped": True})
        for endpoint in (self._connection, self._server):
            if endpoint is not None:
                endpoint.close()
        self._connection = self._server = None

    def _owes_step(self) -> bool:
        """Return whether a waiting task has to run a step for what the agent posted, also when the agent has gone
        since."""
        return self._waits and (self._stopping or self._resetting)

    def _clear(self) -> None:
        """Forget the agent's requests and the episodes of the last run."""
        self._buffer = bytearray()
        self._command: _Command | None = None
        self._last = np.zeros(self._action_dim, dtype=np.float32)  # The action of a step without a new one
        self._post: Callable | None = None
        self._stopping = False  # Whether the agent asked to end the program
        self._resetting = False  # Whether a reset that the agent asked for has not started its episodes yet
        self._inputs: dict[str, Any] = {}
        self._step = 0
        self._episode_start: int | None = None
        self._state: dict[str, Any] = {"step": 0, "episode_step": 0, "episodes": 0, "last_episode": None}

    def _serve(self, timeout: float) -> None:
        """Accept an agent and handle its requests, up to a command whose reply is pending; wait ``timeout`` [s]
        for the first of them."""
        while True:
            self._handle_buffered()
            if self._command is not None and self._command.wait:
                return
            endpoint = self._connection if self._connection is not None else self._server
            if not select.select([endpoint], [], [], timeout)[0]:
                return
            timeout = 0.0
            if self._connection is None:
                self._accept()
            else:
                self._read()

    def _accept(self) -> None:
        """Take the agent that connects."""
        try:
            self._connection, peer = self._server.accept()
        except OSError:
            return
        self._connection.setblocking(False)
        self._connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        logger.info(f"Agent connected from {peer[0]}:{peer[1]}.")

    def _read(self) -> None:
        """Take what the agent sent; an agent that closed its connection is dropped."""
        try:
            chunk = self._connection.recv(1 << 16)
        except BlockingIOError:
            return
        except OSError:
            chunk = b""
        if chunk:
            self._buffer += chunk
        else:
            self._drop()

    def _handle_buffered(self) -> None:
        """Handle the complete requests that were read, up to a command whose reply is pending, which holds the
        later ones back."""
        while self._connection is not None and not (self._command is not None and self._command.wait):
            try:
                message = decode_message(self._buffer)
            except ValueError as error:
                self._send({"ok": False, "error": str(error)})
                self._drop()
                return
            if message is None:
                return
            header, arrays, consumed = message
            del self._buffer[:consumed]
            self._handle(header, arrays)

    def _send(self, reply: dict[str, Any], arrays: dict[str, np.ndarray] | None = None) -> None:
        """Send a reply with the counters that every reply carries; an agent that does not take it is dropped."""
        if self._connection is None:
            return
        try:
            self._connection.settimeout(_SEND_TIMEOUT_S)
            self._connection.sendall(encode_message({"ok": True, **reply, **self._state}, arrays))
            self._connection.setblocking(False)
        except OSError:
            self._drop()

    def _drop(self) -> None:
        """Disconnect the agent, whose command and unread requests end with its connection."""
        if self._connection is None:
            return
        logger.info("Agent disconnected.")
        self._connection.close()
        self._connection, self._command = None, None
        self._buffer.clear()

    def _handle(self, header: dict[str, Any], arrays: dict[str, np.ndarray]) -> None:
        """Answer one request, or take it as the command of the next steps."""
        operation = header.get("op")
        try:
            if operation == "describe":
                self._send(self._describe())
            elif operation == "status":
                self._send({})
            elif operation == "observe":
                self._send({}, self._observations(header.get("groups")))
            elif operation in ("act", "reset"):
                self._command = self._parse_command(operation, header, arrays)
                if operation == "reset":
                    self._post(lambda env: env.reset())
                    self._resetting = True
                if not self._command.wait:
                    self._send({})
            elif operation == "stop":
                self._send({"stopped": True})
                self._post(_stop)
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
            self._observations(observe)
        if operation == "reset":
            # The episode goes on with the last action until the environment resets, which completes the request.
            return _Command(self._last, self._step, None, wait, observe)
        if steps is not None and (type(steps) is not int or steps < 1):
            raise ValueError("'steps' must be a positive integer, or null to hold the command.")
        if steps is None and wait:
            raise ValueError("A held command never completes; send it with wait=false.")
        if "actions" not in arrays:
            raise ValueError("'act' requires an 'actions' array.")
        action = np.asarray(arrays["actions"], dtype=np.float32)
        if action.shape not in ((self._action_dim,), (1, self._action_dim)):
            raise ValueError(f"Actions have shape {action.shape}; expected ({self._action_dim},).")
        if not np.isfinite(action).all():
            raise ValueError("Actions must be finite.")
        # A waiting step applies the command that it waited for; a holding one takes it where the next step starts.
        start = self._step if self._waits else self._step + 1
        until = None if steps is None else start + steps
        return _Command(action.reshape(self._action_dim), start, until, wait, observe)

    def _observations(self, names: Any = None) -> dict[str, np.ndarray]:
        """Return the first world's row of the observations that a request names, or of all of them."""
        if names is None or names is True:
            names = self._names
        elif not isinstance(names, list) or any(name not in self._names for name in names):
            raise ValueError(f"Observations must be a list of names among {list(self._names)}.")
        return {name: self._inputs[name][0].cpu().numpy() for name in names}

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
