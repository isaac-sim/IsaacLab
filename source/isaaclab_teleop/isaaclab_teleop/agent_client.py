# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Wire format and reference client for an agent that gives actions of an MDP2 task.

A message is a 4-byte big-endian header length, a UTF-8 JSON object, and the raw little-endian bytes of each array
listed under the header's ``arrays`` key, in order. Nothing is unpickled or evaluated, so a peer running generated
code cannot make the simulator execute it. This module imports only the standard library and NumPy.
"""

from __future__ import annotations

import json
import math
import re
import socket
import struct
import time
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

PROTOCOL_VERSION = 1
"""Version reported by ``describe``; incremented on an incompatible change."""

DEFAULT_PORT = 5730
"""Default loopback port shared by :func:`~isaaclab_teleop.agent_action` and this client."""

MAX_HEADER_BYTES = 1 << 20
"""Largest JSON header of a message [bytes]."""

MAX_PAYLOAD_BYTES = 1 << 28
"""Largest total size of the arrays of a message [bytes]."""

_DTYPE = re.compile(r"[<|](?:b1|[iu][1248]|f[248])")
"""The array types of the wire format: booleans, integers and floats, little-endian."""


class AgentError(RuntimeError):
    """The simulator rejected a request; the connection remains usable."""


def encode_message(header: Mapping[str, Any], arrays: Mapping[str, Any] | None = None) -> bytes:
    """Frame a JSON header followed by the raw bytes of its arrays.

    Raises:
        TypeError: If an array has a type that the wire format does not carry.
        ValueError: If the header or the arrays are larger than a peer accepts, before the arrays are copied.
    """
    specs, chunks, total = [], [], 0
    for name, value in (arrays or {}).items():
        array = np.asarray(value)
        array = array.astype(array.dtype.newbyteorder("<"), copy=False)
        if _DTYPE.fullmatch(array.dtype.str) is None:
            raise TypeError(f"Array {name!r} has unsupported dtype {array.dtype}.")
        total += array.nbytes
        if total > MAX_PAYLOAD_BYTES:
            raise ValueError("Message arrays exceed the protocol limit.")
        specs.append({"name": name, "dtype": array.dtype.str, "shape": list(array.shape)})
        chunks.append(array.tobytes())
    body = json.dumps({**header, "arrays": specs}, separators=(",", ":")).encode()
    if len(body) > MAX_HEADER_BYTES:
        raise ValueError("Message header exceeds the protocol limit.")
    return b"".join((struct.pack(">I", len(body)), body, *chunks))


def _array_plan(header: dict[str, Any]) -> list[tuple[str, np.dtype, tuple[int, ...], int]]:
    """Validate the declared arrays before any payload byte is trusted."""
    specs = header.pop("arrays", [])
    if not isinstance(specs, list):
        raise ValueError("Message 'arrays' must be a list.")
    plan, total, names = [], 0, set()
    for spec in specs:
        if not isinstance(spec, dict) or not isinstance(spec.get("name"), str):
            raise ValueError("Every message array needs a name, dtype, and shape.")
        if spec["name"] in names:
            raise ValueError(f"Array {spec['name']!r} is declared twice.")
        names.add(spec["name"])
        code, shape = spec.get("dtype"), spec.get("shape")
        if not isinstance(code, str) or _DTYPE.fullmatch(code) is None:
            raise ValueError(f"Array {spec['name']!r} has unsupported dtype {code!r}.")
        if not isinstance(shape, list) or any(type(n) is not int or n < 0 for n in shape):
            raise ValueError(f"Array {spec['name']!r} has an invalid shape.")
        dtype = np.dtype(code)
        size = dtype.itemsize * math.prod(shape)
        total += size
        if total > MAX_PAYLOAD_BYTES:
            raise ValueError("Message arrays exceed the protocol limit.")
        plan.append((spec["name"], dtype, tuple(shape), size))
    return plan


def _parse_header(body: bytes) -> dict[str, Any]:
    """Return the JSON object of a message header, or raise ValueError for anything else."""
    try:
        header = json.loads(body)
    except RecursionError as error:
        raise ValueError("Message header is nested too deeply.") from error
    if not isinstance(header, dict):
        raise ValueError("Message header must be a JSON object.")
    return header


def decode_message(buffer: bytes | bytearray) -> tuple[dict[str, Any], dict[str, np.ndarray], int] | None:
    """Parse one message from the start of ``buffer``.

    Returns:
        The header, its arrays, and the number of bytes consumed, or ``None`` until the message is complete.

    Raises:
        ValueError: If the message violates the wire format.
    """
    if len(buffer) < 4:
        return None
    (size,) = struct.unpack_from(">I", buffer)
    if size > MAX_HEADER_BYTES:
        raise ValueError("Message header exceeds the protocol limit.")
    if len(buffer) < 4 + size:
        return None
    header = _parse_header(bytes(buffer[4 : 4 + size]))
    plan = _array_plan(header)
    offset = 4 + size
    if len(buffer) < offset + sum(size for *_, size in plan):
        return None
    arrays = {}
    for name, dtype, shape, size in plan:
        arrays[name] = np.frombuffer(bytes(buffer[offset : offset + size]), dtype=dtype).reshape(shape)
        offset += size
    return header, arrays, offset


def _receive(connection: socket.socket, size: int, deadline: float | None = None) -> bytes:
    """Block until ``size`` bytes arrived on ``connection``, and return them; raise TimeoutError once the time
    ``deadline`` on the monotonic clock [s] has passed, however many of them arrived."""
    data = bytearray()
    while len(data) < size:
        if deadline is not None:
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                raise TimeoutError("The message did not arrive in time.")
            connection.settimeout(remaining)
        chunk = connection.recv(min(size - len(data), 1 << 20))
        if not chunk:
            raise ConnectionError("The simulator closed the agent connection.")
        data += chunk
    return bytes(data)


def read_message(
    connection: socket.socket, deadline: float | None = None
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Block until one complete message arrives on ``connection``.

    Args:
        connection: The connection to read from.
        deadline: The time on the monotonic clock [s] by which the whole message has to arrive; ``None`` leaves
            the connection's own timeout, which bounds each read.
    """
    (size,) = struct.unpack(">I", _receive(connection, 4, deadline))
    if size > MAX_HEADER_BYTES:
        raise ValueError("Message header exceeds the protocol limit.")
    header = _parse_header(_receive(connection, size, deadline))
    arrays = {}
    for name, dtype, shape, size in _array_plan(header):
        arrays[name] = np.frombuffer(_receive(connection, size, deadline), dtype=dtype).reshape(shape)
    return header, arrays


class AgentClient:
    """Blocking client for a task that takes its actions from :func:`~isaaclab_teleop.agent_action`.

    Every method sends one request and returns the simulator's reply as a dictionary; observations requested with
    it appear under ``"observations"``. Requests are answered in order, where a control step starts. Every reply
    carries the counters of the task's first world: ``step``, ``episode_step``, the number of finished ``episodes``,
    and ``last_episode`` with that episode's length and whether it ``terminated`` or reached its ``time_out``. A
    request that fails part-way, such as on a reply that takes longer than ``timeout_s``, closes the connection,
    since its late reply would answer the next request.

    This module needs NumPy and the standard library only, but importing it as part of ``isaaclab_teleop`` needs
    Isaac Lab installed where the agent runs.
    """

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = DEFAULT_PORT,
        *,
        connect_timeout_s: float = 60.0,
        timeout_s: float | None = None,
    ) -> None:
        """Connect, retrying while the simulator is still starting.

        Args:
            host: Address the task listens on.
            port: Port the task listens on.
            connect_timeout_s: Longest wait for the task to accept [s], over every attempt.
            timeout_s: Longest wait for a whole reply [s]; ``None`` waits indefinitely, which a task that waits for
                its agent requires.
        """
        deadline = time.monotonic() + connect_timeout_s
        while True:
            try:
                attempt = max(min(5.0, deadline - time.monotonic()), 0.001)
                self._connection = socket.create_connection((host, port), timeout=attempt)
                break
            except OSError:
                time.sleep(max(min(0.2, deadline - time.monotonic()), 0.0))
                if time.monotonic() >= deadline:
                    raise
        self._timeout_s = timeout_s
        self._connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

    def __enter__(self) -> AgentClient:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def describe(self) -> dict[str, Any]:
        """Return the action layout, the shape of every observation, and the duration of a control step."""
        return self._request({"op": "describe"})

    def status(self) -> dict[str, Any]:
        """Return only the counters that every reply carries."""
        return self._request({"op": "status"})

    def observe(self, groups: Sequence[str] | None = None) -> dict[str, np.ndarray]:
        """Return the latest observations of the first world.

        Args:
            groups: Names of the observations to read; ``None`` reads every one.
        """
        return self._request({"op": "observe", "groups": groups})["observations"]

    def act(
        self,
        actions: Sequence[float] | np.ndarray,
        *,
        steps: int | None = 1,
        wait: bool = True,
        observe: Sequence[str] | bool = False,
    ) -> dict[str, Any]:
        """Apply ``actions`` for the next control steps.

        Args:
            actions: Action vector in the layout that ``describe`` reports.
            steps: Number of control steps to apply it for; ``None`` holds it until replaced, which requires
                ``wait=False``.
            wait: Whether the reply is deferred until the steps have run or the episode has ended, which the
                reply's ``reset`` field reports. ``stopped`` reports that the task closed first; ``applied_steps``
                then counts the steps that ran. Without it, a command that the next one replaces before a step
                started is never applied.
            observe: Names of the observations to return with a deferred reply; ``True`` returns every one. A
                reply that is ``stopped`` has them only if every step of the command ran.
        """
        header = {"op": "act", "steps": steps, "wait": wait, "observe": _groups(observe)}
        return self._request(header, {"actions": np.asarray(actions, dtype=np.float32)})

    def reset(self, *, wait: bool = True, observe: Sequence[str] | bool = False) -> dict[str, Any]:
        """Start new episodes in every world. One more step runs first, with the last action or one of zeros: the
        worlds reset where the step after it starts, or, with :func:`~isaaclab_teleop.requested_reset` among the
        task's terminations, their episodes end in it. Without that termination an episode budget starts over."""
        return self._request({"op": "reset", "wait": wait, "observe": _groups(observe)})

    def stop(self) -> None:
        """End the program that steps the task, with exit status 0, before another step runs."""
        self._request({"op": "stop"})

    def close(self) -> None:
        """Close the connection; the task then listens for the next agent, unless it ends with its agent."""
        self._connection.close()

    def _request(self, header: dict[str, Any], arrays: Mapping[str, Any] | None = None) -> dict[str, Any]:
        """Send one request and return its reply, or raise :class:`AgentError` if the simulator rejected it."""
        message = encode_message(header, arrays)
        deadline = None if self._timeout_s is None else time.monotonic() + self._timeout_s
        try:
            self._connection.settimeout(self._timeout_s)
            self._connection.sendall(message)
            reply, observations = read_message(self._connection, deadline)
        except (OSError, ValueError):
            self._connection.close()  # The reply that is still due would answer the next request
            raise
        if not reply.get("ok", False):
            raise AgentError(reply.get("error", "The simulator rejected the request."))
        reply["observations"] = observations
        return reply


def _groups(observe: Sequence[str] | bool) -> list[str] | bool:
    """Return the ``observe`` field of a request, which JSON carries as a list or a boolean."""
    return observe if isinstance(observe, bool) else list(observe)
