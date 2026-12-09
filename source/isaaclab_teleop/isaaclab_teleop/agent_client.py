# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Wire format and reference client for an agent driving a task's action input.

A message is a 4-byte big-endian header length, a UTF-8 JSON object, and the
raw little-endian bytes of each array listed under the header's ``arrays`` key,
in order. Nothing is unpickled or evaluated, so a peer running generated code
cannot make the simulator execute it. This module needs only NumPy.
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
"""Default loopback port shared by the source configuration and this client."""

MAX_HEADER_BYTES = 1 << 20
MAX_PAYLOAD_BYTES = 1 << 28

_DTYPE = re.compile(r"[<|][biuf][1248]")


class AgentError(RuntimeError):
    """The simulator rejected a request; the connection remains usable."""


def encode_message(header: Mapping[str, Any], arrays: Mapping[str, Any] | None = None) -> bytes:
    """Frame a JSON header followed by the raw bytes of its arrays."""
    specs, chunks = [], []
    for name, value in (arrays or {}).items():
        array = np.asarray(value)
        array = array.astype(array.dtype.newbyteorder("<"), copy=False)
        if _DTYPE.fullmatch(array.dtype.str) is None:
            raise TypeError(f"Array {name!r} has unsupported dtype {array.dtype}.")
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
    plan, total = [], 0
    for spec in specs:
        if not isinstance(spec, dict) or not isinstance(spec.get("name"), str):
            raise ValueError("Every message array needs a name, dtype, and shape.")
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
    header = json.loads(body)
    if not isinstance(header, dict):
        raise ValueError("Message header must be a JSON object.")
    return header


def decode_message(buffer: bytes | bytearray) -> tuple[dict[str, Any], dict[str, np.ndarray], int] | None:
    """Parse one message from the start of ``buffer``.

    Returns:
        The header, its arrays, and the number of bytes consumed, or ``None``
        until the message is complete.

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


def _receive(connection: socket.socket, size: int) -> bytes:
    data = bytearray()
    while len(data) < size:
        chunk = connection.recv(min(size - len(data), 1 << 20))
        if not chunk:
            raise ConnectionError("The simulator closed the agent connection.")
        data += chunk
    return bytes(data)


def read_message(connection: socket.socket) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Block until one complete message arrives on ``connection``."""
    (size,) = struct.unpack(">I", _receive(connection, 4))
    if size > MAX_HEADER_BYTES:
        raise ValueError("Message header exceeds the protocol limit.")
    header = _parse_header(_receive(connection, size))
    arrays = {}
    for name, dtype, shape, size in _array_plan(header):
        arrays[name] = np.frombuffer(_receive(connection, size), dtype=dtype).reshape(shape)
    return header, arrays


class AgentClient:
    """Blocking client for :class:`~isaaclab_teleop.AgentSource`.

    Every method sends one request and returns the simulator's reply as a
    dictionary; observations requested with it appear under ``"observations"``.
    Requests are answered in order, at the boundary between two control steps.
    Every reply carries ``step``, ``episode_step``, the number of finished
    ``episodes``, and ``last_episode`` with that episode's termination terms.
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
            host: Address the source listens on.
            port: Port the source listens on.
            connect_timeout_s: Longest wait for the source to accept [s].
            timeout_s: Longest wait for any reply [s]; ``None`` waits indefinitely,
                which a source that waits for its agent requires.
        """
        deadline = time.monotonic() + connect_timeout_s
        while True:
            try:
                self._connection = socket.create_connection((host, port), timeout=5.0)
                break
            except OSError:
                if time.monotonic() >= deadline:
                    raise
                time.sleep(0.2)
        self._connection.settimeout(timeout_s)
        self._connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

    def __enter__(self) -> AgentClient:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def describe(self) -> dict[str, Any]:
        """Return the action layout, observation groups, and step duration."""
        return self._request({"op": "describe"})

    def status(self) -> dict[str, Any]:
        """Return only the counters that every reply carries."""
        return self._request({"op": "status"})

    def observe(self, groups: Sequence[str] | None = None) -> dict[str, np.ndarray]:
        """Return the latest observations of the controlled environment row.

        Args:
            groups: Observation groups to read; ``None`` reads every exposed group.
        """
        return self._request({"op": "observe", "groups": groups})["observations"]

    def act(
        self,
        actions: Any,
        *,
        steps: int | None = 1,
        wait: bool = True,
        observe: Sequence[str] | bool = False,
    ) -> dict[str, Any]:
        """Apply ``actions`` for the next control steps.

        Args:
            actions: Action vector in the source's configured layout.
            steps: Number of control steps to apply it for; ``None`` holds it until
                replaced, which requires ``wait=False``.
            wait: Whether the reply is deferred until the steps have been applied or
                the episode has ended, which the reply's ``reset`` field reports.
                ``stopped`` reports that playback ended first.
            observe: Observation groups to return with a deferred reply; ``True``
                returns every exposed group.
        """
        header = {"op": "act", "steps": steps, "wait": wait, "observe": _groups(observe)}
        return self._request(header, {"actions": np.asarray(actions, dtype=np.float32)})

    def release(
        self, *, steps: int | None = 1, wait: bool = True, observe: Sequence[str] | bool = False
    ) -> dict[str, Any]:
        """Yield the controlled action terms to the policy for the next control steps."""
        return self._request({"op": "release", "steps": steps, "wait": wait, "observe": _groups(observe)})

    def reset(self, *, wait: bool = True, observe: Sequence[str] | bool = False) -> dict[str, Any]:
        """End the current episode through the environment's ordinary reset."""
        return self._request({"op": "reset", "wait": wait, "observe": _groups(observe)})

    def stop(self) -> None:
        """End playback in an orderly way, as closing an operator's session does."""
        self._request({"op": "stop"})

    def close(self) -> None:
        """Close the connection; the source releases its action terms to the policy."""
        self._connection.close()

    def _request(self, header: dict[str, Any], arrays: Mapping[str, Any] | None = None) -> dict[str, Any]:
        self._connection.sendall(encode_message(header, arrays))
        reply, observations = read_message(self._connection)
        if not reply.get("ok", False):
            raise AgentError(reply.get("error", "The simulator rejected the request."))
        reply["observations"] = observations
        return reply


def _groups(observe: Sequence[str] | bool) -> list[str] | bool:
    return observe if isinstance(observe, bool) else list(observe)
