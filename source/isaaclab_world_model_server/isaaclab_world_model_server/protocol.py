# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Bounded messages between a world-model client in Isaac Lab and a world-model service.

Messages consist of a fixed network-order header, UTF-8 JSON metadata, and contiguous uint8 or float32 arrays, such
as start images, frames or model inputs. Array descriptors carry their shape, type and byte count; no executable
serialization or compressed payloads are accepted. The protocol has no authentication: use it on one machine, or
through a trusted tunnel.
"""

from __future__ import annotations

import json
import math
import os
import socket
import struct
from collections.abc import Sequence
from urllib.parse import urlsplit

import numpy as np

PROTOCOL_VERSION = 1
"""Message format version. A client and a service reject each other's messages when their versions differ."""
DEFAULT_ENDPOINT = (
    f"unix:///tmp/isaaclab-world-model-{os.getuid()}.sock"
    if hasattr(socket, "AF_UNIX") and hasattr(os, "getuid")
    else "tcp://127.0.0.1:5556"
)
"""Default service endpoint: a Unix socket only this user can open on Linux, local TCP elsewhere (Windows)."""
_ENDPOINT_FORMS = "unix:///absolute/path or tcp://host:port"
_MAX_UNIX_PATH_BYTES = 107
"""Longest Unix socket path [bytes]: Linux ``sun_path`` holds 108 bytes, including the terminating null."""
DEFAULT_TIMEOUT_S = 600.0
"""Default wait per request [s]. A chunk of many environments can take minutes."""
MAX_METADATA_BYTES = 64 * 1024
"""Largest JSON metadata of one message [bytes]. Prompts are the only long field; a longer message is rejected."""
MAX_ARRAYS = 16
"""Most arrays in one message: a step sends one per model input, a reset one array of start images."""
MAX_ARRAY_BYTES = 256 * 1024 * 1024
"""Largest array payload of one message [bytes], checked before any buffer is allocated. A chunk of 16 frames at
480 x 640 is 14.7 MB per environment, so the socket carries the frames of up to 17 environments; larger batches
need CUDA IPC, which sends no frames through the socket."""
_DTYPES = {"uint8": np.dtype(np.uint8), "float32": np.dtype(np.float32)}
"""Array types the protocol carries: images and frames are uint8, model inputs float32 or uint8."""
_MAX_DIMS = 5
"""Most dimensions of one array, enough for a batch of THWC chunks."""
_HEADER = struct.Struct("!4sIQ")
_MAGIC = b"ILWM"


def connect(endpoint: str, timeout: float = DEFAULT_TIMEOUT_S) -> socket.socket:
    """Connect to a ``unix:///path`` or ``tcp://host:port`` service with a finite timeout [s]."""
    family, address = parse_endpoint(endpoint)
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("The world-model timeout must be finite and positive.")
    try:
        if family == socket.AF_INET:
            connection = socket.create_connection(address, timeout=timeout)
            disable_nagle(connection)
            return connection
        connection = socket.socket(family, socket.SOCK_STREAM)
        try:
            connection.settimeout(timeout)
            connection.connect(address)
        except BaseException:
            connection.close()
            raise
        return connection
    except OSError as error:
        raise ConnectionError(
            f"No world-model service at {endpoint} ({error.strerror or error}); start the service, or pass the "
            "endpoint it serves."
        ) from error


def disable_nagle(connection: socket.socket) -> None:
    """Send small TCP messages at once; otherwise each step can wait for a delayed acknowledgment (40 ms on Linux)."""
    connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)


def parse_endpoint(endpoint: str) -> tuple[socket.AddressFamily, str | tuple[str, int]]:
    """Validate an endpoint without contacting the service.

    ``unix:///path`` names a Unix socket on this machine; ``tcp://host:port`` a TCP service, also on another machine.

    Returns:
        The socket family and its address: the socket path, or ``(host, port)``.

    Raises:
        ValueError: If the endpoint is malformed, or names a Unix socket where Unix sockets are unavailable.
    """
    if isinstance(endpoint, str) and endpoint.startswith("unix://"):
        path = endpoint[len("unix://") :]
        if not hasattr(socket, "AF_UNIX"):
            raise ValueError("Unix socket endpoints need Linux; use tcp://host:port on this platform.")
        if not path.startswith("/") or "\0" in path or len(path.encode()) > _MAX_UNIX_PATH_BYTES:
            raise ValueError(
                f"The world-model endpoint must have the form {_ENDPOINT_FORMS}, with a socket path of at most "
                f"{_MAX_UNIX_PATH_BYTES} bytes."
            )
        return socket.AF_UNIX, path
    try:
        parts = urlsplit(endpoint)
        host, port = parts.hostname, parts.port
    except (TypeError, ValueError) as exc:
        raise ValueError(f"The world-model endpoint must have the form {_ENDPOINT_FORMS}.") from exc
    if (
        parts.scheme != "tcp"
        or not host
        or port is None
        or not 0 < port < 65536
        or parts.username is not None
        or parts.password is not None
        or parts.path
        or parts.query
        or parts.fragment
    ):
        raise ValueError(f"The world-model endpoint must have the form {_ENDPOINT_FORMS}.")
    return socket.AF_INET, (host, port)


def send_message(sock: socket.socket, metadata: dict, arrays: Sequence[np.ndarray] = ()) -> None:
    """Send validated metadata and uint8 or float32 arrays, bounded to one message's size limit."""
    if not isinstance(metadata, dict) or "arrays" in metadata:
        raise ProtocolError("Message metadata must be a dictionary without an 'arrays' field.")
    if metadata.get("version", PROTOCOL_VERSION) != PROTOCOL_VERSION:
        raise ProtocolError("Unsupported world-model protocol version.")
    if len(arrays) > MAX_ARRAYS:
        raise ProtocolError("Too many arrays in one world-model message.")
    descriptors = []
    body_size = 0
    for array in arrays:
        if (
            not isinstance(array, np.ndarray)
            or array.dtype.name not in _DTYPES
            or not 1 <= array.ndim <= _MAX_DIMS
            or any(size <= 0 for size in array.shape)
        ):
            raise ProtocolError(
                f"World-model arrays must be nonempty uint8 or float32 arrays of 1 to {_MAX_DIMS} dimensions."
            )
        body_size += array.nbytes
        if body_size > MAX_ARRAY_BYTES:
            raise ProtocolError("The world-model array payload exceeds the message size limit.")
        descriptors.append({"shape": list(array.shape), "dtype": array.dtype.name, "nbytes": array.nbytes})
    envelope = {**metadata, "version": PROTOCOL_VERSION, "arrays": descriptors}
    try:
        encoded = json.dumps(envelope, separators=(",", ":"), allow_nan=False).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise ProtocolError("World-model metadata must be JSON serializable and finite.") from exc
    if not 0 < len(encoded) <= MAX_METADATA_BYTES:
        raise ProtocolError("World-model metadata exceeds the message size limit.")
    # One write for the header and metadata, so a small message leaves as one piece.
    sock.sendall(_HEADER.pack(_MAGIC, len(encoded), body_size) + encoded)
    for array in arrays:
        sock.sendall(memoryview(np.ascontiguousarray(array)).cast("B"))


def receive_message(sock: socket.socket) -> tuple[dict, list[np.ndarray]]:
    """Receive a bounded message, validating all descriptors before allocating array buffers."""
    magic, metadata_size, body_size = _HEADER.unpack(_receive_exact(sock, _HEADER.size))
    if magic != _MAGIC:
        raise ProtocolError("Invalid world-model protocol header.")
    if not 0 < metadata_size <= MAX_METADATA_BYTES or body_size > MAX_ARRAY_BYTES:
        raise ProtocolError("The world-model message exceeds the metadata or array size limit.")
    try:
        metadata = json.loads(_receive_exact(sock, metadata_size), parse_constant=_reject_constant)
    except (UnicodeDecodeError, ValueError, RecursionError) as exc:
        raise ProtocolError("Invalid JSON in world-model metadata.") from exc
    if not isinstance(metadata, dict) or type(metadata.get("version")) is not int:
        raise ProtocolError("World-model metadata must include an integer protocol version.")
    if metadata["version"] != PROTOCOL_VERSION:
        raise ProtocolError("Unsupported world-model protocol version.")
    descriptors = metadata.pop("arrays", None)
    if not isinstance(descriptors, list) or len(descriptors) > MAX_ARRAYS:
        raise ProtocolError("Invalid world-model array descriptor list.")
    sizes = []
    shapes = []
    dtypes = []
    for descriptor in descriptors:
        if not isinstance(descriptor, dict) or set(descriptor) != {"shape", "dtype", "nbytes"}:
            raise ProtocolError("Invalid world-model array descriptor.")
        shape = descriptor["shape"]
        size = descriptor["nbytes"]
        dtype = _DTYPES.get(descriptor["dtype"]) if isinstance(descriptor["dtype"], str) else None
        if (
            dtype is None
            or not isinstance(shape, list)
            or not 1 <= len(shape) <= _MAX_DIMS
            or any(type(dimension) is not int or dimension <= 0 for dimension in shape)
            or type(size) is not int
            or size != math.prod(shape) * dtype.itemsize
            or size > MAX_ARRAY_BYTES
        ):
            raise ProtocolError(
                f"World-model arrays must be bounded nonempty uint8 or float32 arrays of 1 to {_MAX_DIMS} dimensions."
            )
        sizes.append(size)
        shapes.append(tuple(shape))
        dtypes.append(dtype)
    if sum(sizes) != body_size:
        raise ProtocolError("World-model array descriptors do not match the payload size.")
    arrays = [
        np.frombuffer(_receive_exact(sock, size), dtype=dtype).reshape(shape)
        for size, shape, dtype in zip(sizes, shapes, dtypes)
    ]
    return metadata, arrays


def request(endpoint: str, metadata: dict, timeout: float = DEFAULT_TIMEOUT_S) -> tuple[dict, list[np.ndarray]]:
    """Perform a one-shot service request, raising on a failed service reply."""
    with connect(endpoint, timeout) as sock:
        send_message(sock, metadata)
        reply, arrays = receive_message(sock)
    check_reply(reply)
    return reply, arrays


def check_reply(reply: dict) -> None:
    """Validate a service result, preserving its diagnostic when an operation failed."""
    if type(reply.get("ok")) is not bool:
        raise ProtocolError("A world-model reply must include a boolean 'ok' field.")
    if not reply["ok"]:
        error = reply.get("error")
        if not isinstance(error, str):
            raise ProtocolError("A failed world-model reply must include an error message.")
        raise RuntimeError(f"The world-model service rejected the request: {error}")


class ProtocolError(ValueError):
    """Invalid or oversized world-model protocol data."""


def _receive_exact(sock: socket.socket, size: int) -> bytearray:
    buffer = bytearray(size)
    view = memoryview(buffer)
    offset = 0
    while offset < size:
        count = sock.recv_into(view[offset:])
        if count == 0:
            raise ConnectionError("The world-model connection closed before a complete message was received.")
        offset += count
    return buffer


def _reject_constant(value: str) -> None:
    raise ValueError(f"Nonfinite JSON value {value!r} is not supported.")
