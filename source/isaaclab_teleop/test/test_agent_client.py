# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for the wire format and the client of an agent, without a simulator."""

import contextlib
import json
import socket
import struct
import threading
import time

import numpy as np
import pytest
from isaaclab_teleop.agent_client import (
    MAX_HEADER_BYTES,
    MAX_PAYLOAD_BYTES,
    AgentClient,
    AgentError,
    decode_message,
    encode_message,
    read_message,
)


def framed(header: object) -> bytes:
    """Return a message without arrays whose header is ``header`` as JSON, or as it is if it is bytes."""
    body = header if isinstance(header, bytes) else json.dumps(header).encode()
    return struct.pack(">I", len(body)) + body


def array(**spec: object) -> bytes:
    """Return a message that declares one array, with ``spec`` in place of its name, dtype and shape."""
    return framed({"arrays": [{"name": "actions", "dtype": "<f4", "shape": [1], **spec}]})


def test_message_carries_its_header_and_arrays():
    """A message decodes to the header and the arrays it was made of once it is complete, and leaves the bytes of
    the next one."""
    arrays = {"actions": np.arange(6, dtype=np.float32).reshape(2, 3), "flags": np.array([True, False])}
    message = encode_message({"op": "act", "steps": 2}, arrays)
    assert decode_message(message[:-1]) is None
    header, decoded, consumed = decode_message(message + b"next")
    assert header == {"op": "act", "steps": 2} and consumed == len(message)
    for name, value in arrays.items():
        assert decoded[name].dtype == value.dtype and (decoded[name] == value).all()


@pytest.mark.parametrize(
    "message",
    [
        pytest.param(struct.pack(">I", MAX_HEADER_BYTES + 1), id="header too long"),
        pytest.param(framed(b"{"), id="header not JSON"),
        pytest.param(framed([1]), id="header not an object"),
        pytest.param(framed(b"[" * 100000 + b"]" * 100000), id="header nested too deeply"),
        pytest.param(framed({"arrays": 1}), id="arrays not a list"),
        pytest.param(array(name=None), id="array without a name"),
        pytest.param(array(dtype="<f1"), id="dtype that NumPy does not have"),
        pytest.param(array(dtype=">f4"), id="big-endian dtype"),
        pytest.param(array(dtype="|O"), id="object dtype"),
        pytest.param(array(shape=[-1]), id="negative shape"),
        pytest.param(array(dtype="|u1", shape=[MAX_PAYLOAD_BYTES + 1]), id="arrays too large"),
    ],
)
def test_malformed_message_is_refused_with_a_value_error(message: bytes):
    """Whatever is wrong with a message, decoding it raises ValueError, which a task answers with an error reply."""
    with pytest.raises(ValueError):
        decode_message(message)


def test_client_keeps_its_connection_after_a_rejection_and_closes_it_after_a_lost_reply():
    """A request that the task rejects raises AgentError and the next one is answered. A request whose reply comes
    too late closes the connection, so that no later request takes that reply for its own."""

    def serve() -> None:
        connection, _ = server.accept()
        with connection:
            for reply in ({"ok": False, "error": "refused"}, {"ok": True, "step": 3}):
                read_message(connection)
                connection.sendall(encode_message(reply))
            read_message(connection)
            time.sleep(1.0)  # Longer than the client waits
            with contextlib.suppress(OSError):  # The client has closed its connection
                connection.sendall(encode_message({"ok": True, "step": 4}))

    with socket.create_server(("127.0.0.1", 0)) as server:
        thread = threading.Thread(target=serve, daemon=True)
        thread.start()
        with AgentClient(port=server.getsockname()[1], timeout_s=0.5) as client:
            with pytest.raises(AgentError, match="refused"):
                client.status()
            assert client.status()["step"] == 3
            with pytest.raises(TimeoutError):
                client.status()
            thread.join(timeout=30.0)  # The late reply has been sent, or could not be
            with pytest.raises(OSError):
                client.status()
