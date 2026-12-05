# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""A world-model service: one resident model serves sessions to Isaac Lab clients, in its own process and environment.

A model provides :class:`ServedModel`. The service keeps its weights loaded between sessions, runs every model call
on one inference thread, and serves one session at a time. Each client connection asks for ``status``, then opens a
session for its environments, resets environments from start images, prompts and seeds, and steps all of them with
the inputs the model declares. Chunks return through the socket or, for a client on this machine, through a GPU
buffer shared by CUDA IPC.
"""

from __future__ import annotations

import logging
import os
import socket
import stat
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, suppress
from typing import TYPE_CHECKING, Protocol

import numpy as np
from isaaclab_world_model_transport.protocol import (
    DEFAULT_ENDPOINT,
    ProtocolError,
    disable_nagle,
    parse_endpoint,
    receive_message,
    send_message,
)
from isaaclab_world_model_transport.spec import checked_outputs, host_array, output_specs, tensor_specs

if TYPE_CHECKING:
    import torch

_LOGGER = logging.getLogger(__name__)

_IDLE_TIMEOUT_S = 600.0
"""Seconds a connection may stay silent before the service closes it, so a client that stopped without closing its
connection does not hold the model."""


class ServedSession(Protocol):
    """The environments of one client."""

    def reset(
        self, env_ids: list[int], images: np.ndarray | dict[str, np.ndarray], prompts: list[str], seeds: list[int]
    ) -> None:
        """Restart selected environments from typed reset inputs, or legacy uint8 images ``(K, H, W, 3)``."""

    def step(self, inputs: dict[str, np.ndarray]) -> torch.Tensor | np.ndarray | dict[str, torch.Tensor | np.ndarray]:
        """Predict the next chunk of every environment from the inputs the model declares, each ``(N, *shape)``, and
        return declared named tensors, or legacy uint8 RGB frames ``(N, chunk_length, H, W, 3)``."""

    def close(self) -> None:
        """Release the session's state; the weights stay loaded."""


class ServedModel(Protocol):
    """A resident model the service serves.

    Typed adapters also declare ``outputs`` and ``reset_inputs``, using the same tensor layout dictionaries as
    inputs, keyed by ``entity/attribute``. Omitting them preserves the single-view RGB interface.

    :attr:`capabilities` holds ``device`` (``"cuda:N"`` or ``"cpu"``), ``chunk_length``, ``fps``, ``image_size``
    ``[height, width]``, ``max_envs`` (an integer, or ``None`` for no limit) and ``inputs``: for each input a step
    needs, its per-environment ``shape`` and its ``dtype`` (``"float32"`` or ``"uint8"``). Input names that are
    :class:`~isaaclab_neural.world_model.WorldModelAttribute` values are written by the backend as they are; a client
    for a model with other inputs computes them from those.
    """

    capabilities: dict

    def warmup(self) -> None:
        """Prepare the model before the service accepts clients, such as compiling it."""

    def open_session(self, num_envs: int) -> ServedSession:
        """Open a session for ``num_envs`` environments."""

    def close(self) -> None:
        """Release the weights."""


def serve(
    model: ServedModel | Callable[[], ServedModel], endpoint: str = DEFAULT_ENDPOINT, *, warmup: bool = False
) -> None:
    """Reserve the endpoint, then serve a resident model until shutdown or interruption.

    A connection owns at most one session, and one session uses the model at a time; status and shutdown requests
    are answered during a session. A disconnect or a failed request closes the session and keeps the weights loaded.
    Model calls run on one persistent inference thread, since CUDA graph state is thread-local.

    Args:
        model: Loaded model, or a factory called only after the endpoint is reserved, so a busy or invalid endpoint
            fails before the weights load.
        endpoint: ``unix:///path`` for a Unix socket only this user can open, or ``tcp://host:port``. Use a loopback
            host, or a trusted tunnel: the protocol has no authentication.
        warmup: Call :meth:`ServedModel.warmup` before announcing that the service is ready.

    The service owns ``model`` and closes it on exit, including a failed startup.
    """
    socket_path = None
    state = None
    resource = None if callable(model) else model
    connections: set[socket.socket] = set()
    threads: list[threading.Thread] = []
    connections_lock = threading.Lock()
    try:
        family, address = parse_endpoint(endpoint)
        with socket.socket(family, socket.SOCK_STREAM) as listener:
            if family == socket.AF_INET:
                if os.name == "nt":
                    listener.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
                else:
                    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                listener.bind(address)
                endpoint = f"tcp://{address[0]}:{listener.getsockname()[1]}"
            else:
                _bind_private_unix_socket(listener, address)
                socket_path, socket_inode = address, os.stat(address).st_ino
            listener.listen(16)
            listener.settimeout(0.25)
            _LOGGER.info("World-model service reserved %s; loading the model.", endpoint)
            if resource is None:
                resource = model()
            state = _ServiceState(resource)
            state.transports, state.gpu_uuid, state.visible_gpus = state.executor.submit(_transports, resource).result()
            if warmup:
                state.executor.submit(resource.warmup).result()
            _LOGGER.info("World model ready at %s", endpoint)
            while not state.stopping.is_set():
                try:
                    connection, _ = listener.accept()
                except TimeoutError:
                    continue
                connection.settimeout(_IDLE_TIMEOUT_S)
                if family == socket.AF_INET:
                    disable_nagle(connection)
                with connections_lock:
                    connections.add(connection)
                thread = threading.Thread(
                    target=_handle_connection,
                    args=(connection, state, connections, connections_lock),
                    name="world-model-client",
                    daemon=True,
                )
                # Keep only live handlers so repeated status requests do not accumulate threads.
                threads = [thread for thread in threads if thread.is_alive()]
                threads.append(thread)
                thread.start()
    finally:
        try:
            if state is not None:
                state.stopping.set()
                with connections_lock:
                    for connection in connections:
                        with suppress(OSError):
                            connection.shutdown(socket.SHUT_RDWR)
                # In-flight inference and session cleanup complete before the model is released.
                for thread in threads:
                    thread.join()
                state.executor.submit(resource.close).result()
            elif resource is not None:
                resource.close()
        finally:
            if state is not None:
                state.executor.shutdown(wait=True)
            if socket_path is not None:
                with suppress(OSError):
                    # Another service may have replaced the file meanwhile; its socket stays.
                    if os.stat(socket_path).st_ino == socket_inode:
                        os.unlink(socket_path)


def _bind_private_unix_socket(listener: socket.socket, path: str) -> None:
    """Bind a Unix socket only this user can open, replacing the socket file of a stopped service."""
    with suppress(FileNotFoundError):
        if not stat.S_ISSOCK(os.lstat(path).st_mode):
            raise RuntimeError(f"{path} exists and is not a socket; choose another endpoint.")
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as probe:
            probe.settimeout(1.0)
            try:
                probe.connect(path)
            except ConnectionRefusedError:
                # Nothing listens on the file: a stopped service left it behind.
                os.unlink(path)
            except FileNotFoundError:
                pass
            except OSError as error:
                # A busy or inaccessible service can still be running; replacing its file would strand it.
                raise RuntimeError(f"Cannot tell whether a service is running at unix://{path}.") from error
            else:
                raise RuntimeError(f"A service is already running at unix://{path}.")
    # The process umask applies to the socket file; owner-only from the start leaves no window for other users.
    previous = os.umask(0o177)
    try:
        listener.bind(path)
    finally:
        os.umask(previous)


class _ServiceState:
    def __init__(self, model: ServedModel):
        output_specs(model.capabilities)
        tensor_specs(model.capabilities["inputs"])
        tensor_specs(model.capabilities.get("reset_inputs", {}))
        self.model = model
        self.stopping = threading.Event()
        self.ownership_lock = threading.Lock()
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="world-model-inference")
        self.owner: object | None = None
        self.transports: list[str] = ["socket"]
        self.gpu_uuid: str | None = None
        self.visible_gpus: list[str] = []


def _transports(model: ServedModel) -> tuple[list[str], str | None, list[str]]:
    """Return the offered transports and, for CUDA IPC, the UUID of the model's GPU and the UUIDs of the GPUs this
    service can see, one of which must be the client's.

    The device is read from its ``cuda:N`` name, so a model on the CPU is served through the socket only.
    """
    from isaaclab_world_model_transport import ipc

    kind, _, index = str(model.capabilities.get("device", "cpu")).partition(":")
    if kind != "cuda" or not ipc.available():
        return ["socket"], None, []
    return ["socket", "cuda_ipc"], ipc.gpu_uuid(int(index or 0)), ipc.visible_gpus()


def _run_inference(state: _ServiceState, function, *args, **kwargs):
    """Run a model call on the inference thread and return its result.

    The connection handler reads an ``OSError`` as the client disconnecting or idling. One raised by the model is a
    failed request, so it is raised as a ``RuntimeError``, which the handler reports to the client.
    """
    try:
        return state.executor.submit(function, *args, **kwargs).result()
    except OSError as exc:
        raise RuntimeError(f"{type(exc).__name__}: {exc}") from exc


class _FrameOutput:
    """The GPU buffer and event the service writes each chunk's frames to, for a client on this machine (CUDA IPC).

    The service owns both, and the client maps them. The client releases its mapping before it closes the session or
    disconnects, and the service frees them only after that.
    """

    def __init__(self, device: torch.device, count: int, capabilities: dict):
        from isaaclab_world_model_transport import ipc

        self.device = device
        with ExitStack() as created:
            self.buffers = {}
            for name, spec in output_specs(capabilities).items():
                buffer = ipc.SharedBuffer(device, (count, *spec.shape), dtype=spec.dtype)
                created.callback(buffer.close)
                self.buffers[name] = buffer
            self.ready = ipc.SharedEvent(device)
            created.callback(self.ready.close)
            self._created = created.pop_all()
        self.handles = {
            "outputs": {name: buffer.handle for name, buffer in self.buffers.items()},
            "output_ready": self.ready.handle,
        }
        if "outputs" not in capabilities:
            self.handles = {"output": self.buffers["camera/rgb"].handle, "output_ready": self.ready.handle}

    def write(self, frames: dict) -> None:
        """Copy a chunk into the buffer and record the event for the client's stream (inference thread)."""
        import torch

        for name, buffer in self.buffers.items():
            buffer.tensor.copy_(torch.as_tensor(frames[name], device=self.device))
        self.ready.record()
        # A GPU fault must reach the client as an error reply; its stream would otherwise wait on the event forever.
        torch.cuda.current_stream(self.device).synchronize()

    def close(self, *, peer_released: bool) -> None:
        """Free the buffer and event, or keep them until exit if the client may still have them mapped."""
        from isaaclab_world_model_transport import ipc

        if peer_released:
            self._created.close()
        else:
            ipc._KEPT.append(self._created.pop_all())


def _handle_connection(
    connection: socket.socket,
    state: _ServiceState,
    connections: set[socket.socket],
    connections_lock: threading.Lock,
) -> None:
    """Serve one client's requests: ``status``, ``open``, ``reset``, ``step``, ``close``, ``shutdown``.

    A failed reset or step ends the session, since the model may already have advanced its state.
    """
    token = object()
    session = None
    output: _FrameOutput | None = None
    client_released = False
    num_envs = 0
    capabilities = state.model.capabilities
    try:
        while not state.stopping.is_set():
            connection.settimeout(_IDLE_TIMEOUT_S)
            metadata, arrays = receive_message(connection)
            operation = metadata.get("op")
            if operation == "status":
                _check_fields(metadata, {"op", "version"}, arrays)
                with state.ownership_lock:
                    active = state.owner is not None
                send_message(
                    connection,
                    {
                        "ok": True,
                        "ready": not state.stopping.is_set(),
                        "capabilities": {
                            **capabilities,
                            "transports": state.transports,
                            "gpu_uuid": state.gpu_uuid,
                            "visible_gpus": state.visible_gpus,
                        },
                        "session_active": active,
                    },
                )
            elif operation == "open":
                _check_fields(metadata, {"op", "version", "num_envs"} | ({"transport"} & metadata.keys()), arrays)
                if session is not None:
                    raise RuntimeError("This connection already has a world-model session.")
                num_envs = metadata["num_envs"]
                if type(num_envs) is not int or num_envs < 1:
                    raise ValueError("A world-model session needs a positive num_envs.")
                if capabilities["max_envs"] is not None and num_envs > capabilities["max_envs"]:
                    raise ValueError(f"This world model serves at most {capabilities['max_envs']} environments.")
                transport = metadata.get("transport", "socket")
                if transport not in state.transports:
                    raise ValueError(f"This world-model service does not offer the {transport} transport.")
                with state.ownership_lock:
                    if state.owner is not None:
                        raise RuntimeError("The world model already serves a session; close it before connecting.")
                    state.owner = token
                session = _run_inference(state, state.model.open_session, num_envs)
                reply = {"ok": True}
                if transport == "cuda_ipc":
                    import torch

                    output = _run_inference(
                        state, _FrameOutput, torch.device(capabilities["device"]), num_envs, capabilities
                    )
                    reply["ipc"] = output.handles
                send_message(connection, reply)
            elif operation == "reset":
                fields = {"op", "version", "env_ids", "prompts", "seeds"}
                if capabilities.get("reset_inputs"):
                    fields.add("inputs")
                _check_fields(metadata, fields, arrays, allow_arrays=True)
                if session is None:
                    raise RuntimeError("Open a world-model session before resetting environments.")
                env_ids, prompts, seeds = _reset_arguments(metadata, num_envs)
                initial = _reset_inputs(metadata, arrays, capabilities, len(env_ids))
                _run_inference(state, session.reset, env_ids, initial, prompts, seeds)
                send_message(connection, {"ok": True})
            elif operation == "step":
                _check_fields(metadata, {"op", "version", "inputs"}, arrays, allow_arrays=True)
                if session is None:
                    raise RuntimeError("Open a world-model session before stepping it.")
                inputs = _step_inputs(metadata["inputs"], arrays, capabilities["inputs"], num_envs)
                if output is None:
                    frames = checked_outputs(_run_inference(state, session.step, inputs), capabilities, num_envs)
                    send_message(
                        connection, {"ok": True}, [host_array(frames[name]) for name in output_specs(capabilities)]
                    )
                else:
                    _run_inference(
                        state, lambda: output.write(checked_outputs(session.step(inputs), capabilities, num_envs))
                    )
                    send_message(connection, {"ok": True})
            elif operation == "close":
                _check_fields(metadata, {"op", "version"}, arrays)
                if session is not None:
                    _run_inference(state, session.close)
                    session = None
                if output is not None:
                    # The client released its mapping before it asked to close.
                    _run_inference(state, output.close, peer_released=True)
                    output = None
                with state.ownership_lock:
                    if state.owner is token:
                        state.owner = None
                send_message(connection, {"ok": True})
            elif operation == "shutdown":
                _check_fields(metadata, {"op", "version"}, arrays)
                send_message(connection, {"ok": True})
                state.stopping.set()
                break
            else:
                raise ProtocolError(
                    "Unknown world-model operation; expected status, open, reset, step, close or shutdown."
                )
    except ConnectionError:
        # The client disconnected. It releases the output buffer first, and a process's mappings end with it. The
        # service's own shutdown also ends the connection, which confirms nothing.
        client_released = not state.stopping.is_set()
    except OSError:
        pass
    except Exception as exc:
        if session is not None:
            _LOGGER.exception("World-model session failed.")
        with suppress(OSError):
            send_message(connection, {"ok": False, "error": f"{type(exc).__name__}: {exc}"})
    finally:
        try:
            if session is not None:
                state.executor.submit(session.close).result()
        except Exception:
            _LOGGER.exception("Failed to close a world-model session after its client disconnected.")
        finally:
            with state.ownership_lock:
                if state.owner is token:
                    state.owner = None
            try:
                if output is not None:
                    # Without the client's confirmation that it released the buffer, it stays allocated until exit.
                    with suppress(OSError):
                        connection.settimeout(_IDLE_TIMEOUT_S)
                    released = client_released or _await_disconnect(connection, state.stopping)
                    state.executor.submit(output.close, peer_released=released).result()
            finally:
                with connections_lock:
                    connections.discard(connection)
                connection.close()


def _await_disconnect(connection: socket.socket, stopping: threading.Event) -> bool:
    """Wait until the client closes the connection, discarding anything it still sends, up to the idle timeout.

    Returns:
        Whether the client closed the connection, which confirms that it released this service's buffers. An idle
        timeout or the service's own shutdown confirms nothing.
    """
    try:
        while connection.recv(65536):
            pass
    except ConnectionError:
        # The client's process reset the connection; its mappings end with it.
        pass
    except OSError:
        return False
    return not stopping.is_set()


def _check_fields(metadata: dict, fields: set[str], arrays: list[np.ndarray], *, allow_arrays: bool = False) -> None:
    if set(metadata) != fields:
        raise ProtocolError("The world-model request contains missing or unsupported metadata fields.")
    if arrays and not allow_arrays:
        raise ProtocolError("This world-model operation does not accept arrays.")


def _reset_arguments(metadata: dict, num_envs: int) -> tuple[list[int], list[str], list[int]]:
    env_ids, prompts, seeds = metadata["env_ids"], metadata["prompts"], metadata["seeds"]
    if (
        not isinstance(env_ids, list)
        or not env_ids
        or any(type(env) is not int or not 0 <= env < num_envs for env in env_ids)
        or len(set(env_ids)) != len(env_ids)
    ):
        raise ValueError("A world-model reset names distinct environments of the session.")
    if not isinstance(prompts, list) or len(prompts) != len(env_ids) or any(not isinstance(p, str) for p in prompts):
        raise ValueError("A world-model reset gives one prompt per environment.")
    if not isinstance(seeds, list) or len(seeds) != len(env_ids) or any(type(s) is not int or s < 0 for s in seeds):
        raise ValueError("A world-model reset gives one non-negative integer seed per environment.")
    return env_ids, prompts, seeds


def _step_inputs(names: object, arrays: list[np.ndarray], declared: dict, num_envs: int) -> dict[str, np.ndarray]:
    """Pair a step's arrays with their names and check them against the inputs the model declares."""
    if not isinstance(names, list) or len(names) != len(arrays) or sorted(names) != sorted(declared):
        raise ValueError(f"A world-model step sends exactly the inputs {sorted(declared)}, one array each.")
    specs = tensor_specs(declared)
    for name, array in zip(names, arrays):
        specs[name].check(array, num_envs, name)
    return dict(zip(names, arrays))


def _reset_inputs(metadata: dict, arrays: list[np.ndarray], capabilities: dict, count: int):
    """Validate typed initial conditions or the original RGB reset."""
    if capabilities.get("reset_inputs"):
        return _step_inputs(metadata["inputs"], arrays, capabilities["reset_inputs"], count)
    height, width = capabilities["image_size"]
    if len(arrays) != 1 or arrays[0].dtype != np.uint8 or arrays[0].shape != (count, height, width, 3):
        raise ValueError(f"A reset sends one uint8 start image ({height}, {width}, 3) per environment.")
    return arrays[0]
