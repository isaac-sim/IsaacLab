# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""A world model served by other processes, behind the :class:`~isaaclab_neural.world_model.WorldModel` interface.

The service (:mod:`isaaclab_world_model_server`) loads the model in its own environment, so Isaac Lab does not
install the model's framework. This client forwards resets and inputs to one service, or to several that each
generate a share of the environments, and receives each chunk's frames.
"""

from __future__ import annotations

import logging
import socket
from typing import TYPE_CHECKING

import numpy as np
import torch
from isaaclab_world_model_transport.protocol import (
    DEFAULT_ENDPOINT,
    check_reply,
    connect,
    parse_endpoint,
    receive_message,
    request,
    send_message,
)
from isaaclab_world_model_transport.spec import output_specs, tensor_specs

from ...world_model import WorldModel, WorldModelSpec

if TYPE_CHECKING:
    from .remote_model_cfg import RemoteModelCfg

_LOGGER = logging.getLogger(__name__)


class RemoteWorldModel(WorldModel):
    """Client of one or more world-model services with typed, named inputs and outputs.

    The service declares the inputs a step needs. By default they are :class:`WorldModelAttribute` values, which the
    backend writes and this client sends as they are; a client for a model with other inputs subclasses it and
    overrides :meth:`model_inputs` and :meth:`encode`.

    With several services (:attr:`~.RemoteModelCfg.endpoint` is a list), the environments are split into contiguous
    shares of near-equal size, one per service in list order, and the services generate their shares at the same
    time. On a service's machine, chunks arrive through a GPU buffer the service writes (CUDA IPC) and are copied to
    :attr:`device` without the host; otherwise they arrive through the socket.
    """

    cfg: RemoteModelCfg

    def __init__(self, cfg: RemoteModelCfg, num_envs: int, device: str):
        endpoint = DEFAULT_ENDPOINT if cfg.endpoint is None else cfg.endpoint
        endpoints = [endpoint] if isinstance(endpoint, str) else list(endpoint)
        if not endpoints:
            raise ValueError("A remote world model needs at least one service endpoint.")
        for endpoint in endpoints:
            parse_endpoint(endpoint)
        if len(set(endpoints)) != len(endpoints):
            raise ValueError("The world-model endpoints must name distinct services.")
        if num_envs < len(endpoints):
            raise ValueError(f"{len(endpoints)} world-model services need at least one environment each.")
        self.cfg = cfg
        self.num_envs = num_envs
        self.device = device
        # Contiguous shares of near-equal size, the larger ones first.
        size, extra = divmod(num_envs, len(endpoints))
        starts = [i * size + min(i, extra) for i in range(len(endpoints) + 1)]
        self._services = [
            _Service(endpoint, range(starts[i], starts[i + 1]), cfg, device) for i, endpoint in enumerate(endpoints)
        ]
        self._capabilities: dict = {}
        self._spec: WorldModelSpec | None = None
        self._inputs: dict[str, torch.Tensor] = {}
        self._predicted: dict[str, torch.Tensor] = {}

    @property
    def transports(self) -> list[str | None]:
        """``"cuda_ipc"`` or ``"socket"`` for each service in endpoint order, once the session is open."""
        return [service.transport for service in self._services]

    def spec(self) -> WorldModelSpec:
        """Read the chunk length, frame rate, image size and inputs from the services, which must agree."""
        if self._spec is None:
            capabilities = [service.status() for service in self._services]
            keys = ("chunk_length", "fps", "image_size", "inputs", "outputs", "reset_inputs", "reset_at_chunk_boundary")
            if any([c.get(key) for key in keys] != [capabilities[0].get(key) for key in keys] for c in capabilities):
                raise RuntimeError("The world-model services differ in timing, inputs, outputs or reset capabilities.")
            limits = [c["max_envs"] for c in capabilities]
            self._capabilities = capabilities[0]
            self._spec = WorldModelSpec(
                chunk_length=self._capabilities["chunk_length"],
                fps=self._capabilities["fps"],
                image_size=tuple(self._capabilities["image_size"]) if self._capabilities.get("image_size") else None,
                max_envs=None if None in limits else sum(limits),
                inputs=self.model_inputs(self._capabilities["inputs"]),
                input_specs=self.input_specs(self._capabilities["inputs"]),
                output_specs=output_specs(self._capabilities),
                reset_specs=tensor_specs(self._capabilities.get("reset_inputs", {})),
                views=tuple(dict.fromkeys(name.split("/", 1)[0] for name in output_specs(self._capabilities))),
                outputs=tuple(dict.fromkeys(name.split("/", 1)[1] for name in output_specs(self._capabilities))),
                reset_at_chunk_boundary=self._capabilities.get("reset_at_chunk_boundary", True),
            )
        return self._spec

    def model_inputs(self, service_inputs: dict) -> tuple[str, ...]:
        """Return native input names; the selected simulation adapter validates which it can provide."""
        return tuple(sorted(service_inputs))

    def input_specs(self, service_inputs: dict) -> dict:
        """Typed inputs before encoding. Model-specific encoders override this when their inputs differ."""
        return tensor_specs(service_inputs)

    def encode(self, inputs: dict[str, torch.Tensor]) -> dict[str, np.ndarray]:
        """Return the arrays of the inputs the service declares, from the inputs the backend wrote.

        The arrays cross to the service through host memory, so the inputs are read once per chunk.
        """
        declared = self.spec().input_specs
        if inputs.keys() != declared.keys():
            raise ValueError(f"The model requires exactly the inputs {list(declared)}.")
        for name, layout in declared.items():
            layout.check(inputs[name], self.num_envs, name)
        return {name: inputs[name].detach().cpu().numpy() for name in declared}

    def reset(
        self, env_ids: list[int], images: dict[str, dict[str, torch.Tensor]], prompts: list[str], seeds: list[int]
    ) -> None:
        """Send the start images and prompts of the selected environments to their services."""
        if (
            not env_ids
            or len(set(env_ids)) != len(env_ids)
            or any(type(i) is not int or not 0 <= i < self.num_envs for i in env_ids)
        ):
            raise ValueError("A reset names distinct environments of this model.")
        if len(prompts) != len(env_ids) or len(seeds) != len(env_ids):
            raise ValueError("A reset needs one prompt and seed per environment.")
        spec = self.spec()
        if spec.reset_specs:
            initial = {f"{entity}/{name}": value for entity, values in images.items() for name, value in values.items()}
            if initial.keys() != spec.reset_specs.keys():
                raise ValueError(f"A reset requires exactly {list(spec.reset_specs)}.")
            for name, layout in spec.reset_specs.items():
                layout.check(initial[name], len(env_ids), name)
            starts = {name: initial[name].detach().cpu().numpy() for name in spec.reset_specs}
        else:
            (outputs,) = images.values()
            starts = {"camera/rgb": outputs["rgb"].cpu().numpy()}
        if self._services[0].connection is None:
            self._open()
        requests = []
        for service in self._services:
            rows = [row for row, env in enumerate(env_ids) if env in service.share]
            if rows:
                message = {
                    "op": "reset",
                    "env_ids": [env_ids[row] - service.share.start for row in rows],
                    "prompts": [prompts[row] for row in rows],
                    "seeds": [seeds[row] for row in rows],
                }
                if spec.reset_specs:
                    message["inputs"] = list(starts)
                requests.append((service, message, [start[rows] for start in starts.values()], None))
        self._exchange(requests)

    def write(self, name: str, value: torch.Tensor) -> None:
        """Keep one of the inputs written by the backend for :meth:`update`."""
        self._inputs[name] = value

    def update(self) -> None:
        """Encode the written inputs and predict the chunk."""
        self._predicted = self.step_tensors(self.encode(self._inputs))

    def read(self, view: str, output: str) -> torch.Tensor:
        """Return one output of the last :meth:`update`."""
        return self._predicted[f"{view}/{output}"]

    def step_inputs(self, arrays: dict[str, np.ndarray]) -> torch.Tensor:
        """Predict the next chunk from the service's inputs, each ``(N, *shape)``; return frames on :attr:`device`.

        Replay of recorded inputs uses this directly; the backend goes through :meth:`update`.
        """
        if set(self.spec().output_specs) != {"camera/rgb"}:
            raise ValueError("step_inputs returns one RGB tensor; use step_tensors for named outputs.")
        return self.step_tensors(arrays)["camera/rgb"]

    def step_tensors(self, arrays: dict[str, np.ndarray]) -> dict[str, torch.Tensor]:
        """Predict all declared tensors, preserving their types and environment order across services."""
        spec = self.spec()
        names = list(arrays)
        arrays = {name: np.ascontiguousarray(arrays[name]) for name in names}
        frames = {
            name: torch.empty((self.num_envs, *layout.shape), dtype=getattr(torch, layout.dtype), device=self.device)
            for name, layout in spec.output_specs.items()
        }
        requests = []
        for service in self._services:
            share = slice(service.share.start, service.share.stop)
            message = {"op": "step", "inputs": names}
            requests.append(
                (
                    service,
                    message,
                    [arrays[name][share] for name in names],
                    {name: value[share] for name, value in frames.items()},
                )
            )
        self._exchange(requests)
        return frames

    def close(self) -> None:
        """Close the sessions; the services keep the weights loaded for the next client."""
        for service in self._services:
            service.release(notify=True)

    def _open(self) -> None:
        spec = self.spec()
        try:
            for service in self._services:
                service.open(spec)
        except Exception:
            # Disconnecting without a close tells each service that this process holds none of its buffers.
            for service in self._services:
                service.release(notify=False)
            raise

    def _exchange(self, requests: list[tuple[_Service, dict, list[np.ndarray], dict | None]]) -> None:
        """Send every request before reading any reply, so the services work at the same time; each reply's frames
        fill the request's output, if it has one.

        A failure closes every session: the services may already have advanced their environments.
        """
        if any(service.connection is None for service in self._services):
            raise RuntimeError("The world-model session is closed or failed; reset the environments again.")
        awaiting = set()
        try:
            for service, message, arrays, _ in requests:
                service.send(message, arrays)
                awaiting.add(service)
            for service, _, _, output in requests:
                service.receive(output)
                awaiting.discard(service)
        except Exception:
            for service in self._services:
                # A service still generating cannot take a close message; it closes the session when the connection
                # drops.
                service.release(notify=service not in awaiting)
            raise


class _Service:
    """The session of one service: a contiguous share of the environments, its connection and, with CUDA IPC, the
    service's output buffer."""

    def __init__(self, endpoint: str, share: range, cfg: RemoteModelCfg, device: str):
        self.endpoint = endpoint
        self.share = share
        self.cfg = cfg
        self.device = device
        self.transport: str | None = None
        self.capabilities: dict = {}
        self.connection: socket.socket | None = None
        self._outputs = {}
        self._output_ready = None
        # Recorded after each copy out of the service's buffer, which the next request may overwrite.
        self._output_copied: torch.cuda.Event | None = None

    def status(self) -> dict:
        """Read the service's capabilities."""
        reply, _ = request(self.endpoint, {"op": "status"}, timeout=self.cfg.timeout)
        self.capabilities = reply.get("capabilities", {})
        return self.capabilities

    def open(self, spec: WorldModelSpec) -> None:
        """Connect and open a session for this share, mapping the service's output buffer for CUDA IPC."""
        self.connection = connect(self.endpoint, self.cfg.timeout)
        self.transport, service_gpu = self._select_transport()
        num_envs = len(self.share)
        send_message(self.connection, {"op": "open", "num_envs": num_envs, "transport": self.transport})
        reply = receive_message(self.connection)[0]
        check_reply(reply)
        if self.transport == "cuda_ipc":
            from isaaclab_world_model_transport import ipc

            handles = reply.get("ipc")
            if not isinstance(handles, dict) or "output_ready" not in handles:
                raise RuntimeError("The world-model service did not return its output buffer and event.")
            buffers = handles.get("outputs", {"camera/rgb": handles.get("output")})
            if buffers.keys() != spec.output_specs.keys() or any(
                not isinstance(handle, str) for handle in buffers.values()
            ):
                raise RuntimeError("The world-model service returned different output buffers than declared.")
            # The buffer stays on the service's GPU; the event is imported on this one, whose stream waits for it.
            for name, layout in spec.output_specs.items():
                self._outputs[name] = ipc.SharedBuffer(
                    service_gpu, (num_envs, *layout.shape), buffers[name], dtype=layout.dtype
                )
            self._output_ready = ipc.SharedEvent(torch.device(self.device), handles["output_ready"])

    def send(self, message: dict, arrays: list[np.ndarray]) -> None:
        """Send one request, once the last copy out of the service's buffer finished."""
        if self._output_copied is not None:
            self._output_copied.synchronize()
        send_message(self.connection, message, arrays)

    def receive(self, output: dict[str, torch.Tensor] | None) -> None:
        """Read the reply and copy its frames into ``output`` on :attr:`device`, if given.

        With CUDA IPC, the frames are read from the service's GPU buffer instead of the reply.
        """
        reply, arrays = receive_message(self.connection)
        check_reply(reply)
        if output is None:
            return
        if self._outputs:
            if arrays:
                raise RuntimeError("The world-model service sent frames through the socket in a CUDA IPC session.")
            self._output_ready.wait()
            # From the service's GPU the frames copy directly to this one; the buffer is reused for the next chunk.
            for name, value in output.items():
                value.copy_(self._outputs[name].tensor)
            if self._output_copied is None:
                self._output_copied = torch.cuda.Event()
            self._output_copied.record(torch.cuda.current_stream(self.device))
            return
        specs = output_specs(self.capabilities)
        if len(arrays) != len(specs):
            raise RuntimeError("The world-model service returned the wrong number of tensors.")
        for (name, layout), array in zip(specs.items(), arrays):
            layout.check(array, len(self.share), name)
        for name, array in zip(specs, arrays):
            output[name].copy_(torch.from_numpy(array))

    def release(self, *, notify: bool) -> None:
        """Release the service's buffer and event, then close the session (``notify``) and the connection.

        The mapping goes first, so the service can free the buffer once the session closes or the connection ends.
        """
        if self._output_copied is not None:
            self._output_copied.synchronize()
            self._output_copied = None
        for shared in (*self._outputs.values(), self._output_ready):
            if shared is not None:
                shared.close()
        self._outputs.clear()
        self._output_ready = None
        if self.connection is None:
            return
        try:
            if notify:
                send_message(self.connection, {"op": "close"})
                receive_message(self.connection)
        except (OSError, ValueError):
            _LOGGER.debug("The world-model session was already unavailable during close.", exc_info=True)
        finally:
            self.connection.close()
            self.connection = None

    def _select_transport(self) -> tuple[str, torch.device | None]:
        """Choose CUDA IPC or the socket, per :attr:`~.RemoteModelCfg.transport`, and the service's GPU for CUDA IPC.

        CUDA IPC needs the service on this machine, on this GPU or on another one this process can see and that can
        access this GPU's memory directly.
        """
        if self.cfg.transport == "socket":
            return "socket", None
        capabilities = self.capabilities
        device = torch.device(self.device)
        reason, service_gpu = None, None
        if device.type != "cuda":
            reason = "the simulation does not run on a CUDA device"
        else:
            from isaaclab_world_model_transport import ipc

            device = ipc.cuda_device(device)
            if not ipc.available():
                reason = "CUDA IPC is not available on this platform"
            elif "cuda_ipc" not in capabilities.get("transports", ()):
                reason = "the service does not offer CUDA IPC"
            elif ipc.gpu_uuid(device.index) not in capabilities.get("visible_gpus", ()):
                # GPU UUIDs are unique across machines, so a service that sees this GPU runs on this machine; a local
                # endpoint can be a tunnel to another one.
                reason = "the service runs on another machine or cannot see this simulation's GPU"
            else:
                index = ipc.device_by_uuid(capabilities.get("gpu_uuid"))
                if index is None:
                    reason = "this process cannot see the service's GPU"
                elif not ipc.can_access_peer(device.index, index):
                    reason = "this GPU and the service's GPU cannot access each other's memory directly"
                else:
                    service_gpu = torch.device("cuda", index)
        if reason is None:
            return "cuda_ipc", service_gpu
        if self.cfg.transport == "cuda_ipc":
            raise RuntimeError(f"World-model transport cuda_ipc is unavailable at {self.endpoint}: {reason}.")
        _LOGGER.info("The world model at %s sends frames through the socket because %s.", self.endpoint, reason)
        return "socket", None
