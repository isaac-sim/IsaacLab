# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""A world model served by another process, behind the :class:`~isaaclab_neural.world_model.WorldModel` interface.

The service (:mod:`isaaclab_world_model_server`) loads the model in its own environment, so Isaac Lab does not
install the model's framework. This client forwards resets and inputs to it and receives each chunk's frames.
"""

from __future__ import annotations

import logging
import socket
from typing import TYPE_CHECKING

import numpy as np
import torch
from isaaclab_world_model_server.protocol import check_reply, connect, receive_message, request, send_message
from isaaclab_world_model_server.spec import output_specs, tensor_specs

from ...world_model import WorldModel, WorldModelSpec

if TYPE_CHECKING:
    from .remote_model_cfg import RemoteModelCfg

_LOGGER = logging.getLogger(__name__)


class RemoteWorldModel(WorldModel):
    """Client of one world-model service with typed, named inputs and outputs.

    The service declares the inputs a step needs. By default they are :class:`WorldModelAttribute` values, which the
    backend writes and this client sends as they are; a client for a model with other inputs subclasses it and
    overrides :meth:`model_inputs` and :meth:`encode`.

    On the service's machine, chunks arrive through a GPU buffer the service writes (CUDA IPC) and are copied to
    :attr:`device` without the host; otherwise they arrive through the socket.
    """

    cfg: RemoteModelCfg

    def __init__(self, cfg: RemoteModelCfg, num_envs: int, device: str):
        self.cfg = cfg
        self.num_envs = num_envs
        self.device = device
        self.transport: str | None = None
        """``"cuda_ipc"`` or ``"socket"``, once the session is open."""
        self._capabilities: dict = {}
        self._spec: WorldModelSpec | None = None
        self._inputs: dict[str, torch.Tensor] = {}
        self._predicted: dict[str, torch.Tensor] = {}
        self._socket: socket.socket | None = None
        self._outputs = {}
        self._output_ready = None
        # Recorded after each copy out of the service's buffer, which the next request may overwrite.
        self._output_copied: torch.cuda.Event | None = None

    def spec(self) -> WorldModelSpec:
        """Read the chunk length, frame rate, image size and inputs from the service."""
        if self._spec is None:
            reply, _ = request(self.cfg.endpoint, {"op": "status"}, timeout=self.cfg.timeout)
            capabilities = reply.get("capabilities", {})
            self._capabilities = capabilities
            self._spec = WorldModelSpec(
                chunk_length=capabilities["chunk_length"],
                fps=capabilities["fps"],
                image_size=tuple(capabilities["image_size"]) if capabilities.get("image_size") else None,
                max_envs=capabilities["max_envs"],
                inputs=self.model_inputs(capabilities["inputs"]),
                input_specs=self.input_specs(capabilities["inputs"]),
                output_specs=output_specs(capabilities),
                reset_specs=tensor_specs(capabilities.get("reset_inputs", {})),
                views=tuple(dict.fromkeys(name.split("/", 1)[0] for name in output_specs(capabilities))),
                outputs=tuple(dict.fromkeys(name.split("/", 1)[1] for name in output_specs(capabilities))),
                reset_at_chunk_boundary=capabilities.get("reset_at_chunk_boundary", True),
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
        if self._socket is None:
            self._open()
        message = {"op": "reset", "env_ids": list(env_ids), "prompts": list(prompts), "seeds": list(seeds)}
        if spec.reset_specs:
            message["inputs"] = list(starts)
        self._exchange(message, list(starts.values()), frames=False)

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
        """Predict all declared tensors on the simulation device, preserving their names and types."""
        names = list(arrays)
        message = {"op": "step", "inputs": names}
        return self._exchange(message, [np.ascontiguousarray(arrays[name]) for name in names], shared=True)

    def close(self) -> None:
        """Close the session; the service keeps the weights loaded for the next client."""
        self._release(notify=True)

    def _open(self) -> None:
        spec = self.spec()
        self._socket = connect(self.cfg.endpoint, self.cfg.timeout)
        try:
            self.transport, service_gpu = self._select_transport()
            send_message(self._socket, {"op": "open", "num_envs": self.num_envs, "transport": self.transport})
            reply = receive_message(self._socket)[0]
            check_reply(reply)
            if self.transport == "cuda_ipc":
                from isaaclab_world_model_server import ipc

                handles = reply.get("ipc")
                if not isinstance(handles, dict) or "output_ready" not in handles:
                    raise RuntimeError("The world-model service did not return its output buffer and event.")
                buffers = handles.get("outputs", {"camera/rgb": handles.get("output")})
                if buffers.keys() != spec.output_specs.keys() or any(
                    not isinstance(handle, str) for handle in buffers.values()
                ):
                    raise RuntimeError("The world-model service returned different output buffers than declared.")
                # Buffers stay on the service GPU; the imported event orders this client's stream.
                for name, layout in spec.output_specs.items():
                    self._outputs[name] = ipc.SharedBuffer(
                        service_gpu, (self.num_envs, *layout.shape), buffers[name], dtype=layout.dtype
                    )
                self._output_ready = ipc.SharedEvent(torch.device(self.device), handles["output_ready"])
        except Exception:
            # Disconnecting without a close tells the service that this process holds none of its buffers.
            self._release(notify=False)
            raise

    def _select_transport(self) -> tuple[str, torch.device | None]:
        """Choose CUDA IPC or the socket, per :attr:`~.RemoteModelCfg.transport`, and the service's GPU for CUDA IPC.

        CUDA IPC needs the service on this machine, on this GPU or on another one this process can see and that can
        access this GPU's memory directly.
        """
        if self.cfg.transport == "socket":
            return "socket", None
        capabilities = self._capabilities
        device = torch.device(self.device)
        reason, service_gpu = None, None
        if device.type != "cuda":
            reason = "the simulation does not run on a CUDA device"
        else:
            from isaaclab_world_model_server import ipc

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
            raise RuntimeError(f"World-model transport cuda_ipc is unavailable: {reason}.")
        _LOGGER.info("The world model sends frames through the socket because %s.", reason)
        return "socket", None

    def _exchange(
        self, message: dict, arrays: list[np.ndarray], *, shared: bool = False, frames: bool = True
    ) -> dict[str, torch.Tensor] | None:
        """Send one request and return the frames of the reply on :attr:`device`, if it has ``frames``.

        With ``shared`` and CUDA IPC, the frames are read from the service's GPU buffer instead of the reply. A
        failure closes the session: the service may already have advanced the model's state.
        """
        if self._socket is None:
            raise RuntimeError("The world-model session is closed or failed; reset the environments again.")
        try:
            if self._output_copied is not None:
                self._output_copied.synchronize()
            send_message(self._socket, message, arrays)
            reply, received = receive_message(self._socket)
            check_reply(reply)
            if not frames:
                return None
            if shared and self._outputs:
                if received:
                    raise RuntimeError("The world-model service sent frames through the socket in a CUDA IPC session.")
                self._output_ready.wait()
                # From the service's GPU the frames copy directly to this one; the buffer is reused for the next chunk.
                chunk = {name: output.tensor.to(self.device, copy=True) for name, output in self._outputs.items()}
                if self._output_copied is None:
                    self._output_copied = torch.cuda.Event()
                self._output_copied.record(torch.cuda.current_stream(self.device))
                return chunk
            specs = self.spec().output_specs
            if len(received) != len(specs):
                raise RuntimeError("The world-model service returned the wrong number of tensors.")
            for (name, layout), array in zip(specs.items(), received):
                layout.check(array, self.num_envs, name)
            return {name: torch.from_numpy(array).to(self.device) for name, array in zip(specs, received)}
        except Exception:
            self._release(notify=False)
            raise

    def _release(self, *, notify: bool) -> None:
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
        if self._socket is None:
            return
        try:
            if notify:
                send_message(self._socket, {"op": "close"})
                receive_message(self._socket)
        except (OSError, ValueError):
            _LOGGER.debug("The world-model session was already unavailable during close.", exc_info=True)
        finally:
            self._socket.close()
            self._socket = None
