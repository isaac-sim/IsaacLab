# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""GPU memory and events shared between Isaac Lab and a world-model service on one machine, through Warp's CUDA IPC.

The two processes can use different PyTorch builds, so they share GPU memory through Warp, which works beside either:
the service allocates the frame buffer it writes and the interprocess event it records on its own GPU and exports
their handles; the client opens the buffer on that GPU and the event on its own GPU, whose stream waits for it. The
buffer appears in both processes as a zero-copy uint8 tensor, and the event orders the service's and the client's
CUDA streams without synchronizing the host. The processes can use different GPUs that access each other's memory
directly, over NVLink or PCIe; the client then copies between the GPUs without host memory. Warp supports CUDA IPC on
Linux; elsewhere :func:`available` returns False and frames go through the socket.
"""

from __future__ import annotations

import base64
import math
import sys
from contextlib import ExitStack
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch

_HANDLE_BYTES = 64


def _warp():
    import warp as wp

    wp.init()
    return wp


def available() -> bool:
    """Return whether this process can share GPU memory with another process through CUDA IPC."""
    if not sys.platform.startswith("linux"):
        return False
    try:
        wp = _warp()
    except Exception:
        # Warp is missing, or it found no CUDA driver.
        return False
    return any(device.is_ipc_supported is not False for device in wp.get_cuda_devices())


def gpu_uuid(device_index: int) -> str:
    """Return the UUID of a CUDA device of this process, which names the same GPU in every process on any machine."""
    return _warp().get_device(f"cuda:{device_index}").uuid


def visible_gpus() -> list[str]:
    """Return the UUIDs of the CUDA devices this process can see.

    A client whose GPU is not among a service's visible GPUs runs on another machine, or on a GPU the service cannot
    share buffers with.
    """
    return [device.uuid for device in _warp().get_cuda_devices()]


def device_by_uuid(uuid: str | None) -> int | None:
    """Return this process's index of the CUDA device with UUID ``uuid``, or None if it cannot see it."""
    if not isinstance(uuid, str):
        return None
    return next((device.ordinal for device in _warp().get_cuda_devices() if device.uuid == uuid), None)


def can_access_peer(index: int, peer_index: int) -> bool:
    """Return whether two CUDA devices of this process can read each other's memory directly, over NVLink or PCIe.

    A device is its own peer. Between devices without peer access, CUDA would stage copies through host memory.
    """
    if index == peer_index:
        return True
    wp = _warp()
    first, second = f"cuda:{index}", f"cuda:{peer_index}"
    return wp.is_peer_access_supported(first, second) and wp.is_peer_access_supported(second, first)


def _encode(handle: bytes) -> str:
    return base64.b64encode(handle).decode("ascii")


def cuda_device(device: torch.device | str) -> torch.device:
    """Return the CUDA device with its index; an unindexed ``cuda`` is the current device, as in PyTorch."""
    import torch

    device = torch.device(device)
    return torch.device("cuda", torch.cuda.current_device()) if device.index is None else device


def _decode(text: str) -> bytes:
    raw = base64.b64decode(text)
    if len(raw) != _HANDLE_BYTES:
        raise ValueError("A CUDA IPC handle must contain 64 bytes.")
    return raw


class SharedBuffer:
    """A uint8 GPU buffer allocated here and opened by another process, or opened from a handle."""

    def __init__(
        self, device: torch.device, shape: tuple[int, ...], handle: str | None = None, *, dtype: str = "uint8"
    ):
        import torch

        wp = _warp()
        self.device = cuda_device(device)
        self.shape = tuple(shape)
        warp_device = wp.get_device(f"cuda:{self.device.index}")
        # Warp arrays have at most four dimensions, so the buffer is flat and the tensor gives it its shape.
        torch_dtype = getattr(torch, dtype)
        size = math.prod(self.shape) * torch.empty((), dtype=torch_dtype).element_size()
        if handle is None:
            # CUDA IPC shares only memory from the default allocator, not from Warp's memory pool.
            with wp.ScopedMempool(warp_device, False):
                self._array = wp.zeros(size, dtype=wp.uint8, device=warp_device)
            self.handle = _encode(self._array.ipc_handle())
        else:
            self._array = wp.from_ipc_handle(_decode(handle), wp.uint8, (size,), device=warp_device)
            self.handle = handle
        self.tensor = wp.to_torch(self._array).view(torch_dtype).view(self.shape)

    def close(self) -> None:
        """Free the memory, or close this process's mapping of it. Repeated calls are safe.

        Warp frees or unmaps the buffer when its last reference goes, so callers must not keep views of
        :attr:`tensor`.
        """
        self.tensor = None
        self._array = None


class SharedEvent:
    """An interprocess CUDA event created here and opened by another process, or opened from a handle."""

    def __init__(self, device: torch.device, handle: str | None = None):
        wp = _warp()
        self.device = cuda_device(device)
        warp_device = wp.get_device(f"cuda:{self.device.index}")
        if handle is None:
            self._event = wp.Event(warp_device, interprocess=True)
            self.handle = _encode(self._event.ipc_handle())
        else:
            self._event = wp.event_from_ipc_handle(_decode(handle), warp_device)
            self.handle = handle

    def record(self) -> None:
        """Mark the current point of this device's current PyTorch stream."""
        self._stream().record_event(self._event)

    def wait(self) -> None:
        """Make this device's current PyTorch stream wait for the last recorded point, without blocking the host."""
        self._stream().wait_event(self._event)

    def close(self) -> None:
        """Destroy this process's event. Repeated calls are safe."""
        self._event = None

    def _stream(self):
        import torch

        return _warp().stream_from_torch(torch.cuda.current_stream(self.device))


_KEPT: list[ExitStack] = []
"""Buffers and events kept until this process exits because the other process may still have them open."""
