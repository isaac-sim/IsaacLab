# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Helpers for tests that compare OvPhysX session reads and writes with their TensorBindings on a real simulation."""

from __future__ import annotations

import contextlib
from collections.abc import Iterator
from unittest.mock import patch

import torch
import warp as wp

from isaaclab_ov.sim.views.ovphysx_captured_sessions import OvPhysxCapturedSessions
from isaaclab_ov.sim.views.ovphysx_view import OvPhysxView

REPLAY_ONLY = "read_into did not replay its captured session read"
"""Failure of a binding read or a new capture where only the captured read may serve the read."""

WRITE_REPLAY_ONLY = "set_attribute did not replay its captured session write"
"""Failure of a binding write or a new capture where only the captured write may serve the write."""


def binding_values(view: OvPhysxView, tensor_type: int) -> wp.array:
    """Read ``tensor_type`` straight from its TensorBinding: the reference a session read must match.

    Shape and device come from the binding itself, since ``get_attribute`` would run (and capture) a session read.
    """
    binding = view.binding_for(tensor_type)
    values = wp.zeros(tuple(binding.shape), dtype=wp.float32, device=view._native_device(view._resolve(tensor_type)))
    binding.read(view._binding_view(values, binding, "destination"))
    return values


@contextlib.contextmanager
def replays_only(view: OvPhysxView, tensor_type: int) -> Iterator[None]:
    """Fail unless the one ``read_into`` inside replays a read captured earlier: no binding read, no new capture.

    Without it, a read that fell back to the binding would match the binding reference trivially.
    """
    with (
        patch.object(type(view.binding_for(tensor_type)), "read", side_effect=AssertionError(REPLAY_ONLY)),
        patch.object(OvPhysxCapturedSessions, "_capture_read", side_effect=AssertionError(REPLAY_ONLY)),
        patch.object(wp, "capture_launch", wraps=wp.capture_launch) as launch,
    ):
        yield
    assert launch.call_count == 1, REPLAY_ONLY


def binding_write(
    view: OvPhysxView,
    tensor_type: int,
    values: wp.array,
    *,
    indices: wp.array | None = None,
    mask: wp.array | None = None,
) -> None:
    """Write ``values`` straight to the TensorBinding: the reference a session write must match."""
    binding = view.binding_for(tensor_type)
    binding.write(view._as_binding_view(values, binding, "source"), indices=indices, mask=mask)


@contextlib.contextmanager
def writes_replay_only(view: OvPhysxView, tensor_type: int) -> Iterator[None]:
    """Fail unless the one ``set_attribute`` inside replays a write captured earlier: no binding write, no capture."""
    with (
        patch.object(type(view.binding_for(tensor_type)), "write", side_effect=AssertionError(WRITE_REPLAY_ONLY)),
        patch.object(OvPhysxCapturedSessions, "_capture_write", side_effect=AssertionError(WRITE_REPLAY_ONLY)),
        patch.object(wp, "capture_launch", wraps=wp.capture_launch) as launch,
    ):
        yield
    assert launch.call_count == 1, WRITE_REPLAY_ONLY


def session_and_binding_writes(
    view: OvPhysxView,
    tensor_type: int,
    start: wp.array,
    values: wp.array,
    *,
    indices: wp.array | None = None,
    mask: wp.array | None = None,
    replay: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The binding's values after a session write of ``values``, and after the binding write of the same; both from
    ``start``, written through the binding before each. ``replay`` requires the session write to replay a captured
    write."""
    binding_write(view, tensor_type, start)
    binding_write(view, tensor_type, values, indices=indices, mask=mask)
    expected = wp.to_torch(binding_values(view, tensor_type)).clone()
    binding_write(view, tensor_type, start)
    with writes_replay_only(view, tensor_type) if replay else contextlib.nullcontext():
        view.set_attribute(tensor_type, values, indices=indices, mask=mask)
    wp.synchronize_device(start.device)  # the binding read below does not wait for the caller's stream
    return wp.to_torch(binding_values(view, tensor_type)), expected


@wp.kernel
def _spin(iterations: int, sink: wp.array(dtype=wp.float32)):
    """Keep the stream busy for a while, so the work queued after it is still pending on the host's next call."""
    value = float(0.0)
    for i in range(iterations):
        value = value * 0.5 + 1.0
    sink[0] = value


def session_write_then_binding_indices(
    view: OvPhysxView, tensor_type: int, start: wp.array, values: wp.array, indices: wp.array
) -> tuple[torch.Tensor, torch.Tensor]:
    """The binding's values after a session write of ``values`` and then the view's write of ``start`` at ``indices``,
    and after the binding writes of the same: an indices write takes the binding, after the session writes queued on
    the caller's stream, here still pending behind a busy kernel."""
    binding_write(view, tensor_type, start)
    binding_write(view, tensor_type, values)
    binding_write(view, tensor_type, start, indices=indices)
    expected = wp.to_torch(binding_values(view, tensor_type)).clone()
    binding_write(view, tensor_type, start)
    wp.launch(
        _spin, dim=1, inputs=[20_000_000, wp.zeros(1, dtype=wp.float32, device=start.device)], device=start.device
    )
    view.set_attribute(tensor_type, values)
    view.set_attribute(tensor_type, start, indices=indices)
    wp.synchronize_device(start.device)
    return wp.to_torch(binding_values(view, tensor_type)), expected
