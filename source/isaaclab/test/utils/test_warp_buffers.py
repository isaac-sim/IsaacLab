# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Parity of :class:`CircularBufferWarp` and :class:`DelayBufferWarp` with :class:`CircularBuffer` and
:class:`DelayBuffer`, outside any capture and recorded into the caller's capture."""

from __future__ import annotations

import pytest
import torch
import warp as wp

from isaaclab.test.utils import DeviceScope, test_devices
from isaaclab.utils.buffers import (
    CameraCircularBufferWarp,
    CircularBuffer,
    CircularBufferWarp,
    DelayBuffer,
    DelayBufferWarp,
)

pytestmark = [pytest.mark.unit, pytest.mark.kitless]

BATCH_SIZE = 6
DIM = 3


def _sample(step: int, device: str, shape: tuple[int, ...] = (DIM,), dtype: torch.dtype = torch.float32):
    """A sample whose every element names its step, batch and position."""
    values = torch.arange(BATCH_SIZE * torch.Size(shape).numel(), device=device).view(BATCH_SIZE, *shape)
    if dtype == torch.uint8:
        return ((values + 37 * step) % 251).to(dtype)
    return values.to(dtype) + 1000.0 * step


def _mask(batch_ids: list[int], device: str) -> wp.array:
    mask = torch.zeros(BATCH_SIZE, dtype=torch.bool, device=device)
    mask[batch_ids] = True
    return wp.from_torch(mask)


def _channels_first(step: int, device: str, channels: int = 3) -> torch.Tensor:
    """A channels-first image, as camera observations stack it."""
    return _sample(step, device, (4, 5, channels), torch.uint8).movedim(-1, 1).contiguous()


# name: (sample at a step, stack_dim, max_len)
LAYOUTS = {
    "scalar": (lambda step, device: _sample(step, device, ()), None, 4),
    "vector": (lambda step, device: _sample(step, device), None, 4),
    # 6 and 5 bytes per sample: copied element by element
    "half": (lambda step, device: _sample(step, device, (DIM,), torch.float16), None, 4),
    "bytes": (lambda step, device: _sample(step, device, (5,), torch.uint8), None, 4),
    "grid_stacked_last": (lambda step, device: _sample(step, device, (4, 5)), -1, 4),
    "rgb_stacked_last": (lambda step, device: _sample(step, device, (4, 5, 3), torch.uint8), -1, 4),
    # 2-byte pixels, not whole words: the stack is read element by element
    "rg_stacked_last": (lambda step, device: _sample(step, device, (4, 5, 2), torch.uint8), -1, 3),
    "rgb_channels_first_stacked": (_channels_first, 1, 4),
    # a depth image, 96 bytes per sample: copied in 8-byte words
    "depth_channels_first_stacked": (lambda step, device: _sample(step, device, (1, 4, 6)), 1, 3),
    "rgba_channels_first_stacked": (lambda step, device: _channels_first(step, device, 4), 1, 3),
}

# step: how the step's batches 0 and 3, or 1 and 3, are reset after its append
RESETS = {
    2: lambda device: {"batch_mask": _mask([0, 3], device)},
    4: lambda device: {"batch_ids": [1, 3]},
    5: lambda device: {"batch_ids": slice(0, 4, 3)},
    7: lambda device: {"batch_ids": torch.tensor([1, 3], device=device)},
    8: lambda device: {"batch_ids": torch.tensor([True, False, False, True, False, False], device=device)},
    11: lambda device: {},
}


def _torch_selection(selection: dict, device: str):
    """The selection as CircularBuffer.reset takes it."""
    if "batch_mask" in selection:
        return wp.to_torch(selection["batch_mask"])
    return selection.get("batch_ids")


@pytest.mark.parametrize("device", test_devices())
@pytest.mark.parametrize("layout", LAYOUTS)
def test_circular_buffer_matches_torch(device, layout):
    """After each append and each reset, by mask and by every form of ids, the history reads as CircularBuffer's:
    in time order (for samples of up to two dimensions, as a Warp array has at most four), and stacked along
    stack_dim; the current length is CircularBuffer's."""
    sample, stack_dim, max_len = LAYOUTS[layout]
    reference = CircularBuffer(max_len, BATCH_SIZE, device, stack_dim=stack_dim)
    buffer = CircularBufferWarp(max_len, BATCH_SIZE, device, stack_dim=stack_dim)
    first = sample(0, device)
    history_out = torch.zeros((BATCH_SIZE, max_len, *first.shape[1:]), dtype=first.dtype, device=device)
    with pytest.raises(RuntimeError, match="empty"):
        if stack_dim is None:
            buffer.read(wp.from_torch(history_out))
        else:
            buffer.read_stacked(wp.from_torch(torch.zeros_like(first)))
    for step in range(12):
        data = sample(step, device)
        reference.append(data)
        buffer.append(wp.from_torch(data))
        if step in RESETS:
            selection = RESETS[step](device)
            reference.reset(_torch_selection(selection, device))
            buffer.reset(**selection)
        message = f"step {step}"
        torch.testing.assert_close(wp.to_torch(buffer.current_length).long(), reference.current_length, msg=message)
        if data.ndim <= 3:
            buffer.read(wp.from_torch(history_out))
            torch.testing.assert_close(history_out, reference.buffer, msg=message)
        if stack_dim is not None:
            stacked_out = torch.zeros_like(reference.stacked)
            buffer.read_stacked(wp.from_torch(stacked_out))
            torch.testing.assert_close(stacked_out, reference.stacked, msg=message)


@pytest.mark.parametrize("device", test_devices())
def test_camera_buffer_appends_rgb_views_of_rgba_pixels(device):
    """The RGB view of an RGBA image, channels first, is appended as it is and stacks as CircularBuffer stacks it after
    each append and reset; the view channels last is not taken, as CircularBufferWarp does not take it."""
    reference = CircularBuffer(3, BATCH_SIZE, device, stack_dim=1)
    buffer = CameraCircularBufferWarp(3, BATCH_SIZE, device, stack_dim=1)
    rgba = _sample(0, device, (4, 5, 4), torch.uint8)
    view = wp.from_torch(rgba[..., :3].movedim(-1, 1))
    assert buffer.accepts(view) and buffer.accepts(wp.from_torch(_channels_first(0, device)))
    assert not buffer.accepts(wp.from_torch(rgba[..., :3]))
    for step in range(12):
        rgba.copy_(_sample(step, device, (4, 5, 4), torch.uint8))
        reference.append(rgba[..., :3].movedim(-1, 1))
        buffer.append(view)
        if step in RESETS:
            selection = RESETS[step](device)
            reference.reset(_torch_selection(selection, device))
            buffer.reset(**selection)
        out = torch.zeros_like(reference.stacked)
        buffer.read_stacked(wp.from_torch(out))
        torch.testing.assert_close(out, reference.stacked, msg=f"step {step}")
    last = CameraCircularBufferWarp(3, BATCH_SIZE, device, stack_dim=-1)
    with pytest.raises(ValueError, match="contiguous"):
        last.append(wp.from_torch(rgba[..., :3]))


@pytest.mark.parametrize("device", test_devices())
@pytest.mark.parametrize("shape", [(DIM,), (2, DIM)])
@pytest.mark.parametrize("in_place", [False, True], ids=("out", "in-place"))
def test_delay_buffer_matches_torch(device, shape, in_place):
    """With lags set through set_time_lag, the delayed data matches DelayBuffer, written to another array or in
    place: reads without recording, lags longer than the history since a reset, and resets by mask and by ids."""
    history_length = 3
    reference = DelayBuffer(history_length, BATCH_SIZE, device)
    buffer = DelayBufferWarp(history_length, BATCH_SIZE, device)
    lags = torch.tensor([0, 1, 2, 3, 1, 2], dtype=torch.int32, device=device)
    reference.set_time_lag(lags)
    buffer.set_time_lag(lags)
    out = wp.zeros((BATCH_SIZE, *shape), dtype=wp.float32, device=device)
    for step in range(14):
        data = _sample(step, device, shape)
        update_history = step % 3 != 2
        if step == 4:
            reference.reset(torch.tensor([0, 3], device=device))
            buffer.reset(batch_mask=_mask([0, 3], device))
        elif step == 6:
            reference.set_time_lag(2, [2, 5])
            buffer.set_time_lag(2, batch_ids=[2, 5])
        elif step == 9:
            reference.reset([1, 3])
            buffer.reset(batch_ids=torch.tensor([1, 3], device=device))
        expected = reference.compute(data, update_history=update_history)
        if in_place:
            wp.to_torch(out).copy_(data)
            buffer.compute(out, out, update_history=update_history)
        else:
            buffer.compute(wp.from_torch(data), out, update_history=update_history)
        torch.testing.assert_close(wp.to_torch(out), expected, msg=f"step {step}")
    torch.testing.assert_close(wp.to_torch(buffer.num_pushes).long(), reference.num_pushes)


@pytest.mark.parametrize("device", test_devices(DeviceScope.CUDA))
@pytest.mark.parametrize("hold_prob", [0.0, 0.5, 1.0])
def test_delay_buffer_draws_lags(device, hold_prob):
    """Lags drawn by the buffer stay in [min_lag, history_length], are kept until a reset at hold_prob 1, change at
    hold_prob 0, and are drawn again on reset, by mask or by ids, only for the reset batches; each output is
    DelayBuffer's at those lags."""
    history_length, min_lag = 4, 1
    torch.manual_seed(0)
    buffer = DelayBufferWarp(history_length, BATCH_SIZE, device, min_lag=min_lag, hold_prob=hold_prob)
    reference = DelayBuffer(history_length, BATCH_SIZE, device)
    out = wp.zeros((BATCH_SIZE, DIM), dtype=wp.float32, device=device)
    history = []
    resets = {6: ([0, 3], {"batch_mask": _mask([0, 3], device)}), 9: ([1, 4], {"batch_ids": [1, 4]})}
    for step in range(12):
        previous = wp.to_torch(buffer.time_lags).clone()
        if step in resets:
            reset_ids, selection = resets[step]
            reference.reset(reset_ids)
            buffer.reset(**selection)
            if hold_prob == 1.0:
                kept = [i for i in range(BATCH_SIZE) if i not in reset_ids]
                torch.testing.assert_close(wp.to_torch(buffer.time_lags)[kept], previous[kept])
            previous = wp.to_torch(buffer.time_lags).clone()
        data = _sample(step, device)
        buffer.compute(wp.from_torch(data), out)
        lags = wp.to_torch(buffer.time_lags).clone()
        assert min_lag <= int(lags.min()) and int(lags.max()) <= history_length
        if hold_prob == 1.0:
            torch.testing.assert_close(lags, previous)
        history.append(lags)
        reference.set_time_lag(lags)
        torch.testing.assert_close(wp.to_torch(out), reference.compute(data), msg=f"step {step}")
    if hold_prob == 0.0:
        assert any(not torch.equal(history[0], lags) for lags in history[1:])


@pytest.mark.parametrize("device", test_devices(DeviceScope.CUDA))
def test_delay_buffer_seed_follows_torch(device):
    """Without a seed, buffers draw different lags from each other and repeat them after reseeding Torch."""

    def draw() -> list[torch.Tensor]:
        torch.manual_seed(7)
        buffers = [DelayBufferWarp(8, 64, device, hold_prob=1.0) for _ in range(2)]
        return [wp.to_torch(buffer.time_lags).clone() for buffer in buffers]

    first, second = draw()
    assert not torch.equal(first, second)
    for lags, again in zip((first, second), draw()):
        torch.testing.assert_close(lags, again)


@pytest.mark.parametrize("device", test_devices(DeviceScope.CUDA))
def test_buffers_run_outside_and_inside_a_capture(device):
    """Outside any capture the calls step the buffers, and a call with another output writes that output; inside the
    caller's capture the calls are recorded into its graph, whose replays step the buffers as the Torch buffers
    step."""
    history = CircularBufferWarp(3, BATCH_SIZE, device)
    frames = CircularBufferWarp(2, BATCH_SIZE, device, stack_dim=1)
    delay = DelayBufferWarp(2, BATCH_SIZE, device)
    history_ref = CircularBuffer(3, BATCH_SIZE, device)
    frames_ref = CircularBuffer(2, BATCH_SIZE, device, stack_dim=1)
    delay_ref = DelayBuffer(2, BATCH_SIZE, device)
    lags = torch.tensor([0, 1, 2, 2, 1, 0], dtype=torch.int32, device=device)
    delay.set_time_lag(lags)
    delay_ref.set_time_lag(lags)
    data = wp.from_torch(_sample(0, device).clone())
    image = _channels_first(0, device).clone()
    rgb = wp.from_torch(image)
    delay_out = wp.zeros((BATCH_SIZE, DIM), dtype=wp.float32, device=device)
    other_out = wp.zeros_like(delay_out)
    history_out = torch.zeros((BATCH_SIZE, 3, DIM), device=device)
    frames_out = torch.zeros((BATCH_SIZE, 6, 4, 5), dtype=torch.uint8, device=device)

    def check(step: int, message: str):
        sample = _sample(step, device)
        history_ref.append(sample)
        frames_ref.append(_channels_first(step, device))
        expected_delay = delay_ref.compute(sample)
        history.read(wp.from_torch(history_out))
        frames.read_stacked(wp.from_torch(frames_out))
        torch.testing.assert_close(history_out, history_ref.buffer, msg=message)
        torch.testing.assert_close(frames_out, frames_ref.stacked, msg=message)
        return expected_delay

    def write_inputs(step: int):
        wp.to_torch(data).copy_(_sample(step, device))
        image.copy_(_channels_first(step, device))

    # outside any capture, the third call into another output
    for step in range(3):
        write_inputs(step)
        out = delay_out if step < 2 else other_out
        before = wp.to_torch(delay_out).clone()
        history.append(data)
        frames.append(rgb)
        delay.compute(data, out)
        expected_delay = check(step, f"step {step}")
        torch.testing.assert_close(wp.to_torch(out), expected_delay, msg=f"step {step}")
        if out is other_out:
            torch.testing.assert_close(wp.to_torch(delay_out), before)
    # inside the caller's capture
    with wp.ScopedCapture(device=device) as capture:
        history.append(data)
        frames.append(rgb)
        delay.compute(data, delay_out)
    for step in range(3, 8):
        write_inputs(step)
        wp.capture_launch(capture.graph)
        expected_delay = check(step, f"replay {step}")
        torch.testing.assert_close(wp.to_torch(delay_out), expected_delay, msg=f"replay {step}")


@pytest.mark.parametrize("device", test_devices(DeviceScope.CUDA))
def test_buffers_reject_invalid_inputs(device):
    """Invalid arguments raise as they do on CircularBuffer and DelayBuffer, before any launch."""
    with pytest.raises(ValueError, match="greater than zero"):
        CircularBufferWarp(0, BATCH_SIZE, device)
    with pytest.raises(ValueError, match="stack_dim"):
        CircularBufferWarp(2, BATCH_SIZE, device, stack_dim=0)
    with pytest.raises(ValueError, match="min_lag"):
        DelayBufferWarp(2, BATCH_SIZE, device, min_lag=3)
    with pytest.raises(ValueError, match="hold_prob"):
        DelayBufferWarp(2, BATCH_SIZE, device, hold_prob=1.5)
    with pytest.raises(IndexError, match="stack_dim"):
        CircularBufferWarp(2, BATCH_SIZE, device, stack_dim=2).append(
            wp.zeros((BATCH_SIZE, DIM), dtype=wp.float32, device=device)
        )
    history = CircularBufferWarp(2, BATCH_SIZE, device)
    with pytest.raises(ValueError, match="shape"):
        history.append(wp.zeros((BATCH_SIZE + 1, DIM), dtype=wp.float32, device=device))
    history.append(wp.zeros((BATCH_SIZE, DIM), dtype=wp.float32, device=device))
    with pytest.raises(ValueError, match="type"):
        history.append(wp.zeros((BATCH_SIZE, DIM), dtype=wp.float64, device=device))
    with pytest.raises(ValueError, match="contiguous"):
        history.append(wp.from_torch(torch.zeros(BATCH_SIZE, 2 * DIM, device=device)[:, ::2]))
    sample_out = wp.zeros((BATCH_SIZE, DIM), dtype=wp.float32, device=device)
    with pytest.raises(RuntimeError, match="stack_dim"):
        history.read_stacked(sample_out)
    with pytest.raises(ValueError, match="shape"):
        history.read(sample_out)
    delay = DelayBufferWarp(2, BATCH_SIZE, device)
    with pytest.raises(ValueError, match="larger than the history length"):
        delay.set_time_lag(3)
    with pytest.raises(ValueError, match="negative"):
        delay.set_time_lag(torch.full((BATCH_SIZE,), -1, dtype=torch.int, device=device))
    with pytest.raises(TypeError, match="dtype"):
        delay.set_time_lag(torch.zeros(BATCH_SIZE, dtype=torch.float32, device=device))
    strided = wp.from_torch(torch.zeros(BATCH_SIZE, 2 * DIM, device=device)[:, ::2])
    with pytest.raises(ValueError, match="contiguous"):
        delay.compute(strided, wp.zeros((BATCH_SIZE, DIM), dtype=wp.float32, device=device))
    # a first append or record inside a capture would record the storage's allocation, which replays clear
    data = wp.zeros((BATCH_SIZE, DIM), dtype=wp.float32, device=device)
    for first_call in (
        CircularBufferWarp(2, BATCH_SIZE, device).append,
        DelayBufferWarp(2, BATCH_SIZE, device).compute,
    ):
        args = (data,) if first_call.__name__ == "append" else (data, data)
        with pytest.raises(RuntimeError, match="before capturing"):
            with wp.ScopedCapture(device=device):
                first_call(*args)
