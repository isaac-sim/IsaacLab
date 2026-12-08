# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Parity of :class:`CircularBufferWarp` and :class:`DelayBufferWarp` with :class:`CircularBuffer` and
:class:`DelayBuffer`, outside any capture and recorded into the caller's capture."""

from __future__ import annotations

import contextlib

import pytest
import torch
import warp as wp

from isaaclab.test.utils import DeviceScope, test_devices
from isaaclab.utils.buffers import (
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


def _rgb_slice(step: int, device: str) -> torch.Tensor:
    """The RGB channels of an RGBA image, strided, as camera terms slice them before appending."""
    return _sample(step, device, (4, 5, 4), torch.uint8)[..., :3]


def _strided(data: torch.Tensor) -> torch.Tensor:
    """``data`` as every other element of a wider array: equal values, strided."""
    return data.repeat_interleave(2, dim=-1)[..., ::2]


# name: (sample at a step, stack_dim, max_len)
LAYOUTS = {
    "scalar": (lambda step, device: _sample(step, device, ()), None, 4),
    "vector": (lambda step, device: _sample(step, device), None, 4),
    # 6 and 5 bytes per sample: copied element by element
    "half": (lambda step, device: _sample(step, device, (DIM,), torch.float16), None, 4),
    "bytes": (lambda step, device: _sample(step, device, (5,), torch.uint8), None, 4),
    # 8 bytes per sample, copied element by element: rows 9 bytes apart, or starting one byte off a word
    "bytes_odd_rows": (lambda step, device: _sample(step, device, (9,), torch.uint8)[:, :8], None, 4),
    "bytes_offset": (lambda step, device: _sample(step, device, (16,), torch.uint8)[:, 1:9], None, 4),
    "grid_stacked_last": (lambda step, device: _sample(step, device, (4, 5)), -1, 4),
    "rgb_stacked_last": (lambda step, device: _sample(step, device, (4, 5, 3), torch.uint8), -1, 4),
    # 2-byte pixels, not whole words: the stack is read element by element
    "rg_stacked_last": (lambda step, device: _sample(step, device, (4, 5, 2), torch.uint8), -1, 3),
    "rgb_channels_first_stacked": (_channels_first, 1, 4),
    # a depth image, 96 bytes per sample: copied in 8-byte words
    "depth_channels_first_stacked": (lambda step, device: _sample(step, device, (1, 4, 6)), 1, 3),
    "rgba_channels_first_stacked": (lambda step, device: _channels_first(step, device, 4), 1, 3),
    # strided samples, appended without a copy: an RGB slice, channels last and moved first as CameraFrameStack does
    "rgb_slice_stacked_last": (_rgb_slice, -1, 4),
    "rgb_slice_channels_first_stacked": (lambda step, device: _rgb_slice(step, device).movedim(-1, 1), 1, 3),
}

# step: the batches reset after its append, None for every batch
RESETS = {2: [0, 3], 4: [1, 3], 7: [1, 4], 11: None}


@pytest.mark.parametrize("device", test_devices())
@pytest.mark.parametrize("layout", LAYOUTS)
def test_circular_buffer_matches_torch(device, layout):
    """Before the first append the history reads zeros; after each append of a contiguous or strided sample and
    each reset, by mask and of every batch, it reads as CircularBuffer's: in time order (for samples of up to two
    dimensions, as a Warp array has at most four), and stacked along stack_dim; the current length is
    CircularBuffer's."""
    sample, stack_dim, max_len = LAYOUTS[layout]
    reference = CircularBuffer(max_len, BATCH_SIZE, device, stack_dim=stack_dim)
    first = sample(0, device)
    sample_shape, dtype = tuple(first.shape[1:]), wp.dtype_from_torch(first.dtype)
    buffer = CircularBufferWarp(max_len, BATCH_SIZE, device, sample_shape, dtype, stack_dim=stack_dim)
    history_out = torch.ones((BATCH_SIZE, max_len, *first.shape[1:]), dtype=first.dtype, device=device)
    if first.ndim <= 3:
        buffer.read(wp.from_torch(history_out))
        assert not history_out.any()
    for step in range(12):
        data = sample(step, device)
        reference.append(data)
        buffer.append(wp.from_torch(data))
        if step in RESETS:
            mask = None if RESETS[step] is None else _mask(RESETS[step], device)
            reference.reset(None if mask is None else wp.to_torch(mask))
            buffer.reset(mask)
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
@pytest.mark.parametrize("shape", [(DIM,), (2, DIM)])
@pytest.mark.parametrize("target", ["out", "in-place", "strided-input"])
def test_delay_buffer_matches_torch(device, shape, target):
    """With lags written into time_lags, the delayed data matches DelayBuffer, written to another array, in place,
    or from a strided input: reads without recording, lags longer than the history since a reset, and resets by mask
    and of every batch."""
    history_length = 3
    reference = DelayBuffer(history_length, BATCH_SIZE, device)
    buffer = DelayBufferWarp(history_length, BATCH_SIZE, device, shape, wp.float32)
    lags = torch.tensor([0, 1, 2, 3, 1, 2], dtype=torch.int32, device=device)
    reference.set_time_lag(lags)
    wp.to_torch(buffer.time_lags).copy_(lags)
    out = wp.zeros((BATCH_SIZE, *shape), dtype=wp.float32, device=device)
    for step in range(14):
        data = _sample(step, device, shape)
        update_history = step % 3 != 2
        if step == 4:
            reference.reset(torch.tensor([0, 3], device=device))
            buffer.reset(_mask([0, 3], device))
        elif step == 6:
            reference.set_time_lag(2, [2, 5])
            wp.to_torch(buffer.time_lags)[[2, 5]] = 2
        elif step == 9:
            reference.reset([1, 3])
            buffer.reset(_mask([1, 3], device))
        elif step == 12:
            reference.reset()
            buffer.reset()
        expected = reference.compute(data, update_history=update_history)
        if target == "in-place":
            wp.to_torch(out).copy_(data)
            buffer.compute(out, out, update_history=update_history)
        else:
            source = _strided(data) if target == "strided-input" else data
            buffer.compute(wp.from_torch(source), out, update_history=update_history)
        torch.testing.assert_close(wp.to_torch(out), expected, msg=f"step {step}")
    torch.testing.assert_close(wp.to_torch(buffer.num_pushes).long(), reference.num_pushes)


@pytest.mark.parametrize("device", test_devices(DeviceScope.CUDA))
@pytest.mark.parametrize("hold_prob", [0.0, 0.5, 1.0])
def test_delay_buffer_draws_lags(device, hold_prob):
    """Lags drawn by the buffer stay in [min_lag, history_length], are kept until a reset at hold_prob 1, change at
    hold_prob 0, and are drawn again on reset only for the masked batches; each output is
    DelayBuffer's at those lags."""
    history_length, min_lag = 4, 1
    torch.manual_seed(0)
    buffer = DelayBufferWarp(
        history_length, BATCH_SIZE, device, (DIM,), wp.float32, min_lag=min_lag, hold_prob=hold_prob
    )
    reference = DelayBuffer(history_length, BATCH_SIZE, device)
    out = wp.zeros((BATCH_SIZE, DIM), dtype=wp.float32, device=device)
    history = []
    resets = {6: [0, 3], 9: [1, 4]}
    for step in range(12):
        previous = wp.to_torch(buffer.time_lags).clone()
        if step in resets:
            reset_ids = resets[step]
            reference.reset(reset_ids)
            buffer.reset(_mask(reset_ids, device))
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
        buffers = [DelayBufferWarp(8, 64, device, (DIM,), wp.float32, hold_prob=1.0) for _ in range(2)]
        return [wp.to_torch(buffer.time_lags).clone() for buffer in buffers]

    first, second = draw()
    assert not torch.equal(first, second)
    for lags, again in zip((first, second), draw()):
        torch.testing.assert_close(lags, again)


def _input(device: str, shape: tuple[int, ...], strided: bool) -> wp.array:
    """An input the steps write in place, contiguous or strided."""
    data = _sample(0, device, shape)
    return wp.from_torch(_strided(data) if strided else data.clone())


def _circular(device: str, strided: bool = False) -> tuple[CircularBufferWarp, dict[str, wp.array]]:
    """A circular buffer stacking along its first sample dimension, with its input, mask and outputs."""
    buffer = CircularBufferWarp(3, BATCH_SIZE, device, (2, DIM), wp.float32, stack_dim=1)
    arrays = {
        "data": _input(device, (2, DIM), strided),
        "mask": wp.zeros(BATCH_SIZE, dtype=wp.bool, device=device),
        "history": wp.zeros((BATCH_SIZE, 3, 2, DIM), dtype=wp.float32, device=device),
        "stacked": wp.zeros((BATCH_SIZE, 6, DIM), dtype=wp.float32, device=device),
    }
    return buffer, arrays


def _delay(device: str, strided: bool = False) -> tuple[DelayBufferWarp, dict[str, wp.array]]:
    """A delay buffer drawing its lags, with its input, mask and output."""
    buffer = DelayBufferWarp(2, BATCH_SIZE, device, (DIM,), wp.float32, hold_prob=0.5)
    arrays = {
        "data": _input(device, (DIM,), strided),
        "mask": wp.zeros(BATCH_SIZE, dtype=wp.bool, device=device),
        "out": wp.zeros((BATCH_SIZE, DIM), dtype=wp.float32, device=device),
    }
    return buffer, arrays


# name: (buffer, public call)
CAPTURED_CALLS = {
    "circular.append": (_circular, lambda buffer, arrays: buffer.append(arrays["data"])),
    "circular.append_strided": (
        lambda device: _circular(device, strided=True),
        lambda buffer, arrays: buffer.append(arrays["data"]),
    ),
    "circular.read": (_circular, lambda buffer, arrays: buffer.read(arrays["history"])),
    "circular.read_stacked": (_circular, lambda buffer, arrays: buffer.read_stacked(arrays["stacked"])),
    "circular.reset_mask": (_circular, lambda buffer, arrays: buffer.reset(batch_mask=arrays["mask"])),
    "circular.reset_all": (_circular, lambda buffer, arrays: buffer.reset()),
    "delay.compute": (_delay, lambda buffer, arrays: buffer.compute(arrays["data"], arrays["out"])),
    "delay.compute_strided": (
        lambda device: _delay(device, strided=True),
        lambda buffer, arrays: buffer.compute(arrays["data"], arrays["out"]),
    ),
    "delay.compute_without_record": (
        _delay,
        lambda buffer, arrays: buffer.compute(arrays["data"], arrays["out"], update_history=False),
    ),
    "delay.reset_mask": (_delay, lambda buffer, arrays: buffer.reset(batch_mask=arrays["mask"])),
    "delay.reset_all": (_delay, lambda buffer, arrays: buffer.reset()),
}


def _step(buffer, arrays: dict[str, wp.array], step: int):
    """Write the step's input and mask in place and record the input outside any capture."""
    wp.to_torch(arrays["data"]).copy_(_sample(step, buffer.device, tuple(arrays["data"].shape[1:])))
    wp.to_torch(arrays["mask"]).copy_(torch.arange(BATCH_SIZE, device=buffer.device) % 3 == step % 3)
    if isinstance(buffer, CircularBufferWarp):
        buffer.append(arrays["data"])
    else:
        buffer.compute(arrays["data"], arrays["out"])


def _state(buffer, arrays: dict[str, wp.array]) -> list[torch.Tensor]:
    """The buffer's samples, counts and lags, and the call's outputs."""
    if isinstance(buffer, CircularBufferWarp):
        history = wp.zeros_like(arrays["history"])
        buffer.read(history)
        state = [history, buffer.current_length, arrays["history"], arrays["stacked"]]
    else:
        state = [buffer.num_pushes, buffer.time_lags, arrays["out"]]
    return [wp.to_torch(array).clone() for array in state]


# Torch joining a recording changes only the stream and memory pool the calls run in: one call per buffer shows it
TORCH_JOINS = ("circular.append", "delay.compute")


@pytest.mark.parametrize("device", test_devices(DeviceScope.CUDA))
@pytest.mark.parametrize(
    "call, torch_joins",
    [pytest.param(call, False, id=call) for call in CAPTURED_CALLS]
    + [pytest.param(call, True, id=f"{call}-torch-joins") for call in TORCH_JOINS],
)
def test_buffer_calls_replay_as_they_run(device, call, torch_joins):
    """A graph recording a public call replays as the call runs outside any capture, step after step, with inputs
    changed in place: recorded by Warp alone, and with Torch joining the recording on Warp's stream from a memory
    pool of its own, as the MDP2 environment records a step."""
    build, run = CAPTURED_CALLS[call]
    torch.manual_seed(0)
    eager = build(device)
    torch.manual_seed(0)
    recorded = build(device)
    for buffer, arrays in (eager, recorded):
        _step(buffer, arrays, 0)
        run(buffer, arrays)
    pool = torch.cuda.MemPool() if torch_joins else None
    with contextlib.ExitStack() as recording:
        if torch_joins:
            recording.enter_context(torch.cuda.stream(wp.stream_to_torch(wp.get_stream(device))))
            recording.enter_context(torch.cuda.use_mem_pool(pool))
        capture = recording.enter_context(wp.ScopedCapture(device=device))
        run(*recorded)
    for step in range(1, 6):
        for buffer, arrays in (eager, recorded):
            _step(buffer, arrays, step)
        run(*eager)
        wp.capture_launch(capture.graph)
        for expected, replayed in zip(_state(*eager), _state(*recorded)):
            torch.testing.assert_close(replayed, expected, msg=f"step {step}")


@pytest.mark.parametrize("device", test_devices(DeviceScope.CUDA))
def test_buffers_reject_invalid_inputs(device):
    """Invalid arguments raise as they do on CircularBuffer and DelayBuffer, before any launch."""
    with pytest.raises(ValueError, match="greater than zero"):
        CircularBufferWarp(0, BATCH_SIZE, device, (DIM,), wp.float32)
    with pytest.raises(ValueError, match="stack_dim"):
        CircularBufferWarp(2, BATCH_SIZE, device, (DIM,), wp.float32, stack_dim=0)
    with pytest.raises(ValueError, match="min_lag"):
        DelayBufferWarp(2, BATCH_SIZE, device, (DIM,), wp.float32, min_lag=3)
    with pytest.raises(ValueError, match="hold_prob"):
        DelayBufferWarp(2, BATCH_SIZE, device, (DIM,), wp.float32, hold_prob=1.5)
    with pytest.raises(IndexError, match="stack_dim"):
        CircularBufferWarp(2, BATCH_SIZE, device, (DIM,), wp.float32, stack_dim=2)
    history = CircularBufferWarp(2, BATCH_SIZE, device, (DIM,), wp.float32)
    with pytest.raises(ValueError, match="shape"):
        history.append(wp.zeros((BATCH_SIZE + 1, DIM), dtype=wp.float32, device=device))
    history.append(wp.zeros((BATCH_SIZE, DIM), dtype=wp.float32, device=device))
    with pytest.raises(ValueError, match="type"):
        history.append(wp.zeros((BATCH_SIZE, DIM), dtype=wp.float64, device=device))
    sample_out = wp.zeros((BATCH_SIZE, DIM), dtype=wp.float32, device=device)
    with pytest.raises(RuntimeError, match="stack_dim"):
        history.read_stacked(sample_out)
    with pytest.raises(ValueError, match="shape"):
        history.read(sample_out)
    delay = DelayBufferWarp(2, BATCH_SIZE, device, (DIM,), wp.float32)
    wide = wp.zeros((BATCH_SIZE, 2 * DIM), dtype=wp.float32, device=device)
    with pytest.raises(ValueError, match="shape"):
        delay.compute(wide, wp.zeros_like(wide))
    strided = wp.from_torch(_strided(torch.zeros(BATCH_SIZE, DIM, device=device)))
    with pytest.raises(ValueError, match="contiguous"):
        delay.compute(wp.zeros((BATCH_SIZE, DIM), dtype=wp.float32, device=device), strided)


@pytest.mark.parametrize("device", test_devices(DeviceScope.CUDA))
def test_buffers_record_their_first_call(device):
    """Both buffers allocate at construction, so a graph may record their first calls; replayed, it writes what the
    Torch buffers compute."""
    data = wp.from_torch(_sample(0, device).clone())
    circular = CircularBufferWarp(3, BATCH_SIZE, device, (DIM,), wp.float32)
    delay = DelayBufferWarp(2, BATCH_SIZE, device, (DIM,), wp.float32)
    history = wp.zeros((BATCH_SIZE, 3, DIM), dtype=wp.float32, device=device)
    delayed = wp.zeros((BATCH_SIZE, DIM), dtype=wp.float32, device=device)
    with wp.ScopedCapture(device=device) as capture:
        circular.append(data)
        circular.read(history)
        delay.compute(data, delayed)
    wp.capture_launch(capture.graph)
    reference = CircularBuffer(3, BATCH_SIZE, device)
    reference.append(wp.to_torch(data))
    torch.testing.assert_close(wp.to_torch(history), reference.buffer)
    torch.testing.assert_close(wp.to_torch(delayed), DelayBuffer(2, BATCH_SIZE, device).compute(wp.to_torch(data)))
