# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Warp kernels used by the Warp circular and delay buffers, and the view they read strided inputs through."""

from __future__ import annotations

from typing import Any

import warp as wp

"""
Shared kernels.
"""


@wp.func
def _read_lag(time_lags: wp.array(dtype=wp.int32), read_lags: wp.array(dtype=wp.int32), pushes: int, batch_id: int):
    """The lag a batch's new sample is read at: its lag, bounded by the samples recorded before it, and at most one
    above the previous read lag, so no read is older than the previous one."""
    return wp.min(wp.min(time_lags[batch_id], pushes), read_lags[batch_id] + 1)


@wp.kernel(enable_backward=False)
def count_sample(
    num_pushes: wp.array(dtype=wp.int32),
    index: wp.array(dtype=wp.int32),
    length: wp.int32,
    limit: wp.int32,
    time_lags: wp.array(dtype=wp.int32),
    read_lags: wp.array(dtype=wp.int32),
):
    """Count the new sample of each batch, up to ``limit``, and advance the slot index that every batch shares over
    ``length`` slots. A delay buffer, which passes its lags, first keeps the lag its new sample was read at
    (:func:`_delayed`)."""
    batch_id = wp.tid()
    if read_lags:
        read_lags[batch_id] = _read_lag(time_lags, read_lags, num_pushes[batch_id], batch_id)
    if num_pushes[batch_id] < limit:
        num_pushes[batch_id] = num_pushes[batch_id] + 1
    if batch_id == 0:
        index[0] = (index[0] + 1) % length


@wp.func
def _element(data: wp.array(dtype=Any, ndim=4), batch_id: int, i: int):
    """Element ``i``, in row-major order, of a batch's sample viewed as (batch, three sample dimensions), read through
    the array's strides."""
    rows = data.shape[2] * data.shape[3]
    return data[batch_id, i // rows, (i // data.shape[3]) % data.shape[2], i % data.shape[3]]


def padded_view(array: wp.array) -> wp.array:
    """``array`` viewed with its strides as :func:`_element` reads it: (batch, three sample dimensions), leading sample
    dimensions of size one added."""
    pad = 4 - array.ndim
    return wp.array(
        ptr=array.ptr,
        dtype=array.dtype,
        shape=(array.shape[0], *(1,) * pad, *array.shape[1:]),
        strides=(array.strides[0], *(0,) * pad, *array.strides[1:]),
        device=array.device,
    )


"""
Circular buffer kernels.

The storage is a ring of slots per batch, viewed as (batch, slot, elements). The slot of the newest sample is shared by
every batch and kept on the device; each batch counts its samples since its last reset.
"""


@wp.func
def _write(
    storage: wp.array(dtype=Any, ndim=3),
    head: wp.array(dtype=wp.int32),
    num_pushes: wp.array(dtype=wp.int32),
    batch_id: int,
    i: int,
    value: Any,
):
    """Write element ``i`` of a batch's new sample into the slot after the newest one, or into every slot for the
    first sample after a reset."""
    if num_pushes[batch_id] == 0:
        for slot in range(storage.shape[1]):
            storage[batch_id, slot, i] = value
    else:
        storage[batch_id, (head[0] + 1) % storage.shape[1], i] = value


@wp.kernel(enable_backward=False)
def write_history(
    data: wp.array(dtype=Any, ndim=2),
    head: wp.array(dtype=wp.int32),
    num_pushes: wp.array(dtype=wp.int32),
    storage: wp.array(dtype=Any, ndim=3),
):
    """Write a contiguous sample, viewed as (batch, elements or words), one element or word per thread."""
    batch_id, i = wp.tid()
    _write(storage, head, num_pushes, batch_id, i, data[batch_id, i])


@wp.kernel(enable_backward=False)
def write_history_strided(
    data: wp.array(dtype=Any, ndim=4),
    head: wp.array(dtype=wp.int32),
    num_pushes: wp.array(dtype=wp.int32),
    storage: wp.array(dtype=Any, ndim=3),
):
    """Write a strided sample, viewed as (batch, three sample dimensions), one element per thread over (batch,
    elements), each read through the sample's strides."""
    batch_id, i = wp.tid()
    _write(storage, head, num_pushes, batch_id, i, _element(data, batch_id, i))


@wp.kernel(enable_backward=False)
def read_history(
    storage: wp.array(dtype=Any, ndim=4),
    head: wp.array(dtype=wp.int32),
    num_pushes: wp.array(dtype=wp.int32),
    out: wp.array(dtype=Any, ndim=4),
):
    """Write each batch's samples in time order, oldest first, or zeros for a batch with no sample since its reset.
    Storage is (batch, slot, outer, inner) and ``out`` (batch, outer, sample, inner): each sample is ``outer`` blocks of
    ``inner`` elements, or words. One element per thread: a thread that copied every sample of its element would wait
    for each store before the next load, as ``out`` may alias the storage."""
    batch_id, o, t, i = wp.tid()
    if num_pushes[batch_id] == 0:
        out[batch_id, o, t, i] = out.dtype(0)
    else:
        out[batch_id, o, t, i] = storage[batch_id, (head[0] + 1 + t) % storage.shape[1], o, i]


@wp.kernel(enable_backward=False)
def reset_counts(batch_mask: wp.array(dtype=wp.bool), num_pushes: wp.array(dtype=wp.int32)):
    """Clear the sample counts of the masked batches, or of every batch without a mask: their next sample fills every
    slot, and reads before it write zeros."""
    batch_id = wp.tid()
    if batch_mask:
        if not batch_mask[batch_id]:
            return
    num_pushes[batch_id] = 0


"""
Delay buffer kernels.
"""


@wp.func
def _draw_lag(rng_state: wp.array(dtype=wp.uint32), batch_id: int, min_lag: int, max_lag: int) -> int:
    """Draw a lag in ``[min_lag, max_lag]`` from the batch's random state and store the advanced state."""
    state = rng_state[batch_id]
    lag = wp.randi(state, min_lag, max_lag + 1)
    rng_state[batch_id] = state
    return lag


@wp.kernel(enable_backward=False)
def resample_lags(
    rng_state: wp.array(dtype=wp.uint32),
    min_lag: wp.int32,
    max_lag: wp.int32,
    hold_prob: wp.float32,
    time_lags: wp.array(dtype=wp.int32),
):
    """Draw each batch's lag again with probability ``1 - hold_prob``."""
    batch_id = wp.tid()
    state = rng_state[batch_id]
    resample = wp.randf(state) >= hold_prob
    rng_state[batch_id] = state
    if resample:
        time_lags[batch_id] = _draw_lag(rng_state, batch_id, min_lag, max_lag)


@wp.func
def _delayed(
    value: Any,
    write_index: wp.array(dtype=wp.int32),
    num_pushes: wp.array(dtype=wp.int32),
    time_lags: wp.array(dtype=wp.int32),
    read_lags: wp.array(dtype=wp.int32),
    storage: wp.array(dtype=Any, ndim=3),
    batch_id: int,
    i: int,
    record: wp.int32,
):
    """Element ``i`` of a batch's sample its read lag (:func:`_read_lag`) before the newest one; ``value`` is the
    input's element.

    With ``record``, first record the input at the write index, and lag zero returns the input; :func:`count_sample`
    then keeps the read lag and advances the write index and the push counts. Otherwise the latest read lag counts from
    the latest recorded sample, and a batch with no sample since its reset returns the input.
    """
    length = storage.shape[0]
    pushes = num_pushes[batch_id]
    delayed = value
    if record:
        index = write_index[0]
        storage[index, batch_id, i] = value
        lag = _read_lag(time_lags, read_lags, pushes, batch_id)
        if lag > 0:
            delayed = storage[(index - lag + length) % length, batch_id, i]
    elif pushes > 0:
        delayed = storage[(write_index[0] - 1 - read_lags[batch_id] + length) % length, batch_id, i]
    return delayed


@wp.kernel(enable_backward=False)
def write_delayed(
    data: wp.array(dtype=Any, ndim=2),
    write_index: wp.array(dtype=wp.int32),
    num_pushes: wp.array(dtype=wp.int32),
    time_lags: wp.array(dtype=wp.int32),
    read_lags: wp.array(dtype=wp.int32),
    storage: wp.array(dtype=Any, ndim=3),
    out: wp.array(dtype=Any, ndim=2),
    record: wp.int32,
):
    """Write each batch's delayed sample (:func:`_delayed`) into ``out``, one element per thread. ``out`` may be
    ``data``."""
    batch_id, i = wp.tid()
    out[batch_id, i] = _delayed(
        data[batch_id, i], write_index, num_pushes, time_lags, read_lags, storage, batch_id, i, record
    )


@wp.kernel(enable_backward=False)
def write_delayed_strided(
    data: wp.array(dtype=Any, ndim=4),
    write_index: wp.array(dtype=wp.int32),
    num_pushes: wp.array(dtype=wp.int32),
    time_lags: wp.array(dtype=wp.int32),
    read_lags: wp.array(dtype=wp.int32),
    storage: wp.array(dtype=Any, ndim=3),
    out: wp.array(dtype=Any, ndim=2),
    record: wp.int32,
):
    """As :func:`write_delayed`, for a strided input viewed as (batch, three sample dimensions), each element read
    through the input's strides."""
    batch_id, i = wp.tid()
    value = _element(data, batch_id, i)
    out[batch_id, i] = _delayed(value, write_index, num_pushes, time_lags, read_lags, storage, batch_id, i, record)


@wp.kernel(enable_backward=False)
def reset_delay_mask(
    batch_mask: wp.array(dtype=wp.bool),
    rng_state: wp.array(dtype=wp.uint32),
    min_lag: wp.int32,
    max_lag: wp.int32,
    num_pushes: wp.array(dtype=wp.int32),
    time_lags: wp.array(dtype=wp.int32),
):
    """Clear the samples of the masked batches, or of every batch without a mask, and draw their lags again when the
    buffer draws them, which it shows by passing its random states."""
    batch_id = wp.tid()
    if batch_mask:
        if not batch_mask[batch_id]:
            return
    num_pushes[batch_id] = 0
    if rng_state:
        time_lags[batch_id] = _draw_lag(rng_state, batch_id, min_lag, max_lag)
