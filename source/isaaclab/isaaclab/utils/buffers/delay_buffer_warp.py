# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

from collections.abc import Sequence

import torch
import warp as wp

from ..array import index_fill_
from ..warp.kernels import initialize_rng_state
from . import kernels
from .delay_buffer import _check_time_lag, _reset_batches


class DelayBufferWarp:
    """Per-batch delay of batched Warp data by up to ``history_length`` samples, as
    :class:`~isaaclab.utils.buffers.DelayBuffer`.

    Each recording call writes one sample and writes each batch's sample its lag before it into an array the caller
    owns; until enough samples exist since initialization or reset, the oldest one recorded since is written. The
    storage is a ring of ``history_length + 1`` samples over a write index kept on the device, allocated on the first
    recording call. Samples are contiguous arrays of shape (batch_size, ...).

    Lags are set with :meth:`set_time_lag`, or, with ``hold_prob`` set, drawn by the buffer from
    ``[min_lag, history_length]``. The buffer draws on the device from one Warp random state per batch, seeded at
    construction from Torch's global generator.

    Recording, reading and resetting by mask or every batch launch Warp kernels and, after the first recording call,
    neither allocate nor synchronize with the host, so a caller may capture these calls into a CUDA graph. Resetting by
    ids and :meth:`set_time_lag` run Torch operations, as the Torch buffer does.
    """

    def __init__(
        self, history_length: int, batch_size: int, device: str, *, min_lag: int = 0, hold_prob: float | None = None
    ):
        """Initialize the buffer.

        Args:
            history_length: The largest lag, in samples. The minimum acceptable value is zero, which stores only the
                latest sample.
            batch_size: Number of batches.
            device: Device of the buffer.
            min_lag: Smallest lag drawn when ``hold_prob`` is set, with ``history_length`` the inclusive largest.
                Defaults to zero.
            hold_prob: Probability of keeping a batch's lag on each recorded sample. Defaults to None, which keeps the
                lags set through :meth:`set_time_lag`. Setting a probability draws every lag at initialization and on
                reset: 1.0 keeps that lag until reset, and 0.0 draws it again on every recorded sample.

        Raises:
            ValueError: If ``min_lag`` is not an integer in ``[0, history_length]``, or ``hold_prob`` is not in
                ``[0, 1]``.
        """
        self._history_length = max(0, history_length)
        if type(min_lag) is not int or not 0 <= min_lag <= self._history_length:
            raise ValueError("min_lag must be an integer in [0, history_length].")
        if hold_prob is not None and not 0.0 <= hold_prob <= 1.0:
            raise ValueError("hold_prob must be in [0, 1].")
        self._min_lag = min_lag
        self._hold_prob = hold_prob
        self._batch_size = batch_size
        self._device = device
        # allocated on the first recording call: (history_length + 1, batch_size, elements per sample)
        self._storage: wp.array | None = None
        self._sample_shape: tuple[int, ...] | None = None
        # slot of the next sample, shared by every batch, and each batch's sample count and lag
        self._write_index = wp.zeros(1, dtype=wp.int32, device=device)
        self._num_pushes = wp.zeros(batch_size, dtype=wp.int32, device=device)
        self._time_lags = wp.zeros(batch_size, dtype=wp.int32, device=device)
        # one random state per batch, built below when the buffer draws the lags
        self._rng_state: wp.array | None = None

        # Torch views of the counts and lags for resets by ids and set_time_lag, taken once: each view costs host time
        self._num_pushes_torch = wp.to_torch(self._num_pushes)
        self._time_lags_torch = wp.to_torch(self._time_lags)
        if hold_prob is not None:
            seed = int(torch.randint(0, 2**31 - 1, (1,)).item())
            self._rng_state = wp.empty(batch_size, dtype=wp.uint32, device=device)
            wp.launch(initialize_rng_state, dim=batch_size, inputs=[seed], outputs=[self._rng_state], device=device)
            self.reset()

    """
    Properties.
    """

    @property
    def batch_size(self) -> int:
        """Number of batches."""
        return self._batch_size

    @property
    def device(self) -> str:
        """Device of the buffer."""
        return self._device

    @property
    def history_length(self) -> int:
        """The largest lag, in samples."""
        return self._history_length

    @property
    def num_pushes(self) -> wp.array:
        """Number of samples recorded since each batch's last reset. Shape is (batch_size,).

        Callers may read this device array; they must not modify it.
        """
        return self._num_pushes

    @property
    def time_lags(self) -> wp.array:
        """The lag of each batch, in samples. Shape is (batch_size,).

        Call :meth:`set_time_lag` to validate external inputs. Callers generating bounded lags on the device may
        update this array in place, keeping every value in ``[0, history_length]``.
        """
        return self._time_lags

    @property
    def min_time_lag(self) -> int:
        """Smallest lag over the batches. Reading it synchronizes the host with the device."""
        return int(self._time_lags_torch.min())

    @property
    def max_time_lag(self) -> int:
        """Largest lag over the batches. Reading it synchronizes the host with the device."""
        return int(self._time_lags_torch.max())

    """
    Operations.
    """

    def set_time_lag(self, time_lag: int | torch.Tensor, batch_ids: Sequence[int] | slice | torch.Tensor | None = None):
        """Set the lag of the selected batches, as :meth:`~isaaclab.utils.buffers.DelayBuffer.set_time_lag` does.

        Args:
            time_lag: The lag. An integer sets one lag for the selected batches; an integer tensor sets one per
                selected batch, and is validated on the host, which synchronizes it with the device.
            batch_ids: Batches to set, as indices, a slice or a boolean Torch tensor. Defaults to None, which sets
                every batch.

        Raises:
            TypeError: If ``time_lag`` is neither an integer nor an integer tensor.
            ValueError: If the tensor does not have one lag per selected batch, or a lag is negative or larger than
                the history length.
        """
        lags = self._time_lags_torch
        selected = slice(None) if batch_ids is None else batch_ids
        _check_time_lag(time_lag, lags[selected].shape, self._history_length)
        if isinstance(time_lag, int):
            index_fill_(lags, selected, time_lag)
        else:
            lags[selected] = time_lag.to(device=lags.device, dtype=lags.dtype)

    def reset(self, batch_ids: Sequence[int] | slice | torch.Tensor | None = None, batch_mask: wp.array | None = None):
        """Clear the samples of the selected batches.

        Lags drawn by the buffer (``hold_prob`` set) are drawn again for these batches, on the device; lags set
        through :meth:`set_time_lag` are kept.

        Args:
            batch_ids: Batches to reset, as indices, a slice or a boolean Torch tensor, reset with the Torch buffer's
                operations. Defaults to None, which resets every batch unless ``batch_mask`` is given.
            batch_mask: Boolean mask of the batches to reset, used as given. Shape is (batch_size,). Takes precedence
                over ``batch_ids``. Defaults to None.
        """
        if batch_mask is None and batch_ids is not None:
            lag_range = None if self._hold_prob is None else (self._min_lag, self._history_length)
            _reset_batches(self._num_pushes_torch, self._time_lags_torch, batch_ids, lag_range)
            return
        # without a mask, the kernel resets every batch
        inputs = [batch_mask, self._rng_state, self._min_lag, self._history_length, self._num_pushes, self._time_lags]
        wp.launch(kernels.reset_delay_mask, dim=self._batch_size, inputs=inputs, device=self._device)

    def compute(self, data: wp.array, out: wp.array, *, update_history: bool = True):
        """Write the delayed data into ``out``, recording ``data`` as a new sample if ``update_history``.

        Args:
            data: The input data. Shape is (batch_size, ...), contiguous.
            out: The delayed data, of the shape and type of ``data``, contiguous. It may be ``data``.
            update_history: Whether to record the input as a new sample. Defaults to True. If False, write the delayed
                sample relative to the latest recorded one without modifying the buffer; batches with no recorded
                sample since initialization or reset get the input instead.

        Raises:
            ValueError: If the data has another batch size, or another shape or type than the first recorded sample,
                ``out`` another shape or type than the data, or either is not contiguous.
            RuntimeError: If the first recording call runs inside a CUDA graph capture, which would record the
                allocation of the storage and clear it on every replay.
        """
        if data.shape[0] != self._batch_size:
            raise ValueError(f"The input data has '{data.shape[0]}' batch size while expecting '{self._batch_size}'")
        if out.shape != data.shape or out.dtype != data.dtype:
            raise ValueError(f"Expected an output of shape {data.shape} and type {data.dtype.__name__}.")
        if not (data.is_contiguous and out.is_contiguous):
            raise ValueError("The data and the output must be contiguous.")
        if self._storage is None:
            if not update_history:
                wp.copy(out, data)
                return
            if wp.get_device(self._device).is_capturing:
                raise RuntimeError("The first record allocates the buffer: record once before capturing a CUDA graph.")
            self._sample_shape = tuple(data.shape[1:])
            shape = (self._history_length + 1, self._batch_size, data.size // self._batch_size)
            self._storage = wp.zeros(shape, dtype=data.dtype, device=self._device)
        elif data.shape[1:] != self._sample_shape or data.dtype != self._storage.dtype:
            raise ValueError(
                f"Expected data of shape {(self._batch_size, *self._sample_shape)} and type"
                f" {self._storage.dtype.__name__}, received {data.shape} and {data.dtype.__name__}."
            )
        if update_history:
            self._record_sample(data, out)
        else:
            self._write_delayed(data, out)

    """
    Internal helpers.
    """

    def _write_delayed(self, data: wp.array, out: wp.array):
        """Write the delayed sample relative to the latest recorded one into ``out``, without recording."""
        dim, inputs = self._delay_inputs(data, out)
        wp.launch(kernels.write_delayed, dim=dim, inputs=[*inputs, 0], device=self._device)

    def _record_sample(self, data: wp.array, out: wp.array):
        """Record ``data`` as a new sample and write the delayed one into ``out``, drawing lags again first when the
        buffer draws them on every sample."""
        if self._hold_prob is not None and self._hold_prob < 1.0:
            lag_inputs = [self._rng_state, self._min_lag, self._history_length, self._hold_prob, self._time_lags]
            wp.launch(kernels.resample_lags, dim=self._batch_size, inputs=lag_inputs, device=self._device)
        dim, inputs = self._delay_inputs(data, out)
        wp.launch(kernels.write_delayed, dim=dim, inputs=[*inputs, 1], device=self._device)
        # counted as far as an int32 holds, as the Torch buffer's num_pushes counts every sample
        count_inputs = [self._num_pushes, self._write_index, self._history_length + 1, 2147483647]
        wp.launch(kernels.count_sample, dim=self._batch_size, inputs=count_inputs, device=self._device)

    def _delay_inputs(self, data: wp.array, out: wp.array) -> tuple[tuple[int, int], list]:
        """Launch dimension and inputs of the kernels that write the delayed sample, over (batch, elements) views."""
        if data.ndim != 2:
            data, out = (array.reshape((self._batch_size, -1)) for array in (data, out))
        return data.shape, [data, self._write_index, self._num_pushes, self._time_lags, self._storage, out]
