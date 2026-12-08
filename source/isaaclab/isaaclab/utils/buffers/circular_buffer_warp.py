# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import math

import warp as wp

from . import kernels


class CircularBufferWarp:
    """History of the last ``max_len`` samples of batched Warp data, as :class:`~isaaclab.utils.buffers.CircularBuffer`.

    The storage is a ring of ``max_len`` slots per batch for samples of ``sample_shape`` and ``dtype``, allocated at
    construction, and the slot of the newest sample is kept on the device. An append writes one sample into the oldest
    slot, reading a strided sample, such as a channel slice of an image, through its strides; the first one after a
    reset fills every slot of its batch. A reset clears
    the batch's samples: reads write zeros for it until its next append, as they do before the first one. Reads write
    the kept samples into an array the caller owns: :meth:`read` in time order, as
    :attr:`~isaaclab.utils.buffers.CircularBuffer.buffer` holds them, and :meth:`read_stacked` merged along
    ``stack_dim``, as :attr:`~isaaclab.utils.buffers.CircularBuffer.stacked` does.

    Every operation launches Warp kernels and neither allocates nor synchronizes with the host, so a caller may capture
    any of its calls into a CUDA graph, the first one included. A reset selects batches by a boolean mask.
    """

    def __init__(
        self,
        max_len: int,
        batch_size: int,
        device: str,
        sample_shape: tuple[int, ...],
        dtype: type,
        stack_dim: int | None = None,
    ):
        """Initialize the buffer.

        Args:
            max_len: Number of samples kept. The minimum allowed value is 1.
            batch_size: Number of batches.
            device: Device of the buffer.
            sample_shape: Shape of one batch's sample: the appended data's shape without its batch dimension, as the
                producer's output array has it.
            dtype: Warp type of the samples, for example ``wp.float32``.
            stack_dim: Dimension of the appended data, batch included, along which :meth:`read_stacked` merges the
                kept samples, oldest first. For example, ``stack_dim=-1`` on ``(B, H, W, C)`` samples reads
                ``(B, H, W, max_len * C)``. Defaults to None, which reads the samples with :meth:`read`.

        Raises:
            ValueError: If the buffer size is less than one, or ``stack_dim`` is zero.
            IndexError: If ``stack_dim`` is invalid for the sample's number of dimensions.
        """
        if max_len < 1:
            raise ValueError(f"The buffer size should be greater than zero. However, it is set to {max_len}!")
        if stack_dim == 0:
            raise ValueError("stack_dim must not be 0 (cannot stack along the batch dimension).")
        self._max_len = max_len
        self._batch_size = batch_size
        self._device = device
        self._stack_dim = stack_dim
        self._sample_shape = tuple(sample_shape)
        self._itemsize = wp.types.type_size_in_bytes(dtype)
        # position of stack_dim in the sample's shape, 0 without stack_dim
        self._position = 0 if stack_dim is None else _stack_position(stack_dim, len(self._sample_shape) + 1)
        # (batch_size, max_len samples)
        self._storage = wp.zeros((batch_size, max_len * math.prod(self._sample_shape)), dtype=dtype, device=device)
        # slot of the newest sample, shared by every batch: the first append writes slot 0
        self._head = wp.array([-1], dtype=wp.int32, device=device)
        self._num_pushes = wp.zeros(batch_size, dtype=wp.int32, device=device)
        # views of the storage by word type and block shape, built once
        self._views: dict[tuple, wp.array] = {}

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
    def max_length(self) -> int:
        """Number of samples kept."""
        return self._max_len

    @property
    def current_length(self) -> wp.array:
        """Number of samples kept for each batch since its last reset, at most :attr:`max_length`. Shape is
        (batch_size,).

        Callers may read this device array; they must not modify it.
        """
        return self._num_pushes

    """
    Operations.
    """

    def reset(self, batch_mask: wp.array | None = None):
        """Clear the samples of the selected batches: reads write zeros for them until their next append.

        Args:
            batch_mask: Boolean mask of the batches to reset, used as given. Shape is (batch_size,). Defaults to None,
                which resets every batch.
        """
        # without a mask, the kernel resets every batch
        wp.launch(
            kernels.reset_counts, dim=self._batch_size, inputs=[batch_mask, self._num_pushes], device=self._device
        )

    def append(self, data: wp.array):
        """Append a sample.

        Args:
            data: The sample. Shape is (batch_size, ...), contiguous or strided.

        Raises:
            ValueError: If the sample's shape or type is not ``(batch_size, *sample_shape)`` and ``dtype``.
        """
        expected = (self._batch_size, *self._sample_shape)
        if data.shape != expected or data.dtype != self._storage.dtype:
            raise ValueError(
                f"Expected data of shape {expected} and type {self._storage.dtype.__name__}, received {data.shape} and"
                f" {data.dtype.__name__}."
            )
        self._write_sample(data)

    def read(self, out: wp.array):
        """Write the kept samples in time order, oldest first, into ``out``, as
        :attr:`~isaaclab.utils.buffers.CircularBuffer.buffer` holds them.

        Args:
            out: The history. Shape is (batch_size, max_length, ...), of the samples' type, each batch's history
                contiguous. A Warp array has at most four dimensions, so samples of three dimensions are read with
                :meth:`read_stacked` only.

        Raises:
            ValueError: If ``out`` has another shape or type, or a non-contiguous history.
        """
        self._check_output(out, (self._batch_size, self._max_len, *self._sample_shape))
        self._write_ordered(out, time_axis=0)

    def read_stacked(self, out: wp.array):
        """Write the kept samples, oldest first, merged along ``stack_dim`` into ``out``, as
        :attr:`~isaaclab.utils.buffers.CircularBuffer.stacked` holds them.

        Args:
            out: The stacked history: the sample's shape with ``max_length`` times its ``stack_dim`` size, of the
                samples' type, each batch's stack contiguous.

        Raises:
            RuntimeError: If the buffer has no ``stack_dim``.
            ValueError: If ``out`` has another shape or type, or a non-contiguous stack.
        """
        if self._stack_dim is None:
            raise RuntimeError("read_stacked is only available when the buffer was created with stack_dim set.")
        stacked = list(self._sample_shape)
        stacked[self._position] *= self._max_len
        self._check_output(out, (self._batch_size, *stacked))
        self._write_ordered(out, time_axis=self._position)

    """
    Internal helpers.
    """

    def _write_sample(self, data: wp.array):
        """Write a sample into the slot after the newest one, or into every slot of a batch reset since its last
        sample, and count it."""
        elements = math.prod(self._sample_shape)
        if _is_contiguous_after(data, 1):
            # copy each batch's sample in 8- or 4-byte words where its size allows
            data_view, slots = self._word_views(data, elements, (self._batch_size,), data.strides[:1], (self._max_len,))
            kernel = kernels.write_history
        else:
            # read each element through the sample's strides, without copying the sample first
            data_view = _padded_view(data)
            slots = self._storage_view(self._storage.dtype, (self._max_len, elements))
            kernel = kernels.write_history_strided
        inputs = [data_view, self._head, self._num_pushes, slots]
        wp.launch(kernel, dim=(self._batch_size, slots.shape[2]), inputs=inputs, device=self._device)
        count_inputs = [self._num_pushes, self._head, self._max_len, self._max_len]
        wp.launch(kernels.count_sample, dim=self._batch_size, inputs=count_inputs, device=self._device)

    def _word_views(
        self, array: wp.array, block: int, shape: tuple[int, ...], strides: tuple[int, ...], slots: tuple[int, ...]
    ) -> tuple[wp.array, wp.array]:
        """Views of ``array`` and of the storage that copy contiguous blocks of ``block`` elements as words: the widest
        of 8- and 4-byte words that the blocks, ``array``'s address and its byte ``strides`` are whole words of, else
        the samples' type. ``array`` is viewed as (*shape, words) with ``strides``, and the storage as
        (batch, *slots, words)."""
        size = block * self._itemsize
        word = self._storage.dtype
        for candidate in (wp.uint64, wp.uint32):
            width = wp.types.type_size_in_bytes(candidate)
            if size % width == 0 and array.ptr % width == 0 and all(stride % width == 0 for stride in strides):
                word = candidate
                break
        words = size // wp.types.type_size_in_bytes(word)
        return _view(array, word, (*shape, words), strides), self._storage_view(word, (*slots, words))

    def _storage_view(self, dtype: type, shape: tuple[int, ...]) -> wp.array:
        """The storage as (batch, *shape) of ``dtype``, each batch's elements contiguous, built once per type and
        shape. Word copies take it through :meth:`_word_views`; a strided append takes it alone, in the samples'
        type."""
        view = self._views.get((dtype, shape))
        if view is None:
            strides = [wp.types.type_size_in_bytes(dtype)]
            for extent in reversed(shape[1:]):
                strides.insert(0, strides[0] * extent)
            view = _view(self._storage, dtype, (self._batch_size, *shape), (self._storage.strides[0], *strides[:-1]))
            self._views[(dtype, shape)] = view
        return view

    def _check_output(self, out: wp.array, expected: tuple[int, ...]):
        """Check that ``out`` has shape ``expected``, the samples' type, and one contiguous block per batch."""
        if out.shape != expected or out.dtype != self._storage.dtype:
            raise ValueError(
                f"Expected an output of shape {expected} and type {self._storage.dtype.__name__}, received"
                f" {out.shape} and {out.dtype.__name__}."
            )
        if not _is_contiguous_after(out, 1):
            raise ValueError("The output must hold each batch's samples contiguously.")

    def _write_ordered(self, out: wp.array, time_axis: int):
        """Write the samples in time order into ``out``, the time axis before dimension ``time_axis`` of the sample: 0
        for :meth:`read`, the position of ``stack_dim`` for :meth:`read_stacked`.

        A Warp array has at most four dimensions, so one kernel serves both reads by merging the sample's dimensions on
        each side of the time axis: each batch's history is (outer, time, inner), with ``outer`` the product of the
        dimensions before ``time_axis`` and ``inner`` of the rest, contiguous in the storage and in ``out``. For
        example, (H, W, C) samples stacked along C are outer H * W and inner C, and read with :meth:`read` outer 1 and
        inner H * W * C.
        """
        outer = math.prod(self._sample_shape[:time_axis])
        inner = math.prod(self._sample_shape[time_axis:])
        block = inner * self._itemsize
        strides = (out.strides[0], self._max_len * block, block)
        out_view, storage = self._word_views(
            out, inner, (self._batch_size, outer, self._max_len), strides, (self._max_len, outer)
        )
        inputs = [storage, self._head, self._num_pushes, out_view]
        wp.launch(kernels.read_history, dim=out_view.shape, inputs=inputs, device=self._device)


def _stack_position(stack_dim: int, ndim: int) -> int:
    """Index of ``stack_dim`` in the shape of a sample of data with ``ndim`` dimensions, batch included."""
    position = stack_dim + ndim if stack_dim < 0 else stack_dim
    if not 1 <= position < ndim:
        raise IndexError(
            f"stack_dim={stack_dim} resolves to position {position} for data with ndim={ndim}; must be in"
            f" [1, {ndim - 1}] or [-{ndim - 1}, -1]."
        )
    return position - 1


def _is_contiguous_after(array: wp.array, lead: int) -> bool:
    """Whether the dimensions after the first ``lead`` ones form one contiguous block per index of those."""
    stride = wp.types.type_size_in_bytes(array.dtype)
    for size, step in zip(reversed(array.shape[lead:]), reversed(array.strides[lead:])):
        if size != 1 and step != stride:
            return False
        stride *= size
    return True


def _padded_view(array: wp.array) -> wp.array:
    """``array`` viewed with its strides as (batch, three sample dimensions), leading sample dimensions of size one
    added."""
    pad = 4 - array.ndim
    return wp.array(
        ptr=array.ptr,
        dtype=array.dtype,
        shape=(array.shape[0], *(1,) * pad, *array.shape[1:]),
        strides=(array.strides[0], *(0,) * pad, *array.strides[1:]),
        device=array.device,
    )


def _view(array: wp.array, dtype: type, shape: tuple[int, ...], strides: tuple[int, ...]) -> wp.array:
    """A view of ``array``'s memory as ``dtype`` with ``shape``; ``strides`` gives every byte stride but the last
    dimension's, whose elements are contiguous."""
    return wp.array(
        ptr=array.ptr,
        dtype=dtype,
        shape=shape,
        strides=(*strides, wp.types.type_size_in_bytes(dtype)),
        device=array.device,
    )
