# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
import warp as wp

from ..array import index_fill_
from . import kernels


class CircularBufferWarp:
    """History of the last ``max_len`` samples of batched Warp data, as :class:`~isaaclab.utils.buffers.CircularBuffer`.

    The storage is a ring of ``max_len`` slots per batch, allocated on the first append with the sample's shape and
    type, and the slot of the newest sample is kept on the device. Each batch's sample is contiguous. An append writes
    one sample into the oldest slot; the first one after a reset fills every slot of its batch. A reset clears the
    batch's samples: reads write zeros for it until its next append. Reads write the kept samples into an array the
    caller owns: :meth:`read` in time order, as :attr:`~isaaclab.utils.buffers.CircularBuffer.buffer` holds them, and
    :meth:`read_stacked` merged along ``stack_dim``, as :attr:`~isaaclab.utils.buffers.CircularBuffer.stacked` does.

    Every operation but a reset by ids launches Warp kernels and, after the first append, neither allocates nor
    synchronizes with the host, so a caller may capture its calls into a CUDA graph. A reset by ids runs the Torch
    buffer's index fill on the device.
    """

    def __init__(self, max_len: int, batch_size: int, device: str, stack_dim: int | None = None):
        """Initialize the buffer.

        Args:
            max_len: Number of samples kept. The minimum allowed value is 1.
            batch_size: Number of batches.
            device: Device of the buffer.
            stack_dim: Dimension of the appended data, batch included, along which :meth:`read_stacked` merges the
                kept samples, oldest first. For example, ``stack_dim=-1`` on ``(B, H, W, C)`` samples reads
                ``(B, H, W, max_len * C)``. Defaults to None, which reads the samples with :meth:`read`.

        Raises:
            ValueError: If the buffer size is less than one, or ``stack_dim`` is zero.
        """
        if max_len < 1:
            raise ValueError(f"The buffer size should be greater than zero. However, it is set to {max_len}!")
        if stack_dim == 0:
            raise ValueError("stack_dim must not be 0 (cannot stack along the batch dimension).")
        self._max_len = max_len
        self._batch_size = batch_size
        self._device = device
        self._stack_dim = stack_dim
        # allocated on the first append: (batch_size, max_len samples) of the sample's type
        self._storage: wp.array | None = None
        self._sample_shape: tuple[int, ...] | None = None
        self._itemsize = 0
        # position of stack_dim in the sample's shape, 0 without stack_dim
        self._position = 0
        # slot of the newest sample, shared by every batch: the first append writes slot 0
        self._head = wp.array([-1], dtype=wp.int32, device=device)
        self._num_pushes = wp.zeros(batch_size, dtype=wp.int32, device=device)
        # Torch view of the counts for resets by ids, taken once: each view costs host time
        self._num_pushes_torch = wp.to_torch(self._num_pushes)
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

    def reset(self, batch_ids: Sequence[int] | slice | torch.Tensor | None = None, batch_mask: wp.array | None = None):
        """Clear the samples of the selected batches: reads write zeros for them until their next append.

        Args:
            batch_ids: Batches to reset, as indices, a slice or a boolean Torch tensor, reset with the Torch buffer's
                index fill. Defaults to None, which resets every batch unless ``batch_mask`` is given.
            batch_mask: Boolean mask of the batches to reset, used as given. Shape is (batch_size,). Takes precedence
                over ``batch_ids``. Defaults to None.
        """
        if self._storage is None:
            # nothing appended yet: every batch is clear
            return
        if batch_mask is None and batch_ids is not None:
            index_fill_(self._num_pushes_torch, batch_ids, 0)
            return
        # without a mask, the kernel resets every batch
        wp.launch(
            kernels.reset_counts, dim=self._batch_size, inputs=[batch_mask, self._num_pushes], device=self._device
        )

    def append(self, data: wp.array):
        """Append a sample.

        Args:
            data: The sample. Shape is (batch_size, ...), each batch's sample contiguous.

        Raises:
            ValueError: If the sample has another batch size, another shape or type than the first one, or a batch's
                sample is not contiguous.
            IndexError: On the first call, if ``stack_dim`` is invalid for the sample's number of dimensions.
            RuntimeError: If the first call runs inside a CUDA graph capture, which would record the allocation of the
                storage and clear it on every replay.
        """
        if self._storage is None:
            self._allocate(data)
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
                contiguous.

        Raises:
            RuntimeError: If no sample has been appended yet.
            ValueError: If ``out`` has another shape or type, or a non-contiguous history.
        """
        self._require_storage()
        self._check_output(out, (self._batch_size, self._max_len, *self._sample_shape))
        self._write_ordered(out, 0)

    def read_stacked(self, out: wp.array):
        """Write the kept samples, oldest first, merged along ``stack_dim`` into ``out``, as
        :attr:`~isaaclab.utils.buffers.CircularBuffer.stacked` holds them.

        Args:
            out: The stacked history: the sample's shape with ``max_length`` times its ``stack_dim`` size, of the
                samples' type, each batch's stack contiguous.

        Raises:
            RuntimeError: If the buffer has no ``stack_dim``, or no sample has been appended yet.
            ValueError: If ``out`` has another shape or type, or a non-contiguous stack.
        """
        if self._stack_dim is None:
            raise RuntimeError("read_stacked is only available when the buffer was created with stack_dim set.")
        self._require_storage()
        stacked = list(self._sample_shape)
        stacked[self._position] *= self._max_len
        self._check_output(out, (self._batch_size, *stacked))
        self._write_ordered(out, self._position)

    """
    Internal helpers.
    """

    def _write_sample(self, data: wp.array):
        """Write a sample into the slot after the newest one, or into every slot of a batch reset since its last
        sample, and count it."""
        if not _is_contiguous_after(data, 1):
            raise ValueError("Each batch's sample must be contiguous: copy a strided sample before appending it.")
        # copy the sample in 8- or 4-byte words where its size allows
        size = math.prod(self._sample_shape)
        word = _word_type(data, 1, size)
        words = size * self._itemsize // _size(word)
        data_view = _view(data, word, (self._batch_size, words), data.strides[:1])
        slots = self._storage_view(word, (self._max_len, words))
        inputs = [data_view, self._head, self._num_pushes, slots]
        wp.launch(kernels.write_history, dim=data_view.shape, inputs=inputs, device=self._device)
        self._count_sample()

    def _count_sample(self):
        """Count a written sample and advance the slot of the newest one."""
        inputs = [self._num_pushes, self._head, self._max_len, self._max_len]
        wp.launch(kernels.count_sample, dim=self._batch_size, inputs=inputs, device=self._device)

    def _allocate(self, data: wp.array):
        """Allocate the storage for samples of ``data``'s shape and type."""
        if wp.get_device(self._device).is_capturing:
            raise RuntimeError("The first append allocates the buffer: append once before capturing a CUDA graph.")
        if data.shape[0] != self._batch_size:
            raise ValueError(f"Expected data of shape ({self._batch_size}, ...), received {data.shape}.")
        sample = tuple(data.shape[1:])
        if self._stack_dim is not None:
            self._position = _stack_position(self._stack_dim, len(sample) + 1)
        self._storage = wp.zeros(
            (self._batch_size, self._max_len * math.prod(sample)), dtype=data.dtype, device=self._device
        )
        self._sample_shape = sample
        self._itemsize = wp.types.type_size_in_bytes(data.dtype)

    def _require_storage(self):
        if self._storage is None:
            raise RuntimeError("The buffer is empty. Please append data before retrieving.")

    def _check_output(self, out: wp.array, expected: tuple[int, ...]):
        """Check that ``out`` has shape ``expected``, the samples' type, and one contiguous block per batch."""
        if out.shape != expected or out.dtype != self._storage.dtype:
            raise ValueError(
                f"Expected an output of shape {expected} and type {self._storage.dtype.__name__}, received"
                f" {out.shape} and {out.dtype.__name__}."
            )
        if not _is_contiguous_after(out, 1):
            raise ValueError("The output must hold each batch's samples contiguously.")

    def _storage_view(self, dtype: type, shape: tuple[int, ...]) -> wp.array:
        """The storage as (batch, *shape) of ``dtype``, each batch's elements contiguous, built once per type and
        shape."""
        view = self._views.get((dtype, shape))
        if view is None:
            strides = [_size(dtype)]
            for extent in reversed(shape[1:]):
                strides.insert(0, strides[0] * extent)
            view = _view(self._storage, dtype, (self._batch_size, *shape), (self._storage.strides[0], *strides[:-1]))
            self._views[(dtype, shape)] = view
        return view

    def _write_ordered(self, out: wp.array, split: int):
        """Write the samples in time order into ``out``, each batch's history as (outer, sample, inner): each sample is
        ``outer`` blocks of ``inner`` elements, split at dimension ``split`` of the sample."""
        outer = math.prod(self._sample_shape[:split])
        inner = math.prod(self._sample_shape[split:])
        word = _word_type(out, 1, inner)
        block = inner * self._itemsize
        words = block // _size(word)
        out_view = _view(
            out, word, (self._batch_size, outer, self._max_len, words), (out.strides[0], self._max_len * block, block)
        )
        storage = self._storage_view(word, (self._max_len, outer, words))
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


def _word_type(array: wp.array, lead: int, block: int) -> type:
    """The type that copies blocks of ``block`` elements after the first ``lead`` dimensions of ``array``: the widest of
    8- and 4-byte words that the blocks and every stride before them are whole words of, and the array aligned to,
    else the array's own type."""
    size = block * _size(array.dtype)
    for word in (wp.uint64, wp.uint32):
        width = _size(word)
        if size % width == 0 and array.ptr % width == 0 and all(stride % width == 0 for stride in array.strides[:lead]):
            return word
    return array.dtype


def _size(dtype: type) -> int:
    """Size of ``dtype`` in bytes."""
    return wp.types.type_size_in_bytes(dtype)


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
