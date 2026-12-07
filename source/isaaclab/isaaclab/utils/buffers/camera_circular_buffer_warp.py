# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import math

import warp as wp

from . import kernels
from .circular_buffer_warp import CircularBufferWarp, _is_contiguous_after, _view


class CameraCircularBufferWarp(CircularBufferWarp):
    """A :class:`CircularBufferWarp` that also appends a camera's color view without a copy.

    A camera keeps its color image as RGBA pixels, so its RGB view, channels first, is a one-byte sample whose channels
    interleave in 4-byte pixels. This buffer appends such a sample, with up to four channels and a multiple of four
    pixels, by reading four pixels per thread and storing one plane per channel: the layout of the contiguous sample,
    which every read takes as it is. Any other sample is appended as :class:`CircularBufferWarp` appends it.
    """

    def accepts(self, data: wp.array) -> bool:
        """Whether :meth:`append` takes ``data`` as it is: each batch's sample contiguous, or a one-byte channels-first
        sample whose channels interleave in 4-byte pixels.

        Args:
            data: The sample. Shape is (batch_size, ...).
        """
        return _is_contiguous_after(data, 1) or _interleaves_pixels(data)

    def _write_sample(self, data: wp.array):
        """Write a sample, stored as channel planes when its channels interleave in pixels, and count it."""
        if _is_contiguous_after(data, 1) or not _interleaves_pixels(data):
            super()._write_sample(data)
            return
        pixels = _view(data, wp.uint32, (self._batch_size, math.prod(data.shape[2:])), data.strides[:1])
        slots = self._storage_view(wp.uint32, (self._max_len, math.prod(self._sample_shape) // 4))
        inputs = [pixels, self._head, self._num_pushes, slots, data.shape[1]]
        dim = (self._batch_size, pixels.shape[1] // 4)
        wp.launch(kernels.write_history_planes, dim=dim, inputs=inputs, device=self._device)
        self._count_sample()


def _interleaves_pixels(data: wp.array) -> bool:
    """Whether ``data`` is a one-byte channels-first sample whose up to four channels interleave in aligned 4-byte
    pixels, a multiple of four per batch, as a camera's RGBA buffer viewed channels first holds them."""
    if wp.types.type_size_in_bytes(data.dtype) != 1 or data.ndim < 3 or data.shape[1] > 4:
        return False
    if data.strides[1] != 1 or data.ptr % 4 or data.strides[0] % 4 or math.prod(data.shape[2:]) % 4:
        return False
    stride = 4
    for size, step in zip(reversed(data.shape[2:]), reversed(data.strides[2:])):
        if size != 1 and step != stride:
            return False
        stride *= size
    return True
