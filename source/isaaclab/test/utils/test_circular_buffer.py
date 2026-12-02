# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import pytest
import torch

from isaaclab.utils import CircularBuffer

pytestmark = pytest.mark.unit


@pytest.fixture
def circular_buffer():
    """Create a circular buffer for testing."""
    max_len = 5
    batch_size = 3
    device = "cpu"
    return CircularBuffer(max_len, batch_size, device)


@pytest.mark.parametrize("batch_ids", [[1], slice(1, 2), slice(None)])
def test_reset_subset(circular_buffer, batch_ids):
    """Test resetting a subset of batches in the circular buffer."""
    data1 = torch.ones((circular_buffer.batch_size, 2), device=circular_buffer.device)
    data2 = 2.0 * data1.clone()
    data3 = 3.0 * data1.clone()
    circular_buffer.append(data1)
    circular_buffer.append(data2)
    # reset the buffer
    reset_batch_id = 1
    circular_buffer.reset(batch_ids=batch_ids)
    # check that correct batches are reset
    expected_length = [0, 0, 0] if batch_ids == slice(None) else [2, 0, 2]
    assert circular_buffer.current_length.tolist() == expected_length
    # Append new set of data
    circular_buffer.append(data3)
    # check if the correct number of entries are in each batch
    expected_length = [n + 1 for n in expected_length]
    assert circular_buffer.current_length.tolist() == expected_length
    # check that all entries of the recently reset and appended batch are equal
    for i in range(circular_buffer.max_length):
        torch.testing.assert_close(circular_buffer.buffer[reset_batch_id, 0], circular_buffer.buffer[reset_batch_id, i])


@pytest.mark.pr
def test_buffer_overflow(circular_buffer):
    """Test buffer overflow.

    If the buffer is full, the oldest data should be overwritten.
    """
    # add data in ascending order
    num_pushes = 2 * circular_buffer.max_length + 2
    for count in range(num_pushes):
        data = torch.full((circular_buffer.batch_size, 4), count, device=circular_buffer.device)
        circular_buffer.append(data)

    # check buffer length is correct
    assert circular_buffer.current_length.tolist() == [
        circular_buffer.max_length,
        circular_buffer.max_length,
        circular_buffer.max_length,
    ]

    # retrieve most recent data
    key = torch.tensor([0, 0, 0], device=circular_buffer.device)
    retrieved_data = circular_buffer[key]
    expected_data = torch.full_like(data, num_pushes - 1)

    assert torch.equal(retrieved_data, expected_data)

    # retrieve the oldest data
    key = torch.tensor(
        [circular_buffer.max_length - 1, circular_buffer.max_length - 1, circular_buffer.max_length - 1],
        device=circular_buffer.device,
    )
    retrieved_data = circular_buffer[key]
    expected_data = torch.full_like(data, num_pushes - circular_buffer.max_length)

    assert torch.equal(retrieved_data, expected_data)

    # Requests beyond retained history must not wrap to newer slots or exceed storage bounds.
    key = torch.tensor([circular_buffer.max_length, num_pushes - 1, num_pushes + 100])
    torch.testing.assert_close(circular_buffer[key], expected_data)

    circular_buffer.reset(batch_ids=[1])
    expected_data[1] = 0
    torch.testing.assert_close(circular_buffer[key], expected_data)


def test_invalid_access_raises(circular_buffer):
    """Reading an empty buffer or using a mismatched batch size raises."""
    with pytest.raises(RuntimeError):
        circular_buffer[torch.tensor([0, 0, 0], device=circular_buffer.device)]

    with pytest.raises(RuntimeError, match="append data"):
        _ = circular_buffer.buffer

    data = torch.ones((circular_buffer.batch_size + 1, 2), device=circular_buffer.device)
    with pytest.raises(ValueError):
        circular_buffer.append(data)

    with pytest.raises(ValueError):
        circular_buffer[torch.tensor([0, 0], device=circular_buffer.device)]


def test_key_greater_than_pushes(circular_buffer):
    """Test retrieving data with a key greater than the number of pushes.

    In this case, the oldest data should be returned.
    """
    data1 = torch.tensor([[1, 1], [1, 1], [1, 1]], device=circular_buffer.device)
    data2 = torch.tensor([[2, 2], [2, 2], [2, 2]], device=circular_buffer.device)

    circular_buffer.append(data1)
    circular_buffer.append(data2)

    assert circular_buffer.current_length.tolist() == [2, 2, 2]
    # before wrap-around, the key counts back from the most recent entry
    assert torch.equal(circular_buffer[torch.tensor([0, 0, 0], device=circular_buffer.device)], data2)
    assert torch.equal(circular_buffer[torch.tensor([1, 1, 1], device=circular_buffer.device)], data1)

    retrieved_data = circular_buffer[torch.tensor([5, 5, 5], device=circular_buffer.device)]
    assert torch.equal(retrieved_data, data1)


def test_return_buffer_prop(circular_buffer):
    """Test retrieving the whole buffer for correct size and contents.
    Returning the whole buffer should have the shape [batch_size,max_len,data.shape[1:]]
    """
    data = torch.tensor([[1, 2], [3, 4], [5, 6]], device=circular_buffer.device)
    circular_buffer.append(data)
    expected = data.unsqueeze(1).repeat(1, circular_buffer.max_length, 1)
    torch.testing.assert_close(circular_buffer.buffer, expected)

    num_overflow = 2
    for i in range(circular_buffer.max_length + num_overflow):
        data = torch.tensor([[i]], device=circular_buffer.device).repeat(3, 2)
        circular_buffer.append(data)

    retrieved_buffer = circular_buffer.buffer
    # check shape
    assert retrieved_buffer.shape == torch.Size([circular_buffer.batch_size, circular_buffer.max_length, 2])
    # check that batch is first dimension
    torch.testing.assert_close(retrieved_buffer[0], retrieved_buffer[1])
    # check oldest
    torch.testing.assert_close(
        retrieved_buffer[:, 0], torch.tensor([[num_overflow]], device=circular_buffer.device).repeat(3, 2)
    )
    # check most recent
    torch.testing.assert_close(
        retrieved_buffer[:, -1],
        torch.tensor([[circular_buffer.max_length + num_overflow - 1]], device=circular_buffer.device).repeat(3, 2),
    )
    # check that it is returned oldest first
    for idx in range(circular_buffer.max_length - 1):
        assert torch.all(torch.le(retrieved_buffer[:, idx], retrieved_buffer[:, idx + 1]))


# ---------------------------------------------------------------------------
# Stacked-output mode (stack_dim) tests
# ---------------------------------------------------------------------------


@pytest.mark.pr
def test_reset_subset_zeroes_buffer_storage_default_mode():
    """reset(batch_ids=[i]) must zero the buffer slots for the reset rows (default mode).

    Regression: a prior implementation used ``self._buffer[:, ids].zero_()`` which is
    getitem-then-inplace; advanced indexing with a list/tensor returns a copy, so
    ``.zero_()`` zeroed the temporary and left the original buffer untouched.
    """
    buf = CircularBuffer(max_len=3, batch_size=4, device="cpu")
    buf.append(torch.full((4, 2), 5.0))
    buf.append(torch.full((4, 2), 5.0))
    buf.reset(batch_ids=slice(1, None, 2))
    # Reset rows must read as zero in the buffer; non-reset rows must still hold 5.0.
    torch.testing.assert_close(buf.buffer[[1, 3]], torch.zeros((2, 3, 2)))
    torch.testing.assert_close(buf.buffer[[0, 2]], torch.full((2, 3, 2), 5.0))


def test_reset_subset_zeroes_buffer_storage_stack_dim_mode():
    """reset(batch_ids=[i]) must zero the buffer slots for the reset rows (stack_dim mode).

    Same regression as :func:`test_reset_subset_zeroes_buffer_storage_default_mode` but for
    the stack_dim layout where the batch dim is dim 0 of the internal storage.
    """
    buf = CircularBuffer(max_len=2, batch_size=4, device="cpu", stack_dim=-1)
    buf.append(torch.full((4, 8, 8, 3), 5.0))
    buf.append(torch.full((4, 8, 8, 3), 5.0))
    buf.reset(batch_ids=[1, 3])
    torch.testing.assert_close(buf.buffer[[1, 3]], torch.zeros((2, 2, 8, 8, 3)))
    torch.testing.assert_close(buf.buffer[[0, 2]], torch.full((2, 2, 8, 8, 3), 5.0))


def test_stack_dim_validation():
    """Invalid stack_dim is rejected, and stack/index accessors are exclusive to their mode."""
    # stack_dim=0 (batch dim) is rejected at construction
    with pytest.raises(ValueError, match="stack_dim must not be 0"):
        CircularBuffer(max_len=2, batch_size=4, device="cpu", stack_dim=0)
    # a stack_dim out of range for the data rank raises on first append
    buf = CircularBuffer(max_len=2, batch_size=4, device="cpu", stack_dim=-5)
    with pytest.raises(IndexError, match="stack_dim=-5"):
        buf.append(torch.zeros(4, 8, 8, 3))
    # __getitem__ is not supported in stack_dim mode
    buf = CircularBuffer(max_len=2, batch_size=4, device="cpu", stack_dim=-1)
    buf.append(torch.zeros(4, 8, 8, 3))
    with pytest.raises(NotImplementedError, match="stacked-output mode"):
        _ = buf[torch.zeros(4, dtype=torch.long)]
    # .stacked must raise in default mode (legacy CircularBuffer use)
    buf = CircularBuffer(max_len=2, batch_size=4, device="cpu")
    buf.append(torch.zeros(4, 3))
    with pytest.raises(RuntimeError, match="stack_dim"):
        _ = buf.stacked


def test_stack_dim_warmup_fills_all_slots_with_first_frame():
    """The first append must fill all K slots with the first frame (warmup contract)."""
    B, H, W, C, K = 2, 4, 4, 3, 2
    buf = CircularBuffer(max_len=K, batch_size=B, device="cpu", stack_dim=-1)
    f1 = torch.full((B, H, W, C), 7.0)
    buf.append(f1)
    stacked = buf.stacked
    # Both K slots should be 7.0 after the warmup.
    torch.testing.assert_close(stacked, torch.full((B, H, W, K * C), 7.0))
    # .buffer still honors the legacy (B, K, *frame_shape) contract.
    assert buf.buffer.shape == (B, K, H, W, C)


@pytest.mark.parametrize(
    ("stack_dim", "height", "width"),
    [(-1, 2, 3), (-1, 512, 256), (3, 2, 3), (-3, 4, 5)],
    ids=["staged_shift", "large_frame_shift", "positive_dim", "height_stack"],
)
def test_stack_dim_ring_shift_after_overflow(stack_dim: int, height: int, width: int):
    """After K+1 frames, the oldest frame is evicted and the slots hold frames 1..K in order along stack_dim."""
    B, C, K = 2, 3, 4
    frame_shape = (B, height, width, C)
    buf = CircularBuffer(max_len=K, batch_size=B, device="cpu", stack_dim=stack_dim)
    for value in range(K + 1):
        buf.append(torch.full(frame_shape, float(value)))
    stacked = buf.stacked
    size = frame_shape[stack_dim]
    expected_shape = list(frame_shape)
    expected_shape[stack_dim] = K * size
    assert stacked.shape == tuple(expected_shape)
    for slot in range(K):
        torch.testing.assert_close(stacked.narrow(stack_dim, slot * size, size), torch.full(frame_shape, slot + 1.0))


def test_stack_dim_reset_clears_buffer():
    """reset() should re-trigger warmup behavior on the next append."""
    B, H, W, C, K = 2, 4, 4, 3, 2
    buf = CircularBuffer(max_len=K, batch_size=B, device="cpu", stack_dim=-1)
    buf.append(torch.full((B, H, W, C), 1.0))
    buf.append(torch.full((B, H, W, C), 2.0))
    buf.reset()
    # Next append should be a warmup fill: both K slots equal the new frame.
    buf.append(torch.full((B, H, W, C), 9.0))
    torch.testing.assert_close(buf.stacked, torch.full((B, H, W, K * C), 9.0))
