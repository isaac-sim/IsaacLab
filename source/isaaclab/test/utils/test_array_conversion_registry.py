# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import numpy as np
import pytest
import torch
import warp as wp

from isaaclab.utils.array import convert_to_torch, index_fill_
from isaaclab.utils.dict import convert_dict_to_backend

pytestmark = pytest.mark.unit


def test_convert_numpy_array_to_warp_backend():
    data = {"values": np.array([1.0, 2.0, 3.0], dtype=np.float32)}

    converted = convert_dict_to_backend(data, backend="warp", array_types=("numpy",))

    assert isinstance(converted["values"], wp.array)
    np.testing.assert_array_equal(converted["values"].numpy(), data["values"])


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
@pytest.mark.parametrize("dim", [0, 1, -1])
@pytest.mark.parametrize("dtype,value", [(torch.float32, 2.5), (torch.int64, -7), (torch.bool, True)])
@pytest.mark.parametrize(
    "indices", [None, slice(None), slice(1, None, 2), slice(0, 0), [], [2, 0, 2, -1], "mask", "scalar"]
)
def test_index_fill(device, dim, dtype, value, indices):
    """Slices and integer selections update only their entries, including strided views, without CUDA sync."""
    if device.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    data = torch.zeros((5, 8, 4), dtype=dtype, device=device).transpose(0, 1)
    expected = data.cpu().clone()
    if indices == "mask":
        indices = torch.arange(data.shape[dim]) % 2 == 0
    elif indices == "scalar":
        indices = torch.tensor(2)
    selection = [slice(None)] * data.ndim
    if indices is not None:
        selection[dim] = indices
    expected[tuple(selection)] = value
    if isinstance(indices, list) and device.startswith("cuda"):
        indices = torch.tensor(indices, dtype=torch.int64 if dtype == torch.int64 else torch.int32, device=device)
    elif isinstance(indices, torch.Tensor):
        indices = indices.to(device)
    previous = torch.cuda.get_sync_debug_mode() if device.startswith("cuda") else None
    if previous is not None:
        torch.cuda.set_sync_debug_mode("error")
    try:
        index_fill_(data, indices, value, dim)
    finally:
        if previous is not None:
            torch.cuda.set_sync_debug_mode(previous)
    torch.testing.assert_close(data.cpu(), expected)


@pytest.mark.kitless
def test_index_fill_rejects_invalid_boolean_mask() -> None:
    """Reject wrong-rank and wrong-length masks without modifying the input."""
    data = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    expected = data.clone()
    for mask in (torch.tensor([True]), torch.tensor([[True, False, True]])):
        with pytest.raises(ValueError, match="Boolean mask"):
            index_fill_(data, mask, -1.0, dim=-1)
        torch.testing.assert_close(data, expected)


@pytest.mark.parametrize(
    "indices",
    [[1.9], torch.tensor(2.0), torch.tensor([1.9]), torch.tensor([1 + 2j])],
)
def test_index_fill_rejects_noninteger_indices(indices):
    """Invalid index dtypes must not truncate indices or modify the destination."""
    data = torch.arange(8).reshape(4, 2)
    original = data.clone()
    with pytest.raises(TypeError, match="Expected integer indices"):
        index_fill_(data, indices, 99)
    torch.testing.assert_close(data, original)


@pytest.mark.parametrize("values", [[16777217, -16777217], (16777217, -16777217)])
def test_convert_to_torch_sequence_preserves_explicit_integer_dtype(values: list[int] | tuple[int, ...]) -> None:
    result = convert_to_torch(values, dtype=torch.int64)
    torch.testing.assert_close(result, torch.tensor(values, dtype=torch.int64))


def test_convert_to_torch_sequence_preserves_explicit_double_precision() -> None:
    values = [1.0 + 2**-40, -1.0 - 2**-40]
    result = convert_to_torch(values, dtype=torch.float64)
    torch.testing.assert_close(result, torch.tensor(values, dtype=torch.float64), atol=0, rtol=0)


def test_convert_to_torch_sequence_keeps_default_dtype() -> None:
    values = [1, 2, 3]
    result = convert_to_torch(values)
    assert result.dtype == torch.get_default_dtype()
    assert result.tolist() == [1.0, 2.0, 3.0]


def test_convert_to_torch_sequence_preserves_narrowing_cast() -> None:
    result = convert_to_torch([128, -129], dtype=torch.int8)
    assert result.dtype == torch.int8
    assert result.tolist() == [-128, 127]
