# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import importlib.util
from pathlib import Path

import pytest
import torch


def _load_soft_dtw_module():
    module_path = Path(__file__).parents[2] / "isaaclab_tasks" / "contrib" / "automate" / "soft_dtw_cuda.py"
    spec = importlib.util.spec_from_file_location("automate_soft_dtw_under_test", module_path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_soft_dtw_hard_dtw_value():
    soft_dtw = _load_soft_dtw_module()
    criterion = soft_dtw.SoftDTW(use_cuda=False, device="cpu", gamma=0.0)

    x = torch.tensor([[[0.0], [1.0]]])
    y = torch.tensor([[[0.0], [2.0]]])

    assert criterion(x, y) == pytest.approx(torch.tensor([1.0]))


def test_normalized_soft_dtw_identical_sequences_are_zero():
    soft_dtw = _load_soft_dtw_module()
    criterion = soft_dtw.SoftDTW(use_cuda=True, device="cuda", gamma=0.1, normalize=True)

    x = torch.tensor([[[0.0, 0.0], [1.0, 0.5], [2.0, 1.0]]])

    assert criterion(x, x) == pytest.approx(torch.zeros(1), abs=1e-6)


def test_soft_dtw_forward_with_lengths_matches_unpadded_calls():
    soft_dtw = _load_soft_dtw_module()
    criterion = soft_dtw.SoftDTW(use_cuda=False, device="cpu", gamma=0.01)

    torch.manual_seed(11)
    x = torch.randn((3, 3, 2), dtype=torch.float32)
    y = torch.zeros((3, 5, 2), dtype=torch.float32)
    y_lengths = torch.tensor([2, 4, 5], dtype=torch.long)
    for batch_id, y_length in enumerate(y_lengths.tolist()):
        y[batch_id, :y_length] = torch.randn((y_length, 2), dtype=torch.float32)

    with torch.no_grad():
        actual = criterion.forward_with_lengths(x, y, y_lengths)
        expected = torch.cat(
            [criterion(x[i : i + 1], y[i : i + 1, : int(y_lengths[i].item())]) for i in range(x.shape[0])]
        )

    assert torch.allclose(actual, expected, atol=1e-6)


def test_soft_dtw_backward_produces_finite_gradients():
    soft_dtw = _load_soft_dtw_module()
    criterion = soft_dtw.SoftDTW(use_cuda=False, device="cpu", gamma=0.01)

    torch.manual_seed(17)
    x = torch.randn((2, 4, 3), dtype=torch.float32, requires_grad=True)
    y = torch.randn((2, 5, 3), dtype=torch.float32)

    criterion(x, y).sum().backward()

    assert x.grad is not None
    assert torch.isfinite(x.grad).all()


@pytest.mark.parametrize(
    ("x_shape", "y_shape"),
    [
        ((2, 3, 2), (2, 5, 2)),
        ((1, 3, 2), (2, 3, 2)),
    ],
)
def test_normalized_soft_dtw_unequal_sequence_lengths_and_broadcast_batch(
    x_shape: tuple[int, int, int], y_shape: tuple[int, int, int]
) -> None:
    soft_dtw = _load_soft_dtw_module()
    norm_criterion = soft_dtw.SoftDTW(use_cuda=False, device="cpu", gamma=0.1, normalize=True)
    raw_criterion = soft_dtw.SoftDTW(use_cuda=False, device="cpu", gamma=0.1, normalize=False)

    torch.manual_seed(23)
    x_data = torch.randn(x_shape, dtype=torch.float32)
    y_data = torch.randn(y_shape, dtype=torch.float32)

    with torch.no_grad():
        actual_no_grad = norm_criterion(x_data, y_data)
        expected_no_grad = raw_criterion(x_data, y_data) - 0.5 * (
            raw_criterion(x_data, x_data) + raw_criterion(y_data, y_data)
        )
    torch.testing.assert_close(actual_no_grad, expected_no_grad, atol=1e-5, rtol=1e-5)

    x = x_data.clone().requires_grad_(True)
    y = y_data.clone().requires_grad_(True)
    actual = norm_criterion(x, y)
    actual.sum().backward()

    x_ref = x_data.clone().requires_grad_(True)
    y_ref = y_data.clone().requires_grad_(True)
    expected = raw_criterion(x_ref, y_ref) - 0.5 * (raw_criterion(x_ref, x_ref) + raw_criterion(y_ref, y_ref))
    expected.sum().backward()

    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
    assert x.grad is not None and y.grad is not None
    torch.testing.assert_close(x.grad, x_ref.grad, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(y.grad, y_ref.grad, atol=1e-5, rtol=1e-5)
