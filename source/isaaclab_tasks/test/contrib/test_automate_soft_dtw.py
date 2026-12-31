# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import math

import pytest
import torch

from isaaclab_tasks.contrib.automate.soft_dtw_cuda import SoftDTW


def test_soft_dtw_hard_dtw_value() -> None:
    criterion = SoftDTW(use_cuda=False, device="cpu", gamma=0.0)
    x = torch.tensor([[[0.0], [1.0]]])
    y = torch.tensor([[[0.0], [2.0]]])
    torch.testing.assert_close(criterion(x, y), torch.tensor([1.0]))


def test_normalized_soft_dtw_identical_sequences_are_zero() -> None:
    criterion = SoftDTW(use_cuda=True, device="cuda", gamma=0.1, normalize=True)
    x = torch.tensor([[[0.0, 0.0], [1.0, 0.5], [2.0, 1.0]]])
    torch.testing.assert_close(criterion(x, x), torch.zeros(1))


@pytest.mark.parametrize("normalize", [False, True])
def test_soft_dtw_forward_with_lengths_matches_unpadded_calls(normalize: bool) -> None:
    criterion = SoftDTW(use_cuda=False, device="cpu", gamma=0.1, normalize=normalize)
    x = torch.tensor([[[0.0], [0.5]], [[1.0], [0.5]]], requires_grad=True)
    y = torch.tensor([[[0.5], [float("nan")], [float("nan")]], [[0.5], [0.25], [0.0]]])
    expected = torch.cat((criterion(x[:1], y[:1, :1]), criterion(x[1:], y[1:])))
    actual = criterion.forward_with_lengths(x, y, torch.tensor([1, 3]))
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(torch.autograd.grad(actual.sum(), x), torch.autograd.grad(expected.sum(), x))


def test_normalized_soft_dtw_broadcasts_unequal_sequences() -> None:
    criterion = SoftDTW(use_cuda=False, device="cpu", normalize=True)
    x = torch.zeros(1, 1, 1, requires_grad=True)
    y = torch.tensor([[[1.0], [1.0]], [[2.0], [2.0]]], requires_grad=True)

    # X has one alignment with each Y. Each constant two-point Y has three zero-cost self-alignments.
    torch.testing.assert_close(criterion(x, y[:, :1]), torch.tensor([1.0, 4.0]))
    cost = criterion(x, y)
    torch.testing.assert_close(cost, torch.tensor([2.0, 8.0]) + 0.5 * math.log(3))
    cost.sum().backward()
    torch.testing.assert_close(x.grad, torch.full_like(x, -12.0))
    torch.testing.assert_close(y.grad, 2 * y)
