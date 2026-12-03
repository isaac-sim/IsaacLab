# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import pytest
import torch

from isaaclab.utils.interpolation import LinearInterpolation

pytestmark = [pytest.mark.unit, pytest.mark.kitless]


def test_compute_interpolates_and_holds_boundaries() -> None:
    """Interior queries interpolate; out-of-range and infinite queries hold the boundary with zero gradient."""
    interpolation = LinearInterpolation(torch.tensor([0.0, 1.0, 3.0]), torch.tensor([1.0, 3.0, 11.0]), "cpu")
    q = torch.tensor([[-float("inf"), -2.0, 0.5], [2.0, 4.0, float("inf")]], requires_grad=True)
    result = interpolation.compute(q)
    torch.testing.assert_close(result, torch.tensor([[1.0, 1.0, 2.0], [7.0, 11.0, 11.0]]))
    (grad,) = torch.autograd.grad(result.sum(), q)
    torch.testing.assert_close(grad, torch.tensor([[0.0, 0.0, 2.0], [4.0, 0.0, 0.0]]))


def test_samples_are_copied_from_noncontiguous_inputs() -> None:
    """Non-contiguous sample tensors are accepted and later edits to them do not change the interpolation."""
    x = torch.arange(6.0).reshape(2, 3).T.contiguous().T  # values 0..5 in a transposed memory layout
    y = 2 * x + 1
    assert not x.is_contiguous() and not y.is_contiguous()
    interpolation = LinearInterpolation(x, y, "cpu")
    x.fill_(100.0)
    y.fill_(200.0)
    torch.testing.assert_close(interpolation.compute(torch.tensor([-1.0, 2.5, 6.0])), torch.tensor([1.0, 6.0, 11.0]))
