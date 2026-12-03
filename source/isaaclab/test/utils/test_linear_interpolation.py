# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import pytest
import torch

from isaaclab.utils.interpolation import LinearInterpolation

pytestmark = [pytest.mark.unit, pytest.mark.kitless]


def test_interpolation_boundary_gradients() -> None:
    """Constant extrapolation should have zero, finite query gradients."""
    x = torch.tensor([0.0, 1.0, 3.0])
    y = torch.tensor([1.0, 3.0, 11.0])
    interpolator = LinearInterpolation(x, y, device="cpu")
    q = torch.tensor([[-2.0, 0.5], [2.0, 4.0]], requires_grad=True)
    result = interpolator.compute(q)
    torch.testing.assert_close(result, torch.tensor([[1.0, 2.0], [7.0, 11.0]]))
    (grad,) = torch.autograd.grad(result.sum(), q)
    torch.testing.assert_close(grad, torch.tensor([[0.0, 2.0], [4.0, 0.0]]))


def test_single_sample_interpolation_gradients() -> None:
    """A one-sample curve is constant over the entire domain."""
    interpolator = LinearInterpolation(torch.tensor([1.0]), torch.tensor([5.0]), device="cpu")
    q = torch.tensor([0.0, 1.0, 2.0], requires_grad=True)
    result = interpolator.compute(q)
    torch.testing.assert_close(result, torch.full_like(q, 5.0))
    (grad,) = torch.autograd.grad(result.sum(), q)
    torch.testing.assert_close(grad, torch.zeros_like(q))


@pytest.mark.parametrize("noncontiguous_x, noncontiguous_y", [(True, False), (False, True)])
def test_noncontiguous_samples(noncontiguous_x: bool, noncontiguous_y: bool) -> None:
    x = torch.arange(6, dtype=torch.float32).reshape(3, 2)
    y = 2 * x + 1
    if noncontiguous_x:
        x = x.T.contiguous().T
    if noncontiguous_y:
        y = y.T.contiguous().T
    interpolation = LinearInterpolation(x, y, "cpu")
    # The interpolator owns a copy of its samples.
    x.fill_(100.0)
    y.fill_(200.0)
    q = torch.tensor([-1.0, 0.0, 0.5, 2.5, 5.0, 6.0])
    expected = torch.tensor([1.0, 1.0, 2.0, 6.0, 11.0, 11.0])
    torch.testing.assert_close(interpolation.compute(q), expected)
