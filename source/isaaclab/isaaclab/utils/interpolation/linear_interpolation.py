# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import torch


class LinearInterpolation:
    """Linearly interpolates a sampled scalar function for arbitrary query points.

    This class implements a linear interpolation for a scalar function. The function maps from real values, x, to
    real values, y. It expects a set of samples from the function's domain, x, and the corresponding values, y.
    The class allows querying the function's values at any arbitrary point.

    The interpolation is done by finding the two closest points in x to the query point and then linearly
    interpolating between the corresponding y values. For the query points that are outside the input points,
    the class does a zero-order-hold extrapolation based on the boundary values. This means that the class
    returns the value of the closest point in x.
    """

    def __init__(self, x: torch.Tensor, y: torch.Tensor, device: str):
        """Initializes the linear interpolation.

        The scalar function maps from real values, x, to real values, y. The input to the class is a set of samples
        from the function's domain, x, and the corresponding values, y.

        Note:
            The input tensor x should be sorted in ascending order.

        Args:
            x: An vector of samples from the function's domain. The values should be sorted in ascending order.
                Shape is (num_samples,)
            y: The function's values associated to the input x. Shape is (num_samples,)
            device: The device used for processing.

        Raises:
            ValueError: If the input tensors are empty or have different sizes.
            ValueError: If the input tensor x is not sorted in ascending order.
        """
        # make sure that input tensors are 1D of size (num_samples,)
        self._x = x.to(device=device).clone(memory_format=torch.contiguous_format).view(-1)
        self._y = y.to(device=device).clone(memory_format=torch.contiguous_format).view(-1)

        # make sure sizes are correct
        if self._x.numel() == 0:
            raise ValueError("Input tensor x is empty!")
        if self._x.numel() != self._y.numel():
            raise ValueError(f"Input tensors x and y have different sizes: {self._x.numel()} != {self._y.numel()}")
        # make sure that x is sorted
        if torch.any(self._x[1:] < self._x[:-1]):
            raise ValueError("Input tensor x is not sorted in ascending order!")

    def compute(self, q: torch.Tensor) -> torch.Tensor:
        """Calculates a linearly interpolated values for the query points.

        Args:
           q: The query points. It can have any arbitrary shape.

        Returns:
            The interpolated values at query points. It has the same shape as the input tensor.
        """
        # serialize q; reshape also supports non-contiguous query tensors
        q_1d = q.reshape(-1)
        # index of the first sample with x >= q; queries outside the samples clamp to a boundary sample
        index = torch.searchsorted(self._x, q_1d)
        lower = (index - 1).clamp(min=0)
        upper = index.clamp(max=self._x.numel() - 1)

        # weight (q - x_lb) / (x_ub - x_lb), masked before dividing so extrapolated queries have finite gradients
        x_lower, x_upper = self._x[lower], self._x[upper]
        extrapolated = lower == upper
        weight = (q_1d - x_lower).masked_fill(extrapolated, 0) / (x_upper - x_lower).masked_fill(extrapolated, 1)
        fq = self._y[lower] + weight * (self._y[upper] - self._y[lower])

        # deserialize fq
        fq = fq.reshape(q.shape)
        return fq
