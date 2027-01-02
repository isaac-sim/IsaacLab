# Copyright (c) 2022-2027, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

# MIT License
#
# Copyright (c) 2020 Mehran Maghoumi
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
# ----------------------------------------------------------------------------------------------------------------------

import torch


class SoftDTW(torch.nn.Module):
    """Soft Dynamic Time Warping implemented with Torch tensor operations.

    The ``use_cuda`` and ``device`` arguments are kept for compatibility with the
    previous AutoMate SoftDTW helper. The implementation runs on the device of the
    input tensors and does not require Numba.
    """

    def __init__(self, use_cuda, device, gamma=1.0, normalize=False, bandwidth=None, dist_func=None):
        """Initializes a new instance using the supplied parameters.

        Args:
            use_cuda: Preserved for API compatibility. Inputs already determine the execution device.
            device: Preserved for API compatibility. Inputs already determine the execution device.
            gamma: The SoftDTW gamma parameter. Set to 0 for original DTW without smoothing.
            normalize: Whether to perform normalization. Default is False.
            bandwidth: Sakoe-Chiba bandwidth for pruning. Default is None, which disables pruning.
            dist_func: The point-wise distance function to use. Default is squared Euclidean distance.
        """
        super().__init__()
        self.normalize = normalize
        self.gamma = float(gamma)
        self.bandwidth = 0 if bandwidth is None else float(bandwidth)
        self.use_cuda = use_cuda
        self.device = device
        self.dist_func = self._euclidean_dist_func if dist_func is None else dist_func

    @staticmethod
    def _euclidean_dist_func(x, y):
        """Squared distance between every pair of timesteps."""
        return (x.unsqueeze(2) - y.unsqueeze(1)).square().sum(-1)

    def _cost(self, X, Y, x_lengths=None, y_lengths=None):
        """Evaluate each anti-diagonal in parallel. A prefix cost depends only on earlier cells."""
        distances = self.dist_func(X, Y)
        batch_size, m, n = distances.shape
        costs = distances.new_full((batch_size, m + 1, n + 1), float("inf"))
        costs[:, 0, 0] = 0
        rows = torch.arange(m + 1, device=distances.device)
        band = int(self.bandwidth) if self.bandwidth > 0 else max(m, n)
        for diagonal in range(2, m + n + 1):
            # On i + j = diagonal, the bandwidth limits |2*i - diagonal|.
            start = max(1, diagonal - n, (diagonal - band + 1) // 2)
            end = min(m, diagonal - 1, (diagonal + band) // 2)
            if start > end:
                continue
            i = rows[start : end + 1]
            j = diagonal - i
            prev_i, prev_j = i - 1, j - 1
            corner, above, left = costs[:, prev_i, prev_j], costs[:, prev_i, j], costs[:, i, prev_j]
            if self.gamma == 0:
                minimum = torch.minimum(torch.minimum(corner, above), left)
            else:
                previous = torch.stack((corner, above, left))
                minimum = -self.gamma * torch.logsumexp(-previous / self.gamma, dim=0)
            costs[:, i, j] = distances[:, prev_i, prev_j] + minimum

        if y_lengths is None:
            return costs[:, m, n]
        batch = torch.arange(batch_size, device=distances.device)
        return costs[batch, m if x_lengths is None else x_lengths, y_lengths]

    def forward(self, X, Y):
        """Compute SoftDTW, batching the three normalization terms when their shapes agree."""
        if self.normalize and X.shape[:2] == Y.shape[:2]:
            xy, xx, yy = self._cost(torch.cat((X, X, Y)), torch.cat((Y, X, Y))).chunk(3)
            return xy - 0.5 * (xx + yy)
        return self.forward_with_lengths(X, Y)

    def forward_with_lengths(self, X, Y, y_lengths=None):
        """Compute SoftDTW over each valid prefix of Y, or the full sequence if lengths are omitted."""
        if y_lengths is not None:
            y_lengths = y_lengths.to(device=Y.device, dtype=torch.long)
            if torch.any((y_lengths < 1) | (y_lengths > Y.shape[1])):
                raise ValueError("y_lengths entries must be in [1, len_y]")
            # Non-finite padding must not enter the backward pass even with zero upstream gradient.
            if X.requires_grad or Y.requires_grad:
                padding = torch.arange(Y.shape[1], device=Y.device) >= y_lengths[:, None]
                Y = Y.masked_fill(padding.unsqueeze(-1), 0)

        xy = self._cost(X, Y, y_lengths=y_lengths)
        if not self.normalize:
            return xy
        return xy - 0.5 * (self._cost(X, X) + self._cost(Y, Y, y_lengths, y_lengths))
