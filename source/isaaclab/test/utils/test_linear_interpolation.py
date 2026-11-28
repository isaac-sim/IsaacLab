# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import pytest
import torch

from isaaclab.utils.interpolation import LinearInterpolation

pytestmark = [pytest.mark.unit, pytest.mark.kitless]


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
