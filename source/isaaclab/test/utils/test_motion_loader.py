# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import pytest
import torch

from isaaclab.utils.datasets import resample_motion

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("rate, frames", [(16.08, 1006), (16.079999999, 1005)])
def test_resample_motion_last_transition(rate: float, frames: int) -> None:
    """A clip ending exactly on a target frame includes that pose, without extrapolating shorter clips."""
    motion = {
        "root_quat_w": torch.tensor([0.0, 0.0, 0.0, 1.0]).expand(1251, -1),
        "joint_pos": torch.arange(1251, dtype=torch.float32)[:, None],
    }
    positions = resample_motion(motion, 20, rate)["joint_pos"]
    assert len(positions) == frames
    assert positions[-1, 0].item() == pytest.approx((frames - 1) * 20 / rate)
