# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import pytest
import torch

from isaaclab.utils.datasets import resample_motion

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    ("frames", "source_fps", "target_fps", "expected_frames", "last_pose"),
    [
        (124, 30, 60, 247, 123),
        (247, 60, 30, 124, 246),
        (125, 30, 60, 249, 124),
        (248, 60, 30, 124, 246),
        (23, 29.97, 59.94, 45, 22),
        (24, 59.94, 29.97, 12, 22),
        (1251, 20, 16.08, 1006, 1250),
        (1251, 20, 16.079999999, 1005, 1248.756219),
    ],
)
def test_resample_motion_endpoint(
    frames: int, source_fps: float, target_fps: float, expected_frames: int, last_pose: float
) -> None:
    """Include the final pose only when it lies on the target sampling grid."""
    motion = {
        "root_quat_w": torch.tensor([0.0, 0.0, 0.0, 1.0]).expand(frames, -1),
        "joint_pos": torch.arange(frames, dtype=torch.float32)[:, None],
    }

    positions = resample_motion(motion, source_fps, target_fps)["joint_pos"]

    assert len(positions) == expected_frames
    assert positions[-1, 0].item() == pytest.approx(last_pose)
