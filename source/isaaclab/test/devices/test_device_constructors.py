# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import threading

import pytest
import torch

from isaaclab.devices import HaplyDevice, HaplyDeviceCfg

pytestmark = pytest.mark.integration


@pytest.fixture
def haply() -> HaplyDevice:
    """A HaplyDevice with only the force-feedback state, so no WebSocket connection is attempted."""
    device = HaplyDevice.__new__(HaplyDevice)
    device.limit_force = HaplyDeviceCfg().limit_force
    device.force_lock = threading.Lock()
    device.feedback_force = {"x": 0.0, "y": 0.0, "z": 0.0}
    return device


@pytest.mark.parametrize(
    "position, expected",
    [
        ([0], (1.0, 1.5, -0.5)),  # single force within limits
        ([1], (2.0, -2.0, 1.5)),  # single force clipped to the default +-2 N limit
        ([0, 2], (1.1, 1.7, -0.2)),  # selected forces are summed
        ([1, 2], (2.0, -2.0, 1.8)),  # the sum is clipped, not each force
    ],
)
def test_haply_push_force_sums_selected_forces_and_clips(haply, position, expected):
    """push_force sums the selected forces and clips each axis to the safety limit; reset clears the feedback."""
    forces = torch.tensor([[1.0, 1.5, -0.5], [5.0, -10.0, 1.5], [0.1, 0.2, 0.3]])

    haply.push_force(forces, torch.tensor(position))

    assert (haply.feedback_force["x"], haply.feedback_force["y"], haply.feedback_force["z"]) == pytest.approx(expected)
    haply.reset()
    assert haply.feedback_force == {"x": 0.0, "y": 0.0, "z": 0.0}
