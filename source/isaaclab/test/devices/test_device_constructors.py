# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import pytest
import torch

from isaaclab.devices import HaplyDevice, HaplyDeviceCfg
from isaaclab.devices.haply import se3_haply

pytestmark = pytest.mark.integration


def test_haply_connection_timeout(mocker) -> None:
    """Both devices must connect before the deadline."""
    mocker.patch.object(se3_haply, "WEBSOCKETS_AVAILABLE", True)
    mocker.patch.object(HaplyDevice, "_start_websocket_thread")
    clock = mocker.patch.object(se3_haply, "time")
    clock.time.side_effect = [0.0, 6.0]

    with pytest.raises(RuntimeError, match="Failed to connect both Inverse3 and VerseGrip devices"):
        HaplyDevice(HaplyDeviceCfg())


def test_haply_constructors(mocker) -> None:
    """Start at identity until the first orientation arrives and bound the total feedback force."""
    mocker.patch.object(se3_haply, "WEBSOCKETS_AVAILABLE", True)

    def connect(device: HaplyDevice) -> None:
        device.cached_data.update(inverse3_connected=True, versegrip_connected=True)
        device.connected = True

    mocker.patch.object(HaplyDevice, "_start_websocket_thread", connect)
    haply = HaplyDevice(HaplyDeviceCfg(limit_force=2.0))
    torch.testing.assert_close(haply.advance(), torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]))

    haply.push_force(torch.tensor([[5.0, -10.0, 1.5]]), position=torch.tensor([0]))
    assert haply.feedback_force == {"x": 2.0, "y": -2.0, "z": 1.5}

    forces = torch.tensor([[1.0, -1.9, 1.8], [0.5, 0.8, -0.3], [0.1, -0.2, 0.3]])
    haply.push_force(forces, position=torch.tensor([1]))
    assert haply.feedback_force == pytest.approx({"x": 0.5, "y": 0.8, "z": -0.3})

    haply.push_force(forces, position=torch.tensor([0, 2]))
    assert haply.feedback_force == pytest.approx({"x": 1.1, "y": -2.0, "z": 2.0})

    haply.reset()
    assert haply.feedback_force == {"x": 0.0, "y": 0.0, "z": 0.0}
