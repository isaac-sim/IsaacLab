# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import pytest

import isaaclab_assets
from isaaclab_assets import robots
from isaaclab_assets.robots import franka


@pytest.mark.parametrize(
    ("name", "replacement", "stiffness", "damping", "disable_gravity"),
    [
        ("FRANKA_PANDA_LEGACY_CFG", "FRANKA_PANDA_CFG", 80.0, 4.0, False),
        ("FRANKA_PANDA_LEGACY_HIGH_PD_CFG", "FRANKA_PANDA_HIGH_PD_CFG", 400.0, 80.0, True),
    ],
)
def test_franka_legacy_config_remains_available(
    name: str, replacement: str, stiffness: float, damping: float, disable_gravity: bool
) -> None:
    """Deprecated imports retain the original USD and controller settings."""
    with pytest.warns(DeprecationWarning, match=rf"{name}.*{replacement}") as caught:
        cfg = getattr(franka, name)
    assert caught[0].filename == __file__

    for module in (isaaclab_assets, robots):
        with pytest.warns(DeprecationWarning, match=rf"{name}.*{replacement}") as caught:
            exported = getattr(module, name)
        assert caught[0].filename == __file__
        assert exported is cfg

    assert name in dir(franka)
    assert name in franka.__all__
    assert cfg.spawn.usd_path.endswith("/FrankaEmika/Legacy/panda_instanceable.usd")
    assert set(cfg.actuators) == {"panda_shoulder", "panda_forearm", "panda_hand"}
    for actuator in ("panda_shoulder", "panda_forearm"):
        assert cfg.actuators[actuator].stiffness == stiffness
        assert cfg.actuators[actuator].damping == damping
    assert cfg.spawn.rigid_props.disable_gravity is disable_gravity
