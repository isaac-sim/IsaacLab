# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Unit tests for when a manager-based environment lets physics handle its actions."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from isaaclab.envs.manager_based_env import ManagerBasedEnv
from isaaclab.physics.physics_manager import PhysicsManager

pytestmark = pytest.mark.unit


def _env(*, decimation=2, render_interval=2, records_physics_steps=False, sensor=None):
    """A backend with native actuators can decimate even without handling actions."""
    manager = Mock(spec=PhysicsManager)
    manager.handle_actions.return_value = False
    manager.handles_decimation.return_value = True
    return SimpleNamespace(
        cfg=SimpleNamespace(sim=SimpleNamespace(render_interval=render_interval), decimation=decimation),
        sim=SimpleNamespace(backend_manager=manager),
        action_manager=object(),
        recorder_manager=SimpleNamespace(records_physics_steps=records_physics_steps),
        scene=SimpleNamespace(
            sensors={} if sensor is None else {"sensor": SimpleNamespace(cfg=SimpleNamespace(**sensor))},
        ),
    )


@pytest.mark.parametrize(
    ("env", "can_decimate"),
    [
        pytest.param(_env(render_interval=1), False, id="renders-every-physics-step"),
        pytest.param(_env(records_physics_steps=True), False, id="records-every-physics-step"),
        pytest.param(_env(), True, id="no-sensors"),
        pytest.param(_env(sensor={"update_period": 0.02}), False, id="sensor-due-after-reset"),
        pytest.param(_env(sensor={"update_period": 0.0}), False, id="sensor-every-physics-step"),
        pytest.param(_env(decimation=1, sensor={"update_period": 0.0}), True, id="no-intermediate-steps"),
        pytest.param(_env(sensor={"update_period": 0.0, "render_on_demand": True}), True, id="on-demand-camera"),
    ],
)
def test_native_actuators_preserve_intermediate_scene_updates(env, can_decimate):
    """Configure the backend and the environment loop for the same number of steps per call."""
    ManagerBasedEnv._handle_physics_actions(env)

    manager = env.sim.backend_manager
    manager.set_decimation.assert_called_once_with(env.cfg.decimation if can_decimate else 1)
    assert manager.handle_actions.called is can_decimate
    assert not env._physics_handles_actions
    assert env._physics_handles_decimation is can_decimate
