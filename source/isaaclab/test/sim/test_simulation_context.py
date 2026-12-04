# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from isaaclab.test.utils import launch_test_simulation
from isaaclab.utils import clone, replace

launch_test_simulation()

from unittest.mock import Mock

import numpy as np
import pytest
from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg, XPBDSolverCfg

import isaaclab.sim as sim_utils
from isaaclab.physics import PhysicsEvent
from isaaclab.sim import SimulationCfg, SimulationContext

pytestmark = pytest.mark.integration


@pytest.fixture(autouse=True)
def test_setup_teardown():
    """Setup and teardown for each test."""
    # Setup: Clear any existing simulation context and create a fresh stage
    SimulationContext.clear_instance()
    sim_utils.create_new_stage()

    # Yield for the test
    yield

    SimulationContext.clear_instance()


"""
Basic Configuration Tests
"""


@pytest.mark.parametrize(
    "physics_cfg",
    [NewtonCfg(solver_cfg=MJWarpSolverCfg())],
    ids=["newton"],
)
def test_stop_is_dispatched_for_lazy_class_type(physics_cfg):
    """``PhysicsEvent.STOP`` must be dispatched even when ``class_type`` is declared lazily.

    Configs declare ``class_type`` as a ``"module:Class"`` string, which proxies attribute access
    but is a ``str``. The active-manager identity check in ``PhysicsManager.close`` therefore
    never matched the class, and ``STOP`` never reached any sensor or asset.
    """
    sim = SimulationContext(SimulationCfg(physics=physics_cfg))

    stopped = []

    def on_stop(_):
        stopped.append(True)

    sim.backend_manager.register_callback(on_stop, PhysicsEvent.STOP, name="test_stop")
    SimulationContext.clear_instance()

    assert stopped, "PhysicsEvent.STOP was not dispatched at teardown"


def test_singleton():
    """Construction creates a context; only instance() retrieves the live context."""
    sim = SimulationContext(SimulationCfg(physics=NewtonCfg(solver_cfg=XPBDSolverCfg()), dt=0.01))
    live_device, live_dt = sim.cfg.device, sim.cfg.dt
    other_device = "cpu" if live_device.startswith("cuda") else "cuda:0"
    for args in (
        (),
        (None,),
        (sim.cfg,),
        (clone(sim.cfg),),
        (replace(sim.cfg, dt=2.0 * live_dt),),
        (replace(sim.cfg, device=other_device),),
    ):
        with pytest.raises(RuntimeError, match=r"SimulationContext\.instance\(\)"):
            SimulationContext(*args)
        assert SimulationContext.instance() is sim
        assert sim.cfg.dt == live_dt
        assert sim.cfg.device == sim.device == live_device

    SimulationContext.clear_instance()
    assert SimulationContext.instance() is None
    replacement = SimulationContext(SimulationCfg(physics=NewtonCfg(solver_cfg=XPBDSolverCfg()), dt=2.0 * live_dt))
    assert replacement is not sim
    assert SimulationContext.instance() is replacement
    assert replacement.cfg.dt == 2.0 * live_dt


"""
Property Tests.
"""


def test_carb_setting():
    """Test setting carb settings."""
    sim = SimulationContext()
    # known carb setting
    sim.set_setting("/physics/physxDispatcher", False)
    assert sim.get_setting("/physics/physxDispatcher") is False
    # unknown carb setting
    sim.set_setting("/myExt/test_value", 42)
    assert sim.get_setting("/myExt/test_value") == 42


def test_headless_mode():
    """Test that render mode is headless since we are running in headless mode."""
    sim = SimulationContext()
    # check default render mode (no GUI and no offscreen rendering)
    assert not sim.has_gui and not sim.has_offscreen_render


"""
Timeline Operations Tests.
"""


def test_timeline_pause():
    """Test timeline pause operation."""
    sim = SimulationContext()

    # start the simulation
    sim.play()
    assert sim.is_playing()

    # pause the simulation
    sim.pause()
    assert not sim.is_playing()
    assert not sim.is_stopped()  # paused is different from stopped


"""
Reset and Step Tests
"""


def test_reset(monkeypatch):
    """Test simulation reset, then soft reset, forward, step, and render on the reset simulation."""
    cfg = SimulationCfg(physics=NewtonCfg(solver_cfg=XPBDSolverCfg()), dt=0.01)
    sim = SimulationContext(cfg)

    # create a simple cube to test with
    cube_cfg = sim_utils.CuboidCfg(size=(0.1, 0.1, 0.1))
    cube_cfg.func("/World/Cube", cube_cfg)

    # reset the simulation
    sim.reset()

    # check that simulation is playing after reset
    assert sim.is_playing()

    # soft reset keeps the simulation playing
    sim.reset(soft=True)
    assert sim.is_playing()

    # forward delegates to the physics backend exactly once
    physics_forward = Mock(wraps=sim.backend_manager.forward)
    monkeypatch.setattr(sim.backend_manager, "forward", physics_forward)
    sim.forward()
    physics_forward.assert_called_once()

    # enable continuous rendering so step(render=True) renders; step(render=False) must not
    sim.set_setting("/isaaclab/render/rtx_sensors", True)
    render = Mock(wraps=sim.render)
    monkeypatch.setattr(sim, "render", render)
    sim.step(render=False)
    render.assert_not_called()
    sim.step(render=True)
    render.assert_called_once()


"""
Stage Operations Tests
"""


def test_clear_stage():
    """Test clearing the stage."""
    sim = SimulationContext()

    # create some objects
    cube_cfg1 = sim_utils.CuboidCfg(size=(0.1, 0.1, 0.1))
    cube_cfg1.func("/World/Cube1", cube_cfg1)
    cube_cfg2 = sim_utils.CuboidCfg(size=(0.1, 0.1, 0.1))
    cube_cfg2.func("/World/Cube2", cube_cfg2)

    # verify objects exist
    assert sim.stage.GetPrimAtPath("/World/Cube1").IsValid()
    assert sim.stage.GetPrimAtPath("/World/Cube2").IsValid()

    # clear the stage
    sim.clear_stage()

    # verify objects are removed but World and Physics remain
    assert not sim.stage.GetPrimAtPath("/World/Cube1").IsValid()
    assert not sim.stage.GetPrimAtPath("/World/Cube2").IsValid()
    assert sim.stage.GetPrimAtPath("/World").IsValid()
    assert sim.stage.GetPrimAtPath(sim.cfg.physics_prim_path).IsValid()  # type: ignore[union-attr]


"""
Physics Configuration Tests
"""


def test_zero_gravity():
    """Test that zero gravity (no direction or magnitude) can be set; ``test_init`` covers a non-zero vector."""
    from pxr import UsdPhysics

    cfg = SimulationCfg(physics=NewtonCfg(solver_cfg=XPBDSolverCfg()), gravity=(0.0, 0.0, 0.0))
    sim = SimulationContext(cfg)

    # obtain physics scene from USD
    physics_scene_prim = sim.stage.GetPrimAtPath(cfg.physics_prim_path)
    physics_scene = UsdPhysics.Scene(physics_scene_prim)

    gravity_dir, gravity_mag = (
        physics_scene.GetGravityDirectionAttr().Get(),
        physics_scene.GetGravityMagnitudeAttr().Get(),
    )
    actual_gravity = np.array(gravity_dir) * gravity_mag
    np.testing.assert_almost_equal(actual_gravity, cfg.gravity, decimal=6)


"""
Callback Tests.
"""


"""
Isaac Events Callback Tests.
"""


"""
Exception Handling in Callbacks Tests.
"""


# ------------------------------------------------------------------
# render callbacks
# ------------------------------------------------------------------


def test_render_callback_is_invoked_on_render():
    """Callback registered via add_render_callback fires on every render() call."""
    from unittest.mock import MagicMock

    cfg = SimulationCfg(physics=NewtonCfg(solver_cfg=XPBDSolverCfg()), dt=0.01)
    sim = SimulationContext(cfg)
    sim.reset()

    cb = MagicMock()
    sim.add_render_callback("test_cb", cb)

    sim.render()
    sim.render()

    assert cb.call_count == 2
    cb.assert_called_with(None)

    SimulationContext.clear_instance()


def test_render_callback_ordering():
    """Callbacks fire in ascending order value; lower order fires first."""

    cfg = SimulationCfg(physics=NewtonCfg(solver_cfg=XPBDSolverCfg()), dt=0.01)
    sim = SimulationContext(cfg)
    sim.reset()

    call_log: list[str] = []
    sim.add_render_callback("second", lambda _: call_log.append("second"), order=10)
    sim.add_render_callback("first", lambda _: call_log.append("first"), order=0)
    sim.add_render_callback("third", lambda _: call_log.append("third"), order=20)

    sim.render()

    assert call_log == ["first", "second", "third"]

    SimulationContext.clear_instance()


def test_render_callback_replace_on_same_name():
    """Re-registering with the same name silently replaces the old callback."""
    from unittest.mock import MagicMock

    cfg = SimulationCfg(physics=NewtonCfg(solver_cfg=XPBDSolverCfg()), dt=0.01)
    sim = SimulationContext(cfg)
    sim.reset()

    old_cb = MagicMock()
    new_cb = MagicMock()
    sim.add_render_callback("cb", old_cb)
    sim.add_render_callback("cb", new_cb)

    sim.render()

    old_cb.assert_not_called()
    new_cb.assert_called_once_with(None)

    SimulationContext.clear_instance()


def test_remove_render_callback_stops_invocation():
    """remove_render_callback prevents a registered callback from firing."""
    from unittest.mock import MagicMock

    cfg = SimulationCfg(physics=NewtonCfg(solver_cfg=XPBDSolverCfg()), dt=0.01)
    sim = SimulationContext(cfg)
    sim.reset()

    cb = MagicMock()
    sim.add_render_callback("cb", cb)
    sim.remove_render_callback("cb")
    # removing an unknown name is a no-op
    sim.remove_render_callback("nonexistent")

    sim.render()

    cb.assert_not_called()

    SimulationContext.clear_instance()


def test_reset_callback_registered_before_construction_fires_on_reset():
    """A class-level reset callback receives each context it resets until it is removed."""
    from unittest.mock import MagicMock

    cb = MagicMock()
    SimulationContext.add_reset_callback("test_cb", cb)
    try:
        sim = SimulationContext(SimulationCfg(physics=NewtonCfg(solver_cfg=XPBDSolverCfg()), dt=0.01))
        sim.reset()
        cb.assert_called_once_with(sim)
    finally:
        SimulationContext.remove_reset_callback("test_cb")

    sim.reset()
    cb.assert_called_once()
    SimulationContext.remove_reset_callback("nonexistent")  # must not raise

    SimulationContext.clear_instance()
