# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import functools
import warnings
from unittest.mock import Mock

import numpy as np
import pytest
import warp as wp
from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg

import isaaclab.sim as sim_utils
from isaaclab.physics import PhysicsEvent
from isaaclab.sim import SimulationCfg as _SimulationCfg
from isaaclab.sim import SimulationContext
from isaaclab.test.utils import test_devices

pytest.importorskip("ovphysx")
from isaaclab_ov.physics import OvPhysxCfg, OvPhysxManager  # noqa: E402

SimulationCfg = functools.partial(_SimulationCfg, physics=OvPhysxCfg())

pytestmark = [pytest.mark.integration, pytest.mark.ov]


@pytest.fixture(autouse=True)
def test_setup_teardown(monkeypatch):
    """Setup and teardown for each test."""
    monkeypatch.setattr("isaaclab.sim.simulation_context.SimulationCfg", SimulationCfg)
    # Setup: Clear any existing simulation context and create a fresh stage
    SimulationContext.clear_instance()
    sim_utils.create_new_stage()

    # Yield for the test
    yield

    SimulationContext.clear_instance()


"""
Basic Configuration Tests
"""


@pytest.mark.isaacsim_ci
@pytest.mark.parametrize("device", test_devices())
def test_init(device, monkeypatch):
    """Test the simulation context initialization."""
    original_initialize = OvPhysxManager.initialize

    def initialize(self, sim_context):
        assert wp.get_device() == wp.get_device(device)
        return original_initialize(self, sim_context)

    monkeypatch.setattr(OvPhysxManager, "initialize", initialize)
    cfg = SimulationCfg(
        device=device,
        dt=0.005,
        physics_prim_path="/Physics/PhysX",
        gravity=(0.0, -0.5, -0.5),
        render_interval=5,
    )
    # sim = SimulationContext(cfg)
    # TODO: Figure out why keyword argument doesn't work.
    # note: added a fix in Isaac Sim 2023.1 for this.
    sim = SimulationContext(cfg=cfg)

    # verify stage is valid
    assert sim.stage is not None
    # verify device property
    assert sim.device == device
    # verify no RTX sensors are available
    assert not sim.get_setting("/isaaclab/render/rtx_sensors")

    # obtain physics scene from USD (string-based schema: physxScene:*)
    from pxr import UsdPhysics

    physics_scene_prim = sim.stage.GetPrimAtPath("/Physics/PhysX")
    assert physics_scene_prim.IsValid()
    physics_scene = UsdPhysics.Scene(physics_scene_prim)
    assert sim.get_physics_dt() == cfg.dt

    # check valid paths
    assert sim.stage.GetPrimAtPath("/Physics/PhysX").IsValid()
    # check valid gravity
    gravity_dir, gravity_mag = (
        physics_scene.GetGravityDirectionAttr().Get(),
        physics_scene.GetGravityMagnitudeAttr().Get(),
    )
    gravity = np.array(gravity_dir) * gravity_mag
    np.testing.assert_almost_equal(gravity, cfg.gravity)


@pytest.mark.isaacsim_ci
@pytest.mark.parametrize(
    "physics_cfg",
    [OvPhysxCfg(), NewtonCfg(solver_cfg=MJWarpSolverCfg())],
    ids=["ovphysx", "newton"],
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


"""
Property Tests.
"""


@pytest.mark.isaacsim_ci
def test_carb_setting():
    """Test setting carb settings."""
    sim = SimulationContext()
    # known carb setting
    sim.set_setting("/physics/physxDispatcher", False)
    assert sim.get_setting("/physics/physxDispatcher") is False
    # unknown carb setting
    sim.set_setting("/myExt/test_value", 42)
    assert sim.get_setting("/myExt/test_value") == 42


@pytest.mark.isaacsim_ci
def test_headless_mode():
    """Test that render mode is headless since we are running in headless mode."""
    sim = SimulationContext()
    # check default render mode (no GUI and no offscreen rendering)
    assert not sim.has_gui and not sim.has_offscreen_render


"""
Timeline Operations Tests.
"""


@pytest.mark.isaacsim_ci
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


@pytest.mark.isaacsim_ci
def test_reset(monkeypatch):
    """Test simulation reset, then soft reset, forward, step, and render on the reset simulation."""
    cfg = SimulationCfg(dt=0.01)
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

    sim.set_setting("/isaaclab/render/rtx_sensors", True)
    visualize_step = Mock(wraps=sim.step_visualization)
    monkeypatch.setattr(sim, "step_visualization", visualize_step)
    with warnings.catch_warnings():
        warnings.filterwarnings("error", category=DeprecationWarning, message=".*render.*visualize.*")
        sim.step(visualize=False)
        visualize_step.assert_not_called()
        sim.step()
        sim.step(visualize=True)
    assert visualize_step.call_count == 2

    with pytest.warns(DeprecationWarning, match="visualize"):
        sim.step(False)
    with pytest.warns(DeprecationWarning, match="visualize"):
        sim.step(render=False, visualize=False)
    assert visualize_step.call_count == 2
    with pytest.warns(DeprecationWarning, match="visualize"):
        sim.step(render=True)
    assert visualize_step.call_count == 3

    physics_steps = sim.get_physics_step_count()
    with pytest.raises(TypeError, match="conflicting values"):
        sim.step(render=True, visualize=False)
    assert sim.get_physics_step_count() == physics_steps


"""
Stage Operations Tests
"""


@pytest.mark.isaacsim_ci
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


@pytest.mark.isaacsim_ci
def test_zero_gravity():
    """Test that zero gravity (no direction or magnitude) can be set; ``test_init`` covers a non-zero vector."""
    from pxr import UsdPhysics

    cfg = SimulationCfg(gravity=(0.0, 0.0, 0.0))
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
Physics Events Callback Tests.
"""


@pytest.mark.isaacsim_ci
@pytest.mark.parametrize(
    "event_type",
    [PhysicsEvent.MODEL_INIT, PhysicsEvent.PHYSICS_READY],
)
def test_physics_event_triggered_on_reset(event_type):
    """Test that physics lifecycle events are triggered during reset."""
    cfg = SimulationCfg(dt=0.01)
    sim = SimulationContext(cfg)

    # create simple scene
    cube_cfg = sim_utils.CuboidCfg(size=(0.1, 0.1, 0.1))
    cube_cfg.func("/World/Cube", cube_cfg)

    # create callback tracker
    callback_state = {"called": False}

    def on_event(event):
        callback_state["called"] = True

    # register callback for the event
    callback_id = sim.backend_manager.register_callback(lambda event: on_event(event), event=event_type)

    try:
        # verify callback hasn't been called yet
        assert not callback_state["called"]

        # reset the simulation - should trigger the event
        sim.reset()

        # verify callback was triggered
        assert callback_state["called"]

    finally:
        # cleanup callback
        if callback_id is not None:
            sim.backend_manager.deregister_callback(callback_id)


@pytest.mark.isaacsim_ci
def test_multiple_physics_event_callbacks():
    """Test that multiple callbacks can be registered for the same physics event."""
    cfg = SimulationCfg(dt=0.01)
    sim = SimulationContext(cfg)

    # create simple scene
    cube_cfg = sim_utils.CuboidCfg(size=(0.1, 0.1, 0.1))
    cube_cfg.func("/World/Cube", cube_cfg)

    # create tracking for multiple callbacks
    callback_counts = {"callback1": 0, "callback2": 0, "callback3": 0}

    def callback1(event):
        callback_counts["callback1"] += 1

    def callback2(event):
        callback_counts["callback2"] += 1

    def callback3(event):
        callback_counts["callback3"] += 1

    # register multiple callbacks for PHYSICS_READY event
    id1 = sim.backend_manager.register_callback(lambda event: callback1(event), event=PhysicsEvent.PHYSICS_READY)
    id2 = sim.backend_manager.register_callback(lambda event: callback2(event), event=PhysicsEvent.PHYSICS_READY)
    id3 = sim.backend_manager.register_callback(lambda event: callback3(event), event=PhysicsEvent.PHYSICS_READY)

    try:
        # verify none have been called
        assert all(count == 0 for count in callback_counts.values())

        # reset simulation - triggers PHYSICS_READY event
        sim.reset()

        # all callbacks should have been called (may be called multiple times during warmup sequence)
        assert callback_counts["callback1"] >= 1
        assert callback_counts["callback2"] >= 1
        assert callback_counts["callback3"] >= 1

    finally:
        # cleanup all callbacks
        if id1 is not None:
            sim.backend_manager.deregister_callback(id1)
        if id2 is not None:
            sim.backend_manager.deregister_callback(id2)
        if id3 is not None:
            sim.backend_manager.deregister_callback(id3)


# ------------------------------------------------------------------
# post-visualization callbacks
# ------------------------------------------------------------------


def test_post_visualization_callback_is_invoked_on_visualization_step():
    """Both visualization entry points invoke post-visualization callbacks."""
    from unittest.mock import MagicMock, patch

    cfg = SimulationCfg(dt=0.01)
    sim = SimulationContext(cfg)
    sim.reset()

    cb = MagicMock()
    sim.add_post_visualization_callback("test_cb", cb)

    with patch("isaaclab.utils.version.has_kit", return_value=False):
        sim.step_visualization()
        with pytest.warns(DeprecationWarning, match="step_visualization"):
            sim.render(mode=0)

    assert cb.call_count == 2
    cb.assert_called_with(None)

    SimulationContext.clear_instance()


def test_post_visualization_callback_ordering():
    """Callbacks fire in ascending order value; lower order fires first."""
    from unittest.mock import patch

    cfg = SimulationCfg(dt=0.01)
    sim = SimulationContext(cfg)
    sim.reset()

    call_log: list[str] = []
    with pytest.warns(DeprecationWarning, match="add_post_visualization_callback"):
        sim.add_render_callback("second", lambda _: call_log.append("second"), order=10)
    sim.add_post_visualization_callback("first", lambda _: call_log.append("first"), order=0)
    sim.add_post_visualization_callback("third", lambda _: call_log.append("third"), order=20)

    with patch("isaaclab.utils.version.has_kit", return_value=False):
        sim.step_visualization()

    assert call_log == ["first", "second", "third"]

    SimulationContext.clear_instance()


def test_post_visualization_callback_replace_on_same_name():
    """Re-registering with the same name silently replaces the old callback."""
    from unittest.mock import MagicMock, patch

    cfg = SimulationCfg(dt=0.01)
    sim = SimulationContext(cfg)
    sim.reset()

    old_cb = MagicMock()
    new_cb = MagicMock()
    sim.add_post_visualization_callback("cb", old_cb)
    sim.add_post_visualization_callback("cb", new_cb)

    with patch("isaaclab.utils.version.has_kit", return_value=False):
        sim.step_visualization()

    old_cb.assert_not_called()
    new_cb.assert_called_once_with(None)

    SimulationContext.clear_instance()


def test_remove_post_visualization_callback_stops_invocation():
    """remove_post_visualization_callback prevents a registered callback from firing."""
    from unittest.mock import MagicMock, patch

    cfg = SimulationCfg(dt=0.01)
    sim = SimulationContext(cfg)
    sim.reset()

    cb = MagicMock()
    sim.add_post_visualization_callback("cb", cb)
    with pytest.warns(DeprecationWarning, match="remove_post_visualization_callback"):
        sim.remove_render_callback("cb")
    # removing an unknown name is a no-op
    sim.remove_post_visualization_callback("nonexistent")

    with patch("isaaclab.utils.version.has_kit", return_value=False):
        sim.step_visualization()

    cb.assert_not_called()

    SimulationContext.clear_instance()


def test_reset_callback_registered_before_construction_fires_on_reset():
    """A class-level reset callback receives each context it resets until it is removed."""
    from unittest.mock import MagicMock

    cb = MagicMock()
    SimulationContext.add_reset_callback("test_cb", cb)
    try:
        sim = SimulationContext(SimulationCfg(dt=0.01))
        sim.reset()
        cb.assert_called_once_with(sim)
    finally:
        SimulationContext.remove_reset_callback("test_cb")

    sim.reset()
    cb.assert_called_once()
    SimulationContext.remove_reset_callback("nonexistent")  # must not raise

    SimulationContext.clear_instance()
