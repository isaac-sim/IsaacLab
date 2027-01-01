# Copyright (c) 2022-2027, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for shared physics-manager lifecycle behavior."""

import gc
import weakref
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from isaaclab.physics import PhysicsCfg, PhysicsEvent, PhysicsManager
from isaaclab.renderers import RenderContext, RendererCfg
from isaaclab.visualizers import VisualizerCfg


def test_backend_registry_identity_and_lifecycle():
    """Share by type/cfg, construct once, and release only the selected resource after successful cleanup."""
    from isaaclab.sim import BackendCfg, SimulationContext

    # SimulationContext owns backends directly, with no second registry or lookup layer.
    sim_package = Path(__file__).parents[2] / "isaaclab" / "sim"
    assert not (sim_package / "service_locator.py").exists()
    assert not hasattr(SimulationContext, "services")
    assert not hasattr(SimulationContext, "register_backend")
    assert not hasattr(SimulationContext, "get_backend")
    assert not hasattr(BackendCfg, "close")
    assert issubclass(RendererCfg, BackendCfg)
    assert not hasattr(RenderContext, "get_renderer")
    assert "BACKEND_CFG_READY" not in PhysicsEvent.__members__
    assert "_renderer_entries" not in RenderContext.__slots__
    assert all(
        "resource_key" not in cfg_type.__dataclass_fields__ for cfg_type in (PhysicsCfg, RendererCfg, VisualizerCfg)
    )

    @dataclass(kw_only=True)
    class Cfg(BackendCfg):
        values: list[int]

        def __deepcopy__(self, memo):
            pytest.fail("Registering a finalized cfg must not copy it.")

    @dataclass(kw_only=True)
    class OtherCfg(Cfg):
        pass

    class Backend:
        def __init__(self, cfg):
            if not cfg.values:
                raise ValueError("construction failed")
            self.cfg = cfg
            self.close = Mock()

        def __eq__(self, other):
            return isinstance(other, Backend)

    class OtherBackend(Backend):
        pass

    context = object.__new__(SimulationContext)
    context._backend_registry = []
    cfg = Cfg(class_type=Backend, values=[1])
    with pytest.raises(ValueError, match="construction failed"):
        context.get_or_create_backend(replace(cfg, values=[]))
    assert not context._backend_registry

    first = context.get_or_create_backend(cfg)
    assert first.cfg is cfg
    different_cfg = replace(cfg, values=[1, 2])
    second = context.get_or_create_backend(different_cfg)
    other_cfg = context.get_or_create_backend(OtherCfg(class_type=Backend, values=[1]))
    other_type = context.get_or_create_backend(replace(cfg, class_type=OtherBackend))
    assert len({id(resource) for resource in (first, second, other_cfg, other_type)}) == 4
    assert context.get_or_create_backend(Cfg(class_type=Backend, values=[1])) is first
    snapshot = context.get_backends(Cfg)
    assert [id(resource) for resource in snapshot] == [
        id(resource) for resource in (first, second, other_cfg, other_type)
    ]
    assert tuple(map(id, context.get_backends(OtherCfg))) == (id(other_cfg),)
    assert context.get_backends(RendererCfg) == ()

    context.close_backend(first)
    first.close.assert_called_once_with()
    assert len(snapshot) == 4
    assert all(resource is not first for resource in context.get_backends(Cfg))
    assert all(resource.close.call_count == 0 for resource in (second, other_cfg, other_type))
    replacement = context.get_or_create_backend(cfg)
    assert replacement is not first
    with pytest.raises(KeyError):
        context.close_backend(first)
    replacement.close.assert_not_called()

    second.close.side_effect = RuntimeError("release failed")
    with pytest.raises(RuntimeError, match="release failed"):
        context.close_backend(second)
    assert context.get_or_create_backend(different_cfg) is second
    second.close.side_effect = None
    context.close_backend(second)
    assert second.close.call_count == 2

    # Backend declarations require close(); plain construction cfgs only share Python-owned data.
    data_cfg = Cfg(class_type=lambda cfg: list(cfg.values), values=[3])
    data = context.get_or_create_backend(data_cfg)
    with pytest.raises(AttributeError, match="close"):
        context.close_backend(data)
    assert context.get_or_create_backend(data_cfg) is data

    @dataclass
    class DataCfg:
        class_type: object
        values: list[int]

    data_cfg = DataCfg(class_type=data_cfg.class_type, values=data_cfg.values)
    data = context.get_or_create_backend(data_cfg)
    assert context.get_or_create_backend(replace(data_cfg)) is data
    context.close_backend(data)
    assert context.get_or_create_backend(data_cfg) == data
    assert context.get_or_create_backend(data_cfg) is not data


class _TestManager(PhysicsManager):
    """Concrete manager exposing only the shared lifecycle implementation."""

    def reset(self, soft: bool = False) -> None:
        pass

    def forward(self) -> None:
        pass

    def get_scene_data_backend(self):
        return None

    def step(self) -> int:
        return 1


def test_physics_manager_close_only_clears_its_own_state():
    """Closing one physics manager does not clear another manager's state."""

    active = _TestManager(None)
    inactive = _TestManager(None)

    active.close()
    assert active._sim is None

    active_sim = SimpleNamespace(backend_manager=active)
    active._sim, active._cfg = active_sim, "active-cfg"

    inactive._callbacks = {1: (None, lambda _: None, 0, "stale", None)}
    inactive.close()
    assert inactive._callbacks == {}
    assert (active._sim, active._cfg) == (active_sim, "active-cfg")

    active.close()
    assert (active._sim, active._cfg) == (None, "active-cfg")


def test_close_runs_all_live_stop_listeners_and_aggregates_failures():
    """STOP fan-out and shared-state cleanup survive an individual listener failure."""

    manager = _TestManager(None)
    events = []
    manager._sim = SimpleNamespace(backend_manager=manager)
    manager.views["/World/Robot"] = object()

    manager.register_callback(
        lambda _payload: events.append("first"),
        PhysicsEvent.STOP,
        order=0,
    )

    class CollectedListener:
        def callback(self, _payload):
            events.append("collected")

    collected_listener = CollectedListener()
    listener_ref = weakref.ref(collected_listener)
    manager.register_callback(collected_listener.callback, PhysicsEvent.STOP, order=1, owner=collected_listener)
    del collected_listener
    gc.collect()
    assert listener_ref() is None
    # the freed listener's registration ends at the next safe point
    manager.end_freed_owners()
    assert len(manager._callbacks) == 1

    def failing_listener(_payload):
        events.append("failed")
        raise ReferenceError("listener failure")

    manager.register_callback(
        failing_listener,
        PhysicsEvent.STOP,
        order=2,
    )
    manager.register_callback(
        lambda _payload: events.append("last"),
        PhysicsEvent.STOP,
        order=3,
    )

    with pytest.raises(RuntimeError, match=r"1 callback\(s\) failed") as exc_info:
        manager.close()

    assert isinstance(exc_info.value.__cause__, ReferenceError)
    assert events == ["first", "failed", "last"]
    assert manager._callbacks == {}
    assert manager._sim is None
    assert manager.views == {}


def test_close_surfaces_stored_stop_errors():
    """STOP failures stored for an external event bus are drained during close."""

    class TestManager(_TestManager):
        _callback_exception = None

        def store_callback_exception(self, exception):
            self._callback_exception = exception

        def raise_callback_exception_if_any(self):
            if self._callback_exception is not None:
                exception = self._callback_exception
                self._callback_exception = None
                raise exception

    manager = TestManager(None)
    events = []
    manager._sim = SimpleNamespace(backend_manager=manager)

    def fail_stop(_payload):
        events.append("failed")
        manager.store_callback_exception(ValueError("stored STOP failure"))

    manager.register_callback(fail_stop, PhysicsEvent.STOP, order=0)
    manager.register_callback(
        lambda _payload: events.append("last"),
        PhysicsEvent.STOP,
        order=1,
    )

    with pytest.raises(RuntimeError, match=r"1 callback\(s\) failed") as exc_info:
        manager.close()

    assert isinstance(exc_info.value.__cause__, ValueError)
    assert events == ["failed", "last"]
    assert manager._callback_exception is None
    assert manager._callbacks == {}
    assert manager._sim is None


@pytest.mark.parametrize("renderer_first", [False, True])
@pytest.mark.parametrize("fail_cleanup", [False, True])
def test_close_releases_renderers_before_native_backends(monkeypatch, renderer_first, fail_cleanup):
    """Creation order and cleanup failures do not change ownership or teardown phases."""
    import isaaclab.sim.simulation_context as context_module
    from isaaclab.sim import BackendCfg, SimulationContext

    events = []

    class Manager:
        def stop(self):
            events.append("stop")
            if fail_cleanup:
                raise RuntimeError("STOP failed")

        def close(self):
            events.append("physics")
            if fail_cleanup:
                raise RuntimeError("physics close failed")

    class Resource:
        def __init__(self, name, error=None):
            self.name = name
            self.error = error

        def stop(self):
            events.append(f"{self.name}_stop")

        def close(self):
            events.append(self.name)
            if fail_cleanup and self.error is not None:
                raise self.error

    context = object.__new__(SimulationContext)
    context.backend_manager = Manager()
    context.stage = None
    context._backend_registry = []
    context._render_context = RenderContext(context._backend_registry)
    context._render_context._visual_material_writers = (Resource("writers"),)
    context._visualizers = [Resource("visualizer_failed", ValueError("visualizer failed")), Resource("visualizer_last")]
    context._pending_visualizers = [Resource("visualizer_pending")]
    context.clone_contexts = {object: object()}
    groups = (
        (RendererCfg, (("renderer_failed", OSError("renderer failed")), ("renderer_last", None))),
        (BackendCfg, (("backend_failed", LookupError("backend failed")), ("backend_last", None))),
    )
    for cfg_type, resources in groups if renderer_first else reversed(groups):
        for name, error in resources:
            context.get_or_create_backend(
                cfg_type(class_type=lambda cfg, *, sim=None, name=name, error=error: Resource(name, error))
            )
    context.get_or_create_backend(SimpleNamespace(class_type=lambda cfg: Resource("data")))
    monkeypatch.setattr(SimulationContext, "_open", [context])
    monkeypatch.setattr(context_module.stage_utils, "close_stage", lambda stage: events.append("stage"))
    monkeypatch.setattr(context_module, "clear_resolve_matching_names_cache", lambda: events.append("cache"))
    monkeypatch.setattr(context_module.gc, "collect", lambda: events.append("gc"))

    if fail_cleanup:
        with pytest.raises(RuntimeError, match=r"5 error\(s\) occurred during teardown") as exc_info:
            context.close()
        assert str(exc_info.value) == (
            "SimulationContext.close(): 5 error(s) occurred during teardown: "
            "RuntimeError: STOP failed; RuntimeError: physics close failed; OSError: renderer failed; "
            "ValueError: visualizer failed; LookupError: backend failed"
        )
        assert str(exc_info.value.__cause__) == "STOP failed"
    else:
        context.close()

    context.close()
    assert events == [
        "stop",
        *([] if fail_cleanup else ["visualizer_failed_stop", "visualizer_last_stop"]),
        "physics",
        "writers",
        "renderer_failed",
        "renderer_last",
        "visualizer_failed",
        "visualizer_last",
        "visualizer_pending",
        # native backends close newest first
        "backend_last",
        "backend_failed",
        "stage",
        "cache",
        "gc",
    ]
    assert context._visualizers == []
    assert context._pending_visualizers == []
    assert context._backend_registry == []
    assert context.clone_contexts == {}
    assert SimulationContext.open_simulations() == ()


def test_class_level_runtime_access_forwards_to_active_manager(monkeypatch):
    """Deprecated class-level calls bind to the active simulation's manager; instance access is unchanged."""
    from isaaclab.sim import SimulationContext

    class _OtherManager(_TestManager):
        pass

    manager = _TestManager(None)
    manager._device = "cuda:1"
    manager.views["/World/Robot"] = "view"
    sim = SimpleNamespace(backend_manager=manager)
    monkeypatch.setattr(SimulationContext, "from_stage", lambda stage=None: sim)

    with pytest.warns(DeprecationWarning, match="sim.backend_manager.get_device"):
        assert _TestManager.get_device() == "cuda:1"
    with pytest.warns(DeprecationWarning, match="sim.backend_manager.views"):
        assert _TestManager.views == {"/World/Robot": "view"}
    # Explicit unbound calls and classmethods are not forwarded.
    assert PhysicsManager.get_device(_OtherManager(None)) == "cuda:0"
    assert not hasattr(_TestManager, "missing_attribute")
    # A class that the active manager is not an instance of has nothing to forward to.
    with pytest.raises(TypeError, match="instance method"):
        _OtherManager.get_device()
    monkeypatch.setattr(SimulationContext, "from_stage", lambda stage=None: None)
    with pytest.raises(TypeError, match="instance method"):
        _TestManager.get_device()


def test_simulation_context_physics_manager_is_deprecated_alias():
    """``sim.physics_manager`` returns ``sim.backend_manager`` with a deprecation warning."""
    from isaaclab.sim import SimulationContext

    sim = SimulationContext.__new__(SimulationContext)
    sim.backend_manager = _TestManager(None)
    with pytest.warns(DeprecationWarning, match="backend_manager"):
        assert sim.physics_manager is sim.backend_manager


def test_deprecated_active_resolves_omitted_manager(monkeypatch):
    """Data-class constructors fall back to the active manager with a deprecation warning."""
    from isaaclab.sim import SimulationContext

    manager = _TestManager(None)
    monkeypatch.setattr(SimulationContext, "from_stage", lambda stage=None: SimpleNamespace(backend_manager=manager))
    with pytest.warns(DeprecationWarning, match="Data\\(\\) without backend_manager"):
        assert _TestManager._deprecated_active("Data()") is manager
    monkeypatch.setattr(SimulationContext, "from_stage", lambda stage=None: None)
    with pytest.raises(RuntimeError, match="requires backend_manager"):
        _TestManager._deprecated_active("Data()")


@pytest.mark.parametrize("body,cleanup", [(KeyboardInterrupt, RuntimeError), (ValueError, KeyboardInterrupt)])
def test_launch_leaves_simulations_created_by_other_workers_open(monkeypatch, body, cleanup):
    """An interrupted launch releases its own simulation and leaves the worker running."""
    from isaaclab.app import launch_simulation
    from isaaclab.sim import SimulationCfg, SimulationContext

    with (
        ThreadPoolExecutor(1) as worker,
        pytest.raises(KeyboardInterrupt) as interrupted,
        launch_simulation(SimulationCfg(device="cpu")) as cfg,
    ):
        local = SimulationContext(cfg)
        other = worker.submit(SimulationContext, SimulationCfg(device="cpu")).result()
        close = local.close

        def fail_close():
            close()
            raise cleanup("close failed")

        monkeypatch.setattr(local, "close", fail_close)
        raise body("body failed")
    try:
        assert not local.stage
        if body is KeyboardInterrupt:
            assert any("close failed" in note for note in interrupted.value.__notes__)
        assert SimulationContext.from_stage(other.stage) is other
    finally:
        other.close()


def test_simulations_coexist_and_close_on_their_own():
    """Each simulation owns a stage, which finds it on any thread, and one closes while another stays open."""
    from pxr import UsdUtils

    import isaaclab.sim as sim_utils
    from isaaclab.assets import AssetBaseCfg, RigidObjectCfg
    from isaaclab.assets.asset import Asset
    from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
    from isaaclab.sensors import MultiMeshRayCasterCfg, patterns
    from isaaclab.sim import SimulationContext

    sim_utils.create_new_stage()
    simulations = [SimulationContext(sim_utils.SimulationCfg(device="cpu")) for _ in range(2)]
    first, second = simulations
    cache = UsdUtils.StageCache.Get()
    try:
        assert SimulationContext.open_simulations() == (first, second)
        assert SimulationContext.from_stage() is second
        assert SimulationContext.from_stage(first.stage) is first
        with sim_utils.use_stage(first.stage):
            assert SimulationContext.from_stage() is first
        with ThreadPoolExecutor(1) as worker:  # A new thread has no current stage
            assert worker.submit(SimulationContext.from_stage).result() is None
        # Standalone authoring and later edits are also bound to the owner, even at identical paths.
        cfg = AssetBaseCfg(prim_path="/World/Probe", spawn=sim_utils.CuboidCfg(size=(0.1, 0.1, 0.1)))
        probe = Asset(cfg, first)
        sibling = Asset(cfg, second)
        probe.set_visibility(False)
        assert probe.prim.GetAttribute("visibility").Get() == "invisible"
        assert sibling.prim.GetAttribute("visibility").Get() == "inherited"
        first.clear_stage()
        assert not probe.prim and sibling.prim
        # Scenes build and resolve their prims on the stage of their own simulation, not on the current one.
        ready_stages = []
        for sim, num_envs in ((first, 2), (second, 3)):
            cfg = InteractiveSceneCfg(num_envs=num_envs, env_spacing=1.0)
            cfg.cube = RigidObjectCfg(
                prim_path="{ENV_REGEX_NS}/Cube",
                spawn=sim_utils.CuboidCfg(
                    size=(0.1, 0.1, 0.1),
                    rigid_props=sim_utils.RigidBodyPropertiesCfg(),
                    collision_props=sim_utils.CollisionPropertiesCfg(),
                ),
            )
            # Both scenes have a mesh at this path, with another height.
            cfg.table = AssetBaseCfg(prim_path="/World/Table", spawn=sim_utils.MeshCuboidCfg(size=(9.0, 9.0, num_envs)))
            cfg.scanner = MultiMeshRayCasterCfg(
                prim_path="{ENV_REGEX_NS}/Cube",
                offset=MultiMeshRayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 5.0)),
                pattern_cfg=patterns.GridPatternCfg(resolution=1.0, size=(0.0, 0.0)),
                mesh_prim_paths=["/World/Table"],
            )
            scene = InteractiveScene(cfg, sim)
            sim.backend_manager.register_callback(
                lambda _: ready_stages.append(sim_utils.get_current_stage()), PhysicsEvent.PHYSICS_READY
            )
            sim.reset()
            assert scene["cube"].num_instances == num_envs
            assert scene["scanner"].data.ray_hits_w.torch[..., 2].tolist() == [[num_envs / 2]] * num_envs
        assert ready_stages == [first.stage, second.stage]
        assert SimulationContext.from_stage() is second
        del scene
        simulations.remove(first)
        first.close()
        first.close()  # Does nothing
        # Closing another simulation leaves the current stage as it is.
        assert SimulationContext.from_stage() is second
        assert sim_utils.get_current_stage() is second.stage
        assert cache.Contains(second.stage) and not first.stage
    finally:
        for sim in simulations:
            sim.close()
    assert not second.stage
    assert SimulationContext.open_simulations() == ()


def test_simulation_with_no_current_stage_makes_its_own():
    """A cached standalone stage keeps its USD views when a new simulation becomes current."""
    from pxr import Usd, UsdUtils

    import isaaclab.sim as sim_utils
    from isaaclab.sim import SimulationContext
    from isaaclab.sim.views import FrameView

    cached = Usd.Stage.CreateInMemory()
    cached.DefinePrim("/World/Anchor", "Xform")
    cache = UsdUtils.StageCache.Get()
    cache.Insert(cached)
    sim_utils.close_stage()
    sim = SimulationContext(sim_utils.SimulationCfg(device="cpu"))
    try:
        assert sim.stage != cached and sim_utils.get_current_stage() == sim.stage
        assert FrameView("/World/Anchor", "cpu", False, cached).count == 1
    finally:
        sim.close()
        cache.Erase(cached)


def test_standalone_camera_and_teardown_use_the_simulation_stage():
    """A standalone sensor belongs to the given simulation even when a scratch stage is current."""
    from isaaclab_newton.renderers import NewtonWarpRendererCfg

    import isaaclab.sim as sim_utils
    from isaaclab.sensors import Camera, CameraCfg
    from isaaclab.sim import SimulationContext

    stage = sim_utils.create_new_stage()
    sim = SimulationContext(sim_utils.SimulationCfg(device="cpu"))
    later = sim_utils.create_new_stage()
    path = "/World/Camera"
    cfg = CameraCfg(
        prim_path=path, width=64, height=64, spawn=sim_utils.PinholeCameraCfg(), renderer_cfg=NewtonWarpRendererCfg()
    )
    try:
        camera = Camera(cfg, sim)
        assert camera.stage == stage and stage.GetPrimAtPath(path) and not later.GetPrimAtPath(path)
        assert sim_utils.get_current_stage() == later
        sim.close()
        assert not stage
        assert later and sim_utils.get_current_stage() == later
    finally:
        sim.close()
        sim_utils.close_stage(later)
