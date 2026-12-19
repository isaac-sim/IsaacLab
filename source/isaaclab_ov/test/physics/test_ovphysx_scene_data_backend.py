# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Unit tests for OvPhysxSceneDataBackend (new SceneDataBackend interface, post-#5128) and OvPhysxManager."""

from __future__ import annotations

from contextlib import ExitStack, closing, nullcontext
from dataclasses import dataclass
from types import ModuleType, SimpleNamespace

import pytest

pytestmark = pytest.mark.ov

# The OVPhysX runtime wheel is optional. Skip gracefully when it is not installed;
# CI jobs that need OVPhysX coverage install it explicitly.
pytest.importorskip("ovphysx.types", reason="ovphysx wheel not installed")


@pytest.fixture(autouse=True)
def manager(monkeypatch):
    from isaaclab_ov.physics import OvPhysxCfg
    from isaaclab_ov.physics.ovphysx_manager import OvPhysxBackend, OvPhysxManager, OvPhysxSceneDataBackend

    backend = OvPhysxBackend.__new__(OvPhysxBackend)
    backend.physx = None
    backend.stage = backend.scene = None
    backend.owns_scene = True
    backend.rigid_body_view = None
    manager = OvPhysxManager(OvPhysxCfg())
    manager.backend = backend
    manager._scene_data_backend = OvPhysxSceneDataBackend(manager)
    return manager


@pytest.fixture(autouse=True)
def _close_test_views():
    from isaaclab_ov.sim.views import OvPhysxView

    existing_views = set(OvPhysxView._live_views)
    yield
    for view in OvPhysxView._live_views - existing_views:
        view.close()


@pytest.fixture(scope="module", autouse=True)
def _register_ovphysx_schemas_before_test_stages():
    """Register OvPhysX schemas before this module creates any USD stage."""
    from isaaclab_ov.physics import OvPhysxManager

    OvPhysxManager._prepare_stage_creation()


def _make_two_environment_stage():
    """Create an in-memory USD stage with one cube in each of two environments."""
    from pxr import Usd

    stage = Usd.Stage.CreateInMemory()
    stage.DefinePrim("/World/envs/env_0/Cube", "Cube")
    stage.DefinePrim("/World/envs/env_1/Cube", "Cube")
    return stage


def test_manager_forced_rewarm_invalidates_bindings_before_loading(manager, monkeypatch):
    """A forced re-warm invalidates views before replacing their attached stage."""

    from isaaclab.physics import PhysicsEvent

    calls = []
    manager._warmup_done = True
    manager._cfg.reload_stage_on_reset = True
    manager._last_reset_step = 0
    manager._sim = SimpleNamespace(get_physics_step_count=lambda: 4)
    manager.backend.stage = object()
    monkeypatch.setattr(manager, "_warmup_and_load", lambda: calls.append("warmup"))
    monkeypatch.setattr(manager, "dispatch_event", lambda event, payload=None: calls.append(event))

    version = manager._scene_data_backend.transforms_timestamp
    manager.reset()

    assert calls == [PhysicsEvent.STOP, "warmup", PhysicsEvent.PHYSICS_READY]
    assert manager._scene_data_backend.transforms_timestamp > version
    assert manager.kinematics_dirty


@pytest.mark.parametrize(("device", "expected_active_cuda_gpus"), [("cpu", None), ("cuda:2", "2")])
def test_manager_supports_pinned_runtime_api(manager, monkeypatch, tmp_path, device, expected_active_cuda_gpus):
    """The pinned OVPhysX wheel keeps its constructor and step API.

    The runtime never enters the wheel's sticky process-wide CPU-only mode, which would block later CUDA scenes.
    """
    import isaaclab_ov.physics.ovphysx_manager as module
    from isaaclab_ov.physics import OvPhysxBackendCfg

    cache_dir = str(tmp_path / "cooked_colliders")

    class PinnedPhysX:
        cpu_mode = None

        @classmethod
        def set_cpu_mode(cls, enabled):
            cls.cpu_mode = enabled

        def __init__(self, *, active_cuda_gpus=None, config=None):
            self.constructor = {"active_cuda_gpus": active_cuda_gpus, "config": config}
            self.calls = []

        def step_sync(self, *, dt):
            self.calls.append(("step_sync", dt))

        def update_articulations_kinematic(self):
            self.calls.append(("update_articulations_kinematic",))

    # Strict signature: a keyword the real wheel would reject fails here.
    @dataclass(kw_only=True)
    class PinnedConfig:
        num_threads: int | None = None
        cooked_collider_cache_dir: str | None = None
        carbonite_overrides: dict[str, bool] | None = None

    runtime = SimpleNamespace(
        PhysX=PinnedPhysX, PhysXConfig=PinnedConfig, ConfigKey=SimpleNamespace(), bootstrap=lambda: None
    )
    monkeypatch.setattr(module, "ovphysx", runtime)
    monkeypatch.setenv("ISAACLAB_OVPHYSX_EXECUTOR", "builtin")

    backend = module.OvPhysxBackend(OvPhysxBackendCfg(device=device, cooked_collider_cache_dir=cache_dir))
    physx = backend.physx
    manager.backend.physx = physx
    monkeypatch.setattr(manager, "get_physics_dt", lambda: 0.02)
    version = manager._scene_data_backend.transforms_timestamp
    assert manager.step() == 1

    assert PinnedPhysX.cpu_mode is None
    assert physx.constructor["active_cuda_gpus"] == expected_active_cuda_gpus
    assert physx.constructor["config"].num_threads == 8
    assert physx.constructor["config"].cooked_collider_cache_dir == cache_dir
    overrides = physx.constructor["config"].carbonite_overrides
    assert overrides["/ovphysx/clone/useEnvIds"] is device.startswith("cuda")
    assert overrides.get("/physics/suppressReadback") is (True if expected_active_cuda_gpus else None)
    assert physx.calls == [("step_sync", 0.02), ("update_articulations_kinematic",)]
    assert manager._scene_data_backend.transforms_timestamp > version
    assert not manager.kinematics_dirty


def test_transforms_finish_dirty_kinematics_before_native_reads(manager, monkeypatch):
    """Direct SDP consumers refresh pending FK once, before reading native poses."""
    import warp as wp

    from isaaclab.scene_data import SceneDataFormat, SceneDataProvider

    calls = []
    manager.backend.physx = SimpleNamespace(update_articulations_kinematic=lambda: calls.append("fk"))
    backend = manager._scene_data_backend
    poses = wp.zeros(1, dtype=wp.transformf, device="cpu")
    backend._transforms.data.transforms = poses
    backend.backend = manager.backend
    backend.backend.rigid_body_view = SimpleNamespace(read=lambda _: calls.append("read"))
    sdp = SceneDataProvider(backend)
    monkeypatch.setattr(manager, "kinematics_dirty", True)
    sdp.get_transforms(SceneDataFormat.Transform())
    sdp.get_transforms(SceneDataFormat.Transform())
    assert calls == ["fk", "read"]
    assert not manager.kinematics_dirty

    version = backend.transforms_timestamp
    manager.update_kinematics()
    manager.kinematics_dirty = True
    manager.forward()
    assert backend.transforms_timestamp > version
    sdp.get_transforms(SceneDataFormat.Transform())
    sdp.get_transforms(SceneDataFormat.Transform())
    assert calls == ["fk", "read", "fk", "read"]


@pytest.mark.parametrize("failure", [None, "attach"])
def test_manager_attaches_and_releases_owned_ovstage(manager, monkeypatch, failure):
    """The registered resource releases the attached OVStage once, after PhysX."""
    import isaaclab_ov.physics.ovphysx_manager as om_mod

    events = []
    stages = []
    attach_task, detach_task = (object(), object())

    class FakeStage:
        def __init__(self, name):
            stages.append(self)
            events.append(("stage", name))

        def __enter__(self):
            return self

        def advance_write_floor(self, ordinal):
            return SimpleNamespace(wait=lambda: events.append(("seal", ordinal)))

        def __exit__(self, *exc):
            events.append(("destroy",))

    class FakePhysX:
        def attach_ovstage(self, stage, read_ordinal):
            events.append(("attach", stage, read_ordinal))
            return attach_task

        def detach_ovstage(self):
            events.append(("detach",))
            return detach_task

        def wait_task(self, task):
            assert task in (attach_task, detach_task)
            events.append(("wait_task", task))
            if failure == "attach" and task is attach_task:
                raise RuntimeError(f"{failure} failed")

        def destroy(self):
            events.append(("destroy_physx",))

    fake_ovstage = ModuleType("ovstage")
    from isaaclab_ov import stage as stage_module

    monkeypatch.setattr(
        stage_module,
        "populate_stage",
        lambda stage, usda, *, ordinal, domains, physics, selectors: events.append(
            ("populate", stage, usda, ordinal, domains, physics)
        ),
    )
    fake_ovstage.PathDictionary = lambda stage: nullcontext(object())
    monkeypatch.setattr(stage_module, "ovstage", fake_ovstage)
    monkeypatch.setattr(stage_module, "create_ovstage", FakeStage)
    physx = FakePhysX()
    manager.backend.physx = physx
    manager.backend.rigid_body_view = SimpleNamespace(destroy=lambda: events.append(("destroy_view",)))
    monkeypatch.setattr(om_mod.OvPhysxView, "_close_all_for", lambda value: events.append(("close_views", value)))
    if failure == "attach":
        with pytest.raises(RuntimeError, match=f"{failure} failed"):
            manager.backend.load("#usda 1.0")
    else:
        manager.backend.load("#usda 1.0")
    stage = stages[0]
    assert manager.backend.stage is stage
    manager.backend.close()
    manager.backend.close()
    assert events == [
        ("stage", "isaaclab.scene"),
        ("populate", stage, "#usda 1.0", 1, om_mod.ovstage_usd.population.Domain.RENDERING, True),
        ("seal", 1),
        ("attach", stage, 1),
        ("wait_task", attach_task),
        ("destroy_view",),
        ("close_views", physx),
        ("detach",),
        ("wait_task", detach_task),
        ("destroy_physx",),
        ("destroy",),
    ]
    assert manager.backend.rigid_body_view is None


@pytest.mark.parametrize("retryable", [False, True])
def test_manager_close_preserves_only_retryable_native_owners(manager, monkeypatch, retryable):
    """Terminal errors free native owners; pre-teardown errors retain them for the next close."""
    from isaaclab_ov.physics import OvPhysxBackendCfg
    from isaaclab_ov.physics import ovphysx_manager as om_mod

    from isaaclab.sim import SimulationContext

    events = []

    class FakePhysX:
        fail_destroy = True
        terminal = False

        @property
        def handle(self):
            if self.terminal:
                raise RuntimeError("PhysX instance has been destroyed")
            return 17

        def destroy(self):
            events.append("destroy")
            if self.fail_destroy:
                self.terminal = not retryable
                raise RuntimeError("native teardown failed")

        fail_detach = True

        def detach_ovstage(self):
            events.append("reset")
            return receipt

        def wait_task(self, task):
            assert task is receipt
            events.append(("wait", receipt))
            if self.fail_detach:
                self.fail_detach = False
                raise RuntimeError("detach task failed")

    receipt = object()
    physx = FakePhysX()
    stage = SimpleNamespace(destroy=lambda: events.append("destroy_stage"))
    manager.backend.physx = physx
    manager.backend.stage = stage
    resources = ExitStack()
    resources.callback(stage.destroy)
    manager.backend.scene = SimpleNamespace(close=resources.close)
    backend = manager.backend
    cfg = OvPhysxBackendCfg(device="cpu")
    sim = SimpleNamespace(_backend_registry=[(cfg, backend)], backend_manager=manager)
    sim.close_backend = SimulationContext.close_backend.__get__(sim)
    monkeypatch.setattr(SimulationContext, "_instance", sim)
    monkeypatch.setattr(manager, "_sim", sim)
    monkeypatch.setattr(om_mod.OvPhysxView, "_close_all_for", lambda value: events.append("close_views"))
    with pytest.raises(RuntimeError, match="native teardown failed") as error:
        manager.close()
    assert isinstance(error.value.__context__, RuntimeError)
    assert str(error.value.__context__) == "detach task failed"
    assert manager._sim is sim
    assert sim._backend_registry == [(cfg, backend)]
    assert backend.physx is (physx if retryable else None)
    assert backend.stage is (stage if retryable else None)
    teardown = ["close_views", "reset", ("wait", receipt), "destroy"]
    assert events == teardown + ([] if retryable else ["destroy_stage"])
    physx.fail_destroy = False
    manager.close()
    assert manager.backend is None
    assert not sim._backend_registry
    assert backend.physx is None and backend.stage is None
    assert events == teardown * (2 if retryable else 1) + ["destroy_stage"]


def test_manager_destroys_ovstage_when_population_fails(manager, monkeypatch):
    """A failed in-memory population does not leak its OVStage allocation."""
    from isaaclab_ov import stage as stage_module

    destroyed = []

    class FakeStage:
        def __init__(self, name):
            self.name = name

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            destroyed.append(self.name)

    def fail_population(*args, **kwargs):
        raise RuntimeError("population failed")

    fake_ovstage = ModuleType("ovstage")
    monkeypatch.setattr(stage_module, "populate_stage", fail_population)
    fake_ovstage.PathDictionary = lambda stage: nullcontext(object())
    monkeypatch.setattr(stage_module, "ovstage", fake_ovstage)
    monkeypatch.setattr(stage_module, "create_ovstage", FakeStage)

    with pytest.raises(RuntimeError, match="population failed"):
        manager.backend.load("#usda 1.0")
    assert manager.backend.stage is None

    assert destroyed == ["isaaclab.scene"]


@pytest.mark.parametrize("physics", [False, True])
def test_population_dispatch_preserves_requested_data_and_write_ordinal(monkeypatch, physics):
    """Preserve physics intent, rendering domains, and the write ordinal during population."""
    from isaaclab_ov import ovstage_compat
    from isaaclab_ov import stage as stage_module

    native_stage, physics_desc = (object(), object())
    calls = []
    descriptions = []

    class Population:
        DEFAULT_TIME = 17.0

        @staticmethod
        def open_usd_from_string(stage, usda, ordinal, domains):
            calls.append((stage, usda, ordinal, domains))

        class Desc:
            def __init__(self, *, domains):
                self.domains = domains

        @staticmethod
        def open_usd_from_string_with_desc(stage, usda, ordinal, time, descs):
            calls.append((stage, usda, ordinal, time, tuple(descs)))

    def describe_physics():
        descriptions.append(physics_desc)
        return physics_desc

    monkeypatch.setattr(ovstage_compat, "usd_population", lambda: Population)
    monkeypatch.setattr(stage_module, "_physics_population_desc", describe_physics)
    stage_module.populate_stage(native_stage, "#usda 1.0", ordinal=7, domains=1, physics=physics)
    if physics:
        assert descriptions == [physics_desc]
        assert len(calls) == 1
        stage, usda, ordinal, time, descs = calls[0]
        assert (stage, usda, ordinal, time) == (native_stage, "#usda 1.0", 7, Population.DEFAULT_TIME)
        assert len(descs) == 2 and descs[0].domains == 1 and (descs[1] is physics_desc)
    else:
        assert descriptions == []
        assert calls == [(native_stage, "#usda 1.0", 7, 1)]


def test_population_failure_leaves_stage_uncommitted():
    """Report a failed USD import before sealing an empty stage or trying to clone its contents."""
    import ovstage
    from isaaclab_ov.stage import OvstageBackend, OvstageBackendCfg

    with closing(OvstageBackend(OvstageBackendCfg(populate_physics=True))) as backend:
        with pytest.raises(ovstage.OvstageError):
            backend.populate('#usda 1.0\ndef Xform "World" {')
        assert backend.ordinal == 0


@pytest.mark.parametrize(
    "populate_physics, defer_render_copies",
    [(True, False), (True, True), (False, True)],
    ids=["eager-physics", "deferred-physics", "deferred-rendering-only"],
)
def test_population_respects_physics_config_and_preserves_clone_data(
    populate_physics: bool, defer_render_copies: bool
) -> None:
    """Import physics only when requested, retaining resolved values and clone data with either copy timing."""
    import numpy as np
    import ovstage
    from isaaclab_ov.ovstage_compat import installed_version
    from isaaclab_ov.stage import OvstageBackend, OvstageBackendCfg

    from pxr import Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade

    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageMetersPerUnit(stage, 0.01)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)
    UsdPhysics.SetStageKilogramsPerUnit(stage, 0.001)
    scene = UsdPhysics.Scene.Define(stage, "/World/Scene")
    scene.GetPrim().AddAppliedSchema("PhysxSceneAPI")
    override = UsdPhysics.Scene.Define(stage, "/World/Override")
    override.CreateGravityMagnitudeAttr(12.0)
    override.CreateGravityDirectionAttr((1.0, 0.0, 0.0))
    root = UsdGeom.Xform.Define(stage, "/World/Prototype").GetPrim()
    UsdLux.SphereLight.Define(stage, "/World/Prototype/Lamp")
    for name in ("Body", "Other"):
        body = UsdGeom.Cube.Define(stage, f"/World/Prototype/{name}").GetPrim()
        UsdPhysics.RigidBodyAPI.Apply(body)
        UsdPhysics.CollisionAPI.Apply(body)
        body.AddAppliedSchema("PhysxRigidBodyAPI")
    stage.GetPrimAtPath("/World/Prototype/Body").CreateAttribute("user:note", Sdf.ValueTypeNames.String).Set(
        "unrelated metadata"
    )
    stage.GetPrimAtPath("/World/Prototype/Other").CreateAttribute(
        "physxRigidBody:sleepThreshold", Sdf.ValueTypeNames.Float
    ).Set(0.123)
    material = UsdShade.Material.Define(stage, "/World/Material")
    UsdPhysics.MaterialAPI.Apply(material.GetPrim()).CreateStaticFrictionAttr(0.6)
    UsdShade.MaterialBindingAPI.Apply(root).Bind(material, materialPurpose="physics")
    joint = UsdPhysics.RevoluteJoint.Define(stage, "/World/Prototype/Joint")
    joint.CreateBody0Rel().SetTargets(["/World/Prototype/Body"])
    joint.CreateBody1Rel().SetTargets(["/World/Prototype/Other"])
    stiffness_per_degree = 42.0
    UsdPhysics.DriveAPI.Apply(joint.GetPrim(), "angular").CreateStiffnessAttr(stiffness_per_degree)
    joint.GetPrim().AddAppliedSchema("PhysxJointAxisAPI:angular")
    joint.GetPrim().AddAppliedSchema("PhysxDrivePerformanceEnvelopeAPI:angular")
    UsdPhysics.CollisionAPI.Apply(UsdGeom.Plane.Define(stage, "/World/Plane").GetPrim())
    UsdPhysics.CollisionAPI.Apply(UsdGeom.Cylinder.Define(stage, "/World/Cylinder").GetPrim())

    cfg = OvstageBackendCfg(populate_physics=populate_physics, defer_render_copies=defer_render_copies)
    with closing(OvstageBackend(cfg)) as backend:
        backend.clone_copies = [("/World/Prototype", ["/World/Copy"])]
        backend.clone_partitions = (
            (["/World/Copy"], "primvars:omni:scenePartition", ["env_1"]),
            (["/World/Copy/Lamp"], "omni:scenePartition", ["env_1"]),
        )
        backend.populate(stage.ExportToString())
        backend.complete_render_copies()

        def read(path, attribute):
            with backend.query([path]) as query:
                with backend.stage.read_attributes(
                    query, [backend.paths.intern_token(attribute)], ovstage.OrdinalRange.snapshot(backend.ordinal - 1)
                ) as result:
                    if not result:
                        return None
                    (group,) = result
                    column = group.attributes[0]
                    assert column.tensor_count == 1, (path, attribute)
                    return column.borrow_array(0).flatten()

        partition = backend.paths.intern_token("env_1").raw_id
        assert read("/World/Copy", "primvars:omni:scenePartition").item() == partition
        assert read("/World/Copy/Lamp", "omni:scenePartition").item() == partition
        np.testing.assert_allclose(read("/World/Copy/Other", "omni:xform"), np.eye(4).reshape(-1))
        if not populate_physics:
            for path in ("/World/Prototype/Other", "/World/Copy/Other"):
                assert read(path, "physxRigidBody:sleepThreshold") is None
            return

        assert read("/World/Prototype/Body", "user:note") is None
        assert read("/World/Copy/Body", "user:note") is None

        np.testing.assert_allclose(read("/", "usd-metadata:metersPerUnit"), [0.01])
        np.testing.assert_allclose(read("/", "usd-metadata:kilogramsPerUnit"), [0.001])
        np.testing.assert_allclose(read("/World/Scene", "physics:gravityMagnitude"), [981.0])
        np.testing.assert_allclose(read("/World/Scene", "physics:gravityDirection"), [0.0, -1.0, 0.0])
        np.testing.assert_allclose(read("/World/Scene", "physxScene:frictionOffsetThreshold"), [4.0])
        np.testing.assert_allclose(read("/World/Override", "physics:gravityMagnitude"), [12.0])
        np.testing.assert_allclose(read("/World/Override", "physics:gravityDirection"), [1.0, 0.0, 0.0])
        np.testing.assert_allclose(read("/World/Copy/Body", "physxRigidBody:sleepThreshold"), [50.0])
        np.testing.assert_allclose(read("/World/Copy/Other", "physxRigidBody:sleepThreshold"), [0.123])
        # OvPhysX 1.0 converts angular gains to per-radian units during population, before cloning.
        version = installed_version("ovphysx")
        stiffness = (
            np.rad2deg(stiffness_per_degree) if version is not None and version.major >= 1 else stiffness_per_degree
        )
        np.testing.assert_allclose(read("/World/Copy/Joint", "drive:angular:physics:stiffness"), [stiffness])
        np.testing.assert_allclose(
            read("/World/Copy/Joint", "physxJointAxis:angular:maxJointVelocity"), [np.finfo(np.float32).max]
        )
        np.testing.assert_allclose(
            read("/World/Copy/Joint", "physxDrivePerformanceEnvelope:angular:maxActuatorVelocity"),
            [np.finfo(np.float32).max],
        )
        np.testing.assert_allclose(read("/World/Plane", "physxCollision:contactOffset"), [2.0])
        np.testing.assert_allclose(read("/World/Cylinder", "physxConvexGeometry:margin"), [0.0])
        np.testing.assert_allclose(read("/World/Material", "physics:staticFriction"), [0.6])
        np.testing.assert_array_equal(
            read("/World/Copy/Body", "material:binding:physics"),
            [backend.paths.intern_path("/World/Material").raw_id],
        )
        np.testing.assert_array_equal(
            read("/World/Copy/Joint", "physics:body1"),
            [backend.paths.intern_path("/World/Copy/Other").raw_id],
        )


@pytest.mark.parametrize(
    "populate_physics, defer_render_copies", [(False, False), (True, True)], ids=["rendering", "deferred-physics"]
)
def test_population_places_populated_and_copied_environment_roots(
    populate_physics: bool, defer_render_copies: bool
) -> None:
    """Place environment roots from population and from copies, which receive their placement through the clone."""
    import numpy as np
    import ovstage
    from isaaclab_ov.stage import OvstageBackend, OvstageBackendCfg

    from pxr import Usd, UsdGeom

    stage = Usd.Stage.CreateInMemory()
    UsdGeom.Xform.Define(stage, "/World/Prototype")
    UsdGeom.Cube.Define(stage, "/World/Prototype/Body")

    cfg = OvstageBackendCfg(populate_physics=populate_physics, defer_render_copies=defer_render_copies)
    with closing(OvstageBackend(cfg)) as backend:
        backend.clone_copies = [("/World/Prototype", ["/World/Copy"])]
        backend.clone_env_paths = ["/World/Prototype", "/World/Copy"]
        backend.clone_positions = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
        backend.populate(stage.ExportToString())
        backend.complete_render_copies()

        token = backend.paths.intern_token("omni:xform")
        snapshot = ovstage.OrdinalRange.snapshot(backend.ordinal - 1)
        for path, position in zip(backend.clone_env_paths, backend.clone_positions, strict=True):
            placement = np.eye(4)
            placement[3, :3] = position
            with backend.query([path]) as query, backend.stage.read_attributes(query, [token], snapshot) as result:
                (group,) = result
                np.testing.assert_allclose(group.attributes[0].borrow_array(0).reshape(-1), placement.reshape(-1))


def test_ovphysx_cfg_does_not_register_unselected_backend_schemas(monkeypatch):
    """Creating an eager preset alternative leaves global USD plugins unchanged."""
    from isaaclab_ov.physics import OvPhysxCfg, OvPhysxManager

    calls = []
    monkeypatch.setattr(
        OvPhysxManager,
        "_ensure_physx_schemas_registered",
        classmethod(lambda cls: calls.append(cls)),
    )

    OvPhysxCfg()

    assert calls == []


def test_scene_data_binding_is_deferred_until_requested(manager):
    """Resolve both sets of paths once, in native order, while each query and read is live."""
    from contextlib import contextmanager

    from isaaclab_ov.physics.ovphysx_manager import OvPhysxSceneDataBackend
    from ovphysx.types import SimObjectType

    calls = []
    active = None
    expected_paths = ["/World/Body", "/World/Robot/Link"]

    def get_paths(kind):
        assert active == kind, "path dictionary used outside its read"
        return [expected_paths[0 if kind == SimObjectType.RIGID_BODY else 1]]

    dictionary = SimpleNamespace(get_path_strings=get_paths)

    @contextmanager
    def query(kind, *, metadata):
        calls.append(kind)
        yield kind
        assert active is None

    @contextmanager
    def read(kind, fields, *, host_blocking):
        nonlocal active
        assert fields == ["mass"] and host_blocking
        active = kind
        try:
            yield SimpleNamespace(groups=[SimpleNamespace(prim_list=kind)], dictionary=dictionary)
        finally:
            active = None

    def bind(*, prim_paths):
        assert prim_paths == expected_paths
        return SimpleNamespace(count=2, prim_paths=prim_paths)

    runtime = SimpleNamespace(create_tensor_binding=bind, query=query, read=read)
    native = SimpleNamespace(physx=runtime, rigid_body_view=None)
    backend = OvPhysxSceneDataBackend(manager)
    backend._defer_setup(native, "cpu", ())
    assert calls == []
    assert backend.transform_count == 2
    assert backend.transform_paths == expected_paths
    assert calls == [SimObjectType.RIGID_BODY, SimObjectType.ARTICULATION_LINK]
    assert backend.transform_count == 2
    assert len(calls) == 2


def test_transforms_read_native_buffer_only_when_dirty(manager):
    """One fused native binding fills the pose buffer directly and skips clean publications."""
    import isaaclab_ov.physics.ovphysx_manager as module
    import numpy as np

    from isaaclab.scene_data import SceneDataFormat, SceneDataProvider

    expected = np.array([[1, 2, 3, 0, 0, 0, 1], [4, 5, 6, 0, 0, 0, 1], [7, 8, 9, 0, 0, 0, 1]], dtype=np.float32)
    paths = ["/World/envs/env_0/Cart", "/World/envs/env_1/Cart", "/World/envs/env_0/Pole"]
    reads = []

    def read(dst):
        reads.append(dst.ptr)
        dst.assign(expected)

    native = SimpleNamespace(physx=None, rigid_body_view=SimpleNamespace(count=len(paths), prim_paths=paths, read=read))

    backend = module.OvPhysxSceneDataBackend(manager)
    publication = backend.transforms
    backend.setup(native, "cpu")
    assert backend.transforms is publication
    sdp = SceneDataProvider(backend)

    native = SceneDataFormat.Transform()
    assert sdp.get_transforms(native)
    assert backend.transform_count == len(paths)
    assert backend.transform_paths == paths
    assert reads == [native.transforms.ptr]
    np.testing.assert_array_equal(native.transforms.numpy(), expected)
    second_output = SceneDataFormat.Transform()
    assert sdp.get_transforms(second_output)
    assert second_output.transforms is native.transforms
    assert len(reads) == 1

    expected[:, 0] += 10
    backend.transforms_timestamp += 1
    assert sdp.get_transforms(second_output)
    assert second_output.transforms is native.transforms
    assert len(reads) == 2
    np.testing.assert_array_equal(native.transforms.numpy(), expected)

    backend.setup(SimpleNamespace(rigid_body_view=None), "cpu")
    assert backend.transforms is publication
    assert publication.transforms is None
    assert backend.transform_count == 0 and backend.transform_paths == []


def test_failed_rigid_read_is_retried(manager):
    """A read failure propagates rather than caching a partial or stale publication."""
    import warp as wp
    from isaaclab_ov.physics.ovphysx_manager import OvPhysxSceneDataBackend

    from isaaclab.scene_data import SceneDataFormat, SceneDataProvider

    def fail_read(dst):
        raise RuntimeError("simulated read failure")

    backend = OvPhysxSceneDataBackend(manager)
    backend._transforms.data.transforms = wp.empty(1, dtype=wp.transformf, device="cpu")
    backend.backend = SimpleNamespace(rigid_body_view=SimpleNamespace(read=fail_read))
    sdp = SceneDataProvider(backend)

    for _ in range(2):
        with pytest.raises(RuntimeError, match="simulated read failure"):
            sdp.get_transforms(SceneDataFormat.Transform())


@pytest.mark.parametrize("declared", [False, True])
def test_geometry_publication_distinguishes_undeclared_and_empty_scenes(manager, declared):
    """Native setup without a geometry declaration cannot publish an empty scene."""
    from isaaclab_ov.physics.ovphysx_manager import OvPhysxSceneDataBackend

    backend = OvPhysxSceneDataBackend(manager)
    native = SimpleNamespace(physx=None, rigid_body_view=SimpleNamespace(count=0))
    backend.setup(native, "cpu", () if declared else None)
    if declared:
        assert backend.get_geometry_batches() == []
        assert backend.native_geometry_formats == ()
        backend.setup(native, "cpu")
    with pytest.raises(RuntimeError, match="ClonePlan"):
        backend.get_geometry_batches()
    with pytest.raises(RuntimeError, match="ClonePlan"):
        _ = backend.native_geometry_formats


@pytest.mark.parametrize("node_padding", [0, 1])
def test_deformable_only_setup_publishes_declared_geometry(manager, node_padding):
    """Mixed native views fill declared geometry slices without a packing pass."""
    import isaaclab_ov.physics.ovphysx_manager as module
    import numpy as np
    import warp as wp
    from isaaclab_ov import tensor_types as TT

    from isaaclab.scene_data import SceneDataProvider
    from isaaclab.scene_data.deformable_discovery import DeformableStageEntry

    values = {"/Clones/slot_2/Asset": 2.0, "/Clones/slot_9/Asset": 9.0, "/Shared": 100.0}
    entries = [
        DeformableStageEntry(path, path + "/sim", path + "/vis", "volume" if path == "/Shared" else "surface", 4, 4)
        for path in values
    ]
    entries[-1].vertices = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.float32)
    entries[-1].indices = np.array([0, 1, 2, 3], dtype=np.int32)
    entries[-1].vis_vertices = np.array([[0.5, 0, 0], [0, 0.5, 0]], dtype=np.float32)
    entries[-1].vis_vertex_count = 2
    reads = []
    bindings = []

    class NativePhysX:
        def create_tensor_binding(self, *, prim_paths, tensor_type):
            bindings.append((prim_paths, tensor_type))
            nodes = 4 + node_padding

            def read(dst):
                data = np.array(
                    [np.arange(nodes * 3).reshape(nodes, 3) + values[path] for path in prim_paths],
                    dtype=np.float32,
                )
                wp.copy(dst, wp.array(data, dtype=wp.float32, device="cpu"))
                reads.append((dst.ptr, dst.size * wp.types.type_size_in_bytes(dst.dtype)))

            return SimpleNamespace(
                shape=(len(prim_paths), nodes, 3),
                count=len(prim_paths),
                dtype=SimpleNamespace(code=2, bits=32, lanes=1),
                read=read,
                destroy=lambda: None,
            )

    backend = module.OvPhysxSceneDataBackend(manager)
    native = SimpleNamespace(physx=NativePhysX(), rigid_body_view=SimpleNamespace(count=0))
    if node_padding:
        with pytest.raises(RuntimeError, match="node counts"):
            backend.setup(native, "cpu", entries)
        return
    backend.setup(native, "cpu", entries)

    assert {kind for _, kind in bindings} == {TT.SURFACE_DEFORMABLE_SIM_POSITION, TT.DEFORMABLE_SIM_NODAL_POSITION}
    provider = SceneDataProvider(backend)
    visual = provider.get_geometry_points()
    assert set(visual) == {path + "/vis" for path in values}
    assert reads[0][0] == visual["/Clones/slot_2/Asset/vis"].ptr
    assert reads[1][0] == reads[0][0] + reads[0][1]
    assert visual["/Clones/slot_9/Asset/vis"].ptr == reads[0][0] + 4 * wp.types.type_size_in_bytes(wp.vec3f)
    nodes = np.arange(12).reshape(4, 3)
    for path in ("/Clones/slot_2/Asset", "/Clones/slot_9/Asset"):
        np.testing.assert_array_equal(visual[path + "/vis"].numpy(), nodes + values[path])
    expected = (nodes[0] + nodes[[1, 2]]) / 2 + values["/Shared"]
    np.testing.assert_array_equal(visual["/Shared/vis"].numpy(), expected)
    assert provider.get_geometry_points() is visual
    assert len(reads) == len(bindings)
    values["/Shared"] += 1
    backend.geometry_timestamp += 1
    updated = provider.get_geometry_points()
    assert len(reads) == 2 * len(bindings)
    assert updated["/Shared/vis"] is visual["/Shared/vis"]
    np.testing.assert_array_equal(updated["/Shared/vis"].numpy(), expected + 1)
