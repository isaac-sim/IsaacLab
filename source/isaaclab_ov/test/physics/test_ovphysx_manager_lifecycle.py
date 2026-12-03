# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Regression tests for OVPhysX bootstrap and shutdown."""

from __future__ import annotations

import ast
import inspect
import json
import struct
import subprocess
import sys
import textwrap
from contextlib import closing, nullcontext
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from isaaclab.test.utils import DeviceScope, test_devices

pytestmark = pytest.mark.ov

pytest.importorskip("ovphysx.types", reason="ovphysx wheel not installed")

_CPU_DEVICES = test_devices(DeviceScope.CPU)
_CUDA_DEVICES = test_devices(DeviceScope.CUDA)


class _FakePhysXConfig:
    def __init__(self, num_threads=None, cooked_collider_cache_dir=None, carbonite_overrides=None):
        self.num_threads = num_threads
        self.cooked_collider_cache_dir = cooked_collider_cache_dir
        self.carbonite_overrides = carbonite_overrides or {}


class _FakePhysX:
    def __init__(self, active_cuda_gpus=None, config=None):
        self.active_cuda_gpus = active_cuda_gpus
        self.config = config


@pytest.fixture
def manager(monkeypatch):
    """Create a manager instance bound to a fake simulation and restore process-wide state after each test."""
    import isaaclab_ov.physics.ovphysx_manager as module
    from isaaclab_ov.physics import OvPhysxBackendCfg, OvPhysxCfg

    from isaaclab.sim import SimulationContext

    cfg = OvPhysxBackendCfg(device="cpu")
    manager = module.OvPhysxManager(OvPhysxCfg())
    sim = SimpleNamespace(_backend_registry=[], backend_manager=manager)
    sim.get_or_create_backend = SimulationContext.get_or_create_backend.__get__(sim)
    sim.get_backends = SimulationContext.get_backends.__get__(sim)
    sim.close_backend = SimulationContext.close_backend.__get__(sim)
    with monkeypatch.context() as construction:
        construction.setattr(module, "ovphysx", _fake_ovphysx_module(lambda: None))
        backend = sim.get_or_create_backend(cfg)
    manager._sim = sim
    manager.backend = backend
    monkeypatch.setattr(SimulationContext, "_instance", sim)
    monkeypatch.setattr(module.atexit, "register", lambda callback: None)
    monkeypatch.setattr(module.OvPhysxManager, "_physx_schemas_registered", False)
    return manager


@pytest.fixture
def manager_module(manager):
    """Import the manager module after binding a manager instance to a fake simulation."""
    import isaaclab_ov.physics.ovphysx_manager as module

    return module


def _fake_ovphysx_module(bootstrap):
    module = ModuleType("ovphysx")
    module.bootstrap = bootstrap
    module.PhysX = _FakePhysX
    module.PhysXConfig = _FakePhysXConfig
    module.GlobalConfigKey = SimpleNamespace(OVD_RECORDING_CAPABLE=object())
    module.get_global_config = lambda key: False

    def reject_write(key, value):
        pytest.fail("A matching native capability must not be written")

    module.set_global_config = reject_write
    return module


def test_initialize_defers_native_resource_until_warmup(monkeypatch, manager_module, manager):
    # Physics must not manage rendering consumers when rebuilding a shared stage.
    imports = (
        node.module
        for node in ast.walk(ast.parse(inspect.getsource(manager_module)))
        if isinstance(node, ast.ImportFrom) and node.module
    )
    assert not any(module.startswith("isaaclab_ov.renderers") for module in imports)
    sim = SimpleNamespace(
        cfg=SimpleNamespace(physics=None, device="cpu", gravity=(0.0, 0.0, -9.81)),
        stage=object(),
        _backend_registry=[],
        clone_contexts={},
    )
    monkeypatch.setattr(manager, "_ensure_physx_schemas_registered", lambda: None)
    monkeypatch.setattr(manager, "backend", None)

    manager.initialize(sim)

    assert not sim._backend_registry
    assert manager.get_physx_instance() is None
    assert not any(hasattr(manager, name) for name in ("_backend", "_physx", "_ovstage"))


@pytest.mark.parametrize(
    ("registered_names", "expected_paths"),
    [
        (["physxSchema"], ["/schemas/OmniUsdPhysicsDeformableSchema/resources"]),
        (["PhysxSchema", "OmniUsdPhysicsDeformableSchema"], []),
    ],
)
def test_schema_registration_skips_providers_already_supplied_by_host(
    monkeypatch, manager_module, registered_names, expected_paths
):
    schema_paths = [
        Path("/schemas/PhysxSchema/resources"),
        Path("/schemas/OmniUsdPhysicsDeformableSchema/resources"),
    ]
    monkeypatch.setattr(manager_module, "physx_schema_paths", lambda: schema_paths)
    host_registrations, ovstage_registrations = [], []
    monkeypatch.setattr(manager_module.ovstage.population, "register_usd_schemas", ovstage_registrations.append)
    monkeypatch.setattr(
        manager_module.importlib.util, "find_spec", lambda name: SimpleNamespace(origin="/schemas/newton/__init__.py")
    )

    class FakeRegistry:
        def GetAllPlugins(self):
            return [SimpleNamespace(name=name) for name in registered_names]

        def RegisterPlugins(self, paths):
            host_registrations.append(list(paths))

    monkeypatch.setattr(manager_module.Plug, "Registry", FakeRegistry)
    manager_module.OvPhysxManager._ensure_physx_schemas_registered()
    manager_module.OvPhysxManager._ensure_physx_schemas_registered()

    assert ovstage_registrations == [[str(path) for path in schema_paths], "/schemas/newton"]
    assert host_registrations == ([expected_paths] if expected_paths else [])


def test_registry_shares_native_cfg_without_replacing_pxr(monkeypatch, manager_module):
    from isaaclab_ov.physics import OvPhysxBackendCfg

    from isaaclab.sim import SimulationContext

    host_pxr = ModuleType("pxr")
    host_usd = ModuleType("pxr.Usd")
    bootstrap_calls = []

    monkeypatch.setitem(sys.modules, "pxr", host_pxr)
    monkeypatch.setitem(sys.modules, "pxr.Usd", host_usd)

    def bootstrap():
        bootstrap_calls.append(None)
        assert sys.modules["pxr"] is host_pxr
        assert sys.modules["pxr.Usd"] is host_usd

    monkeypatch.setattr(manager_module, "ovphysx", _fake_ovphysx_module(bootstrap))

    sim = SimpleNamespace(_backend_registry=[])
    sim.get_or_create_backend = SimulationContext.get_or_create_backend.__get__(sim)
    cfg = OvPhysxBackendCfg(device="cpu")
    first = sim.get_or_create_backend(cfg)
    shared = sim.get_or_create_backend(OvPhysxBackendCfg(device="cpu"))

    assert sys.modules["pxr"] is host_pxr
    assert sys.modules["pxr.Usd"] is host_usd
    assert bootstrap_calls == [None]
    assert shared is first


@pytest.mark.parametrize("stop_fails", [False, True])
def test_close_releases_runtime_after_stop_even_on_listener_failure(monkeypatch, manager, stop_fails):
    import isaaclab_ov.physics.ovphysx_manager as module

    from isaaclab.physics import PhysicsManager

    events = []
    unregistered = []

    def stop(self):
        events.append("stop")
        if stop_fails:
            raise ValueError("listener failure")

    monkeypatch.setattr(PhysicsManager, "close", stop)
    monkeypatch.setattr(manager.backend, "close", lambda: events.append("release"))
    monkeypatch.setattr(module.atexit, "unregister", unregistered.append)
    manager._atexit_registered = True

    with pytest.raises(ValueError, match="listener failure") if stop_fails else nullcontext():
        manager.close()

    assert events == ["stop", "release"]
    # A released manager drops its exit hook so it is not retained until process exit.
    assert unregistered == [manager._close_at_exit]
    assert not manager._atexit_registered


def test_atexit_cleanup_noops_after_explicit_close(monkeypatch, manager):
    manager.backend.physx = None
    monkeypatch.setattr(manager, "close", lambda: pytest.fail("unexpected close"))
    monkeypatch.setattr(manager.backend, "close", lambda: pytest.fail("unexpected release"))

    manager._close_at_exit()


def test_atexit_cleanup_logs_and_swallows_active_close_failure(monkeypatch, manager, caplog):
    events = []
    manager.backend.physx = object()

    def fail_close():
        events.append("close")
        raise RuntimeError("failure")

    monkeypatch.setattr(manager, "close", fail_close)
    monkeypatch.setattr(manager.backend, "close", lambda: events.append("release"))

    manager._close_at_exit()

    assert events == ["close"]
    assert "Failed to close OVPhysX during process exit." in caplog.text


@pytest.mark.parametrize("fails", [False, True])
def test_stage_reuse_drains_bindings_before_reset(monkeypatch, manager_module, manager, fails):
    events = []

    class FakePhysX:
        def attach_ovstage(self, stage, *, read_ordinal):
            events.append(("attach", stage, read_ordinal))
            return receipt

        def detach_ovstage(self):
            events.append("reset")
            return receipt

        def wait_task(self, task):
            assert task is receipt
            events.append(("wait", task))
            if fails:
                raise RuntimeError("detach failed")

    receipt = object()
    physx = FakePhysX()
    manager.backend.physx = physx
    monkeypatch.setattr(
        manager_module.OvPhysxView, "_close_all_for", lambda value: events.append(("close_views", value))
    )
    manager.backend.stage = object()
    manager.backend.rigid_body_view = SimpleNamespace(destroy=lambda: events.append("destroy_view"))
    scene = manager.backend.scene = SimpleNamespace(
        stage=object(),
        ordinal=2,
        reset=lambda: events.append("destroy_stage"),
        populate=lambda usda: events.append(("populate", usda)),
    )
    stage = manager.backend.stage
    with pytest.raises(RuntimeError, match="detach failed") if fails else nullcontext():
        manager.backend.load("#usda 1.0")
    assert events == ["destroy_view", ("close_views", physx), "reset", ("wait", receipt)] + (
        [] if fails else ["destroy_stage", ("populate", "#usda 1.0"), ("attach", scene.stage, 1)]
    ) + ([("wait", receipt)] if not fails else [])
    assert manager.backend.rigid_body_view is None
    assert manager.backend.stage is (stage if fails else scene.stage)


@pytest.mark.parametrize("failure", [None, "query", "write", "update"])
def test_set_gravity_writes_and_releases_ovstage_control_resources(monkeypatch, manager, failure):
    """Scene gravity updates must seal their ordinal and release resources on every path."""
    from isaaclab_ov.stage import OvstageBackend

    calls = []
    task = object()

    class FakePathDictionary:
        def create_path_list_from_strings(self, paths):
            calls.append(("paths", paths))
            return "physics-scene-paths"

        def destroy_path_list(self, paths):
            calls.append(("destroy_paths", paths))

    class FakeQuery:
        def __enter__(self):
            return "physics-scene-query"

        def __exit__(self, exc_type, exc_value, traceback):
            calls.append(("release_query", "physics-scene-query"))

    class FakeStage:
        def query_from_path_list(self, paths):
            calls.append(("query", paths))
            if failure == "query":
                raise RuntimeError("query failed")
            return FakeQuery()

        def write_attribute(self, query, attribute, ordinal, tensors, *, is_array):
            calls.append(("write", query, attribute, ordinal, tensors.tolist(), is_array))
            if failure == "write":
                raise RuntimeError("write failed")
            return SimpleNamespace(wait=lambda: None)

        def advance_write_floor(self, *, ordinal):
            calls.append(("seal", ordinal))
            return SimpleNamespace(wait=lambda: None)

    class FakePhysX:
        def update_from_ovstage(self, start_ordinal, end_ordinal):
            calls.append(("update", start_ordinal, end_ordinal))
            return task

        def wait_task(self, receipt):
            assert receipt is task
            calls.append(("wait", receipt))
            if failure == "update":
                raise RuntimeError("update failed")

    scene = OvstageBackend.__new__(OvstageBackend)
    scene.stage = manager.backend.stage = FakeStage()
    scene.paths = FakePathDictionary()
    scene.ordinal = 2
    manager.backend.scene = scene
    manager.backend.physx = FakePhysX()
    monkeypatch.setattr(
        manager,
        "_sim",
        SimpleNamespace(cfg=SimpleNamespace(physics_prim_path="/World/physicsScene", gravity=(0.0, 0.0, -9.81))),
    )
    monkeypatch.setattr(manager, "_gravity", (0.0, 0.0, -9.81))
    if failure is None:
        manager.set_gravity((0.0, 0.0, -3.72))
        expected_calls = [
            ("paths", ["/World/physicsScene"]),
            ("query", "physics-scene-paths"),
            ("write", "physics-scene-query", "physics:gravityDirection", 3, [[0.0, 0.0, -1.0]], False),
            ("write", "physics-scene-query", "physics:gravityMagnitude", 3, [pytest.approx(3.72)], False),
            ("seal", 3),
            ("update", 3, 3),
            ("wait", task),
            ("release_query", "physics-scene-query"),
            ("destroy_paths", "physics-scene-paths"),
        ]
    else:
        with pytest.raises(RuntimeError, match=f"{failure} failed"):
            manager.set_gravity((0.0, 0.0, -3.72))
        expected_calls = [("paths", ["/World/physicsScene"]), ("query", "physics-scene-paths")]
        if failure in ("write", "update"):
            expected_calls.append(
                ("write", "physics-scene-query", "physics:gravityDirection", 3, [[0.0, 0.0, -1.0]], False)
            )
            if failure == "update":
                expected_calls.extend(
                    [
                        ("write", "physics-scene-query", "physics:gravityMagnitude", 3, [pytest.approx(3.72)], False),
                        ("seal", 3),
                        ("update", 3, 3),
                        ("wait", task),
                    ]
                )
            expected_calls.append(("release_query", "physics-scene-query"))
        expected_calls.append(("destroy_paths", "physics-scene-paths"))
    assert calls == [("seal", 2), *expected_calls]
    expected_gravity = (0.0, 0.0, -3.72) if failure is None else (0.0, 0.0, -9.81)
    assert manager.get_gravity() == pytest.approx(expected_gravity)
    assert manager._sim.cfg.gravity == (0.0, 0.0, -9.81)


def _retained_binding_script() -> str:
    return textwrap.dedent(
        """
        import atexit
        import gc
        import sys

        import warp as wp

        def report_unraisable(unraisable):
            print("ATEXIT_UNRAISABLE", repr(unraisable.exc_value), flush=True)

        sys.unraisablehook = report_unraisable
        atexit.register(lambda: print("NORMAL_ATEXIT", flush=True))
        wp.init()

        import isaaclab.sim as sim_utils
        from isaaclab.physics import PhysicsEvent
        from isaaclab.sim import SimulationCfg, SimulationContext
        from isaaclab_ov.physics import OvPhysxCfg, OvPhysxManager
        from isaaclab_ov.sim.views import OvPhysxView

        sim = SimulationContext(SimulationCfg(physics=OvPhysxCfg(), device="cpu", dt=1.0 / 60.0))
        assert isinstance(sim.backend_manager, OvPhysxManager)
        sim.backend_manager.register_callback(
            lambda _payload: print("OVPHYSX_STOP", flush=True),
            PhysicsEvent.STOP,
            wrap_weak_ref=False,
        )
        cube_cfg = sim_utils.CuboidCfg(
            size=(0.5, 0.5, 0.5),
            rigid_props=sim_utils.RigidBodyBaseCfg(),
            collision_props=sim_utils.CollisionBaseCfg(),
        )
        cube_cfg.func("/World/Cube", cube_cfg, translation=(0.0, 0.0, 1.0))
        sim.reset()

        view = OvPhysxView(sim.backend_manager.get_physx_instance(), pattern="/World/Cube", device="cpu")
        binding = view.binding_for("rigid_body_pose")
        buffer = wp.zeros(tuple(binding.shape), dtype=wp.float32, device="cpu")
        binding.read(buffer)
        del view
        gc.collect()

        RETAINED = (sim, binding, buffer)
        """
    )


def _device_sequence_script(devices: tuple[str, ...]) -> str:
    return f"DEVICES = {devices!r}\n" + textwrap.dedent(
        """
        import torch
        from ovphysx.dlpack import DLDeviceType

        import isaaclab.sim as sim_utils
        from isaaclab.assets import RigidObjectCfg
        from isaaclab.sim import SimulationCfg, build_simulation_context
        from isaaclab_ov import tensor_types as TT
        from isaaclab_ov.assets import RigidObject
        from isaaclab_ov.physics import OvPhysxCfg

        def drop_cube(device):
            sim_cfg = SimulationCfg(physics=OvPhysxCfg(), device=device, dt=1.0 / 60.0)
            with build_simulation_context(device=device, sim_cfg=sim_cfg) as sim:
                cube = RigidObject(
                    RigidObjectCfg(
                        prim_path="/World/Cube",
                        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, 2.0)),
                        spawn=sim_utils.CuboidCfg(
                            size=(0.5, 0.5, 0.5),
                            rigid_props=sim_utils.RigidBodyBaseCfg(),
                            mass_props=sim_utils.MassPropertiesCfg(mass=1.0),
                            collision_props=sim_utils.CollisionBaseCfg(),
                        ),
                    )
                )
                sim.reset()

                # A CPU scene after a CUDA scene must not inherit its DirectGPU state bindings.
                native_device = cube.root_view.binding_for(TT.RIGID_BODY_POSE).native_device
                expected_type = DLDeviceType.kDLCUDA if device.startswith("cuda") else DLDeviceType.kDLCPU
                assert native_device.device_type.value == expected_type, (device, str(native_device))

                root_pose = cube.data.root_link_pose_w.torch.clone()
                assert root_pose.device == torch.device(device)
                root_pose[:, 0] = 0.25
                cube.write_root_link_pose_to_sim_index(root_pose=root_pose)
                cube.update(sim.get_physics_dt())
                torch.testing.assert_close(cube.data.root_link_pose_w.torch, root_pose)

                heights = []
                for _ in range(10):
                    sim.step()
                    cube.update(sim.get_physics_dt())
                    heights.append(cube.data.root_link_pose_w.torch[0, 2].item())
                return heights

        trajectories = {}
        for device in DEVICES:
            heights = drop_cube(device)
            assert all(later < earlier for earlier, later in zip([2.0] + heights, heights)), (device, heights)
            # A device's scene is reproducible regardless of the scenes that ran before it.
            assert trajectories.setdefault(device, heights) == heights, (device, trajectories[device], heights)
        print("DEVICE_SEQUENCE_OK", flush=True)
        """
    )


def _run_child(script: str) -> tuple[subprocess.CompletedProcess[str], str]:
    completed = subprocess.run(
        [sys.executable, "-c", script],
        text=True,
        capture_output=True,
        timeout=120,
        check=False,
    )
    return completed, completed.stdout + completed.stderr


def _assert_no_atexit_errors(output: str) -> None:
    assert "ATEXIT_UNRAISABLE" not in output, output[-8000:]
    assert "Exception ignored in atexit callback" not in output, output[-8000:]
    assert "Error in atexit._run_exitfuncs" not in output, output[-8000:]


def _run_ovd_child(tmp_path: Path, checks: str) -> None:
    setup = textwrap.dedent(
        """
        from pathlib import Path

        import ovphysx
        from pxr import UsdGeom, UsdPhysics

        from isaaclab.sim import SimulationCfg, build_simulation_context
        from isaaclab_ov.physics import OvPhysxCfg

        def add_cube(sim):
            cube = UsdGeom.Cube.Define(sim.stage, "/World/Cube")
            cube.AddTranslateOp().Set((0.0, 0.0, 2.0))
            UsdPhysics.RigidBodyAPI.Apply(cube.GetPrim())
            UsdPhysics.CollisionAPI.Apply(cube.GetPrim())

        def disable_check(physx, capture):
            try:
                physx.start_recording(ovphysx.OmniPvdDestination.file(str(capture)))
            except RuntimeError as exc:
                assert "INVALID_STATE" in str(exc) and "OVD_RECORDING_CAPABLE" in str(exc), exc
            else:
                physx.stop_recording()
                raise AssertionError("A default Isaac Lab context recorded after a native SDK opt-in")
            assert not physx.is_recording() and not capture.exists()

        ovphysx.bootstrap()
        key = ovphysx.GlobalConfigKey.OVD_RECORDING_CAPABLE
        initial = ovphysx.get_global_config(key)
        """
    )
    script = setup + f"\noutput = Path({str(tmp_path)!r})\n" + textwrap.dedent(checks)
    completed, output = _run_child(script)
    assert completed.returncode == 0, output[-8000:]
    _assert_no_atexit_errors(output)


def _read_recorded_cube_heights(capture: Path) -> list[tuple[int, float]]:
    """Read fresh cube poses in completed frames of the single-scene test capture."""
    # The pinned OVPhysX wheel writes OmniPVD 0.4.0 without shipping a reader.
    # Command layouts follow PhysX's OmniPvdReaderImpl.cpp at tag ovphysx-0.8.0.
    with capture.open("rb") as stream:

        def read(size: int) -> bytes:
            data = stream.read(size)
            assert len(data) == size, f"Truncated OVD record in {capture}"
            return data

        def unpack(fmt: str) -> tuple:
            layout = struct.Struct(f"<{fmt}")
            return layout.unpack(read(layout.size))

        def read_name() -> bytes:
            (size,) = unpack("H")
            return read(size)

        assert unpack("III") == (0, 4, 0), "Expected an OmniPVD 0.4.0 stream"
        classes = {}
        attributes = {}
        dynamic_objects = set()
        scene = None
        cube = None
        frame = None
        height = None
        samples = []
        for opcode in iter(lambda: stream.read(1), b""):
            match opcode[0]:
                case 1:  # Register class
                    class_id, _ = unpack("II")
                    classes[class_id] = read_name()
                case 3:  # Register typed attribute
                    class_id, attribute, datatype, elements = unpack("IIHI")
                    attributes[attribute] = (classes[class_id], read_name(), datatype, elements)
                case 4 | 5:  # Register class or list attribute
                    read(12 if opcode[0] == 4 else 10)
                    read_name()
                case 6 | 7 | 8:  # Set an attribute or edit a list attribute
                    context, obj, depth = unpack("QQB")
                    handles = unpack(f"{depth}I")
                    (size,) = unpack("I")
                    data = read(size)
                    key = (context, obj)
                    if opcode[0] != 6 or depth != 1 or key not in dynamic_objects:
                        continue
                    attribute = attributes.get(handles[0])
                    if attribute == (b"PxActor", b"name", 10, 1) and data.rstrip(b"\x00") == b"/World/Cube":
                        assert cube is None or cube == key, "Expected one recorded cube"
                        cube = key
                    elif key == cube and frame is not None and attribute == (b"PxRigidActor", b"globalPose", 8, 7):
                        # PxTransform stores the quaternion followed by the XYZ position.
                        height = struct.unpack("<7f", data)[-1]
                case 9:  # Create object
                    context, class_id, obj = unpack("QIQ")
                    read_name()
                    if classes[class_id] == b"PxScene":
                        assert scene is None, "Expected a single scene"
                        scene = obj
                    elif classes[class_id] == b"PxRigidDynamic":
                        dynamic_objects.add((context, obj))
                case 10:  # Destroy object
                    dynamic_objects.discard(unpack("QQ"))
                case 11:  # Start frame
                    context, timestamp = unpack("QQ")
                    assert context == scene and frame is None, "Expected one open scene frame at a time"
                    frame = timestamp
                    height = None
                case 12:  # Stop frame
                    context, timestamp = unpack("QQ")
                    assert context == scene and frame is not None and timestamp >= frame, "Unmatched scene frame"
                    if height is not None:
                        samples.append((frame, height))
                    frame = None
                case 13:  # Record message
                    read(8)
                    read_name()
                    read_name()
                    read(12)
                case other:
                    raise AssertionError(f"Unexpected OVD 0.4.0 command {other} in {capture}")
        # The SDK can leave an empty frame open after the final completed step.
        assert cube is not None, "Expected the existing /World/Cube rigid body"
        return samples


@pytest.mark.kitless
@pytest.mark.integration
@pytest.mark.skipif(not _CPU_DEVICES, reason="Requires a selected CPU test device")
def test_default_ovd_capability_overrides_unfrozen_native_opt_in(tmp_path):
    """A default Lab job must leave late recording disabled with a pre-set native key."""
    _run_ovd_child(
        tmp_path,
        """
        try:
            ovphysx.set_global_config(key, True)
            physics = OvPhysxCfg(cooked_collider_cache_dir=str(output / "cache"))
            with build_simulation_context(sim_cfg=SimulationCfg(device="cpu", physics=physics)) as sim:
                add_cube(sim)
                sim.reset()
                sim.step(render=False)
                disable_check(sim.backend_manager.get_physx_instance(), output / "unexpected.ovd")
        finally:
            ovphysx.set_global_config(key, initial)
        """,
    )


@pytest.mark.kitless
@pytest.mark.integration
@pytest.mark.skipif(not _CPU_DEVICES, reason="Requires a selected CPU test device")
def test_ovd_recording_lifecycle_and_conflicting_owner(tmp_path: Path) -> None:
    """Record on a live shared stage, retain the native owner, and restore the default."""
    _run_ovd_child(
        tmp_path,
        """
        import json
        from contextlib import closing
        from unittest.mock import patch

        from isaaclab_ov.physics import OvPhysxBackendCfg
        from isaaclab_ov.physics.ovphysx_manager import OvPhysxBackend
        from isaaclab_ov.sim.views import OvPhysxView
        from isaaclab_ov.stage import OvstageBackendCfg

        def start(physx, label):
            capture = output / f"{label}.ovd"
            assert not capture.exists() and not physx.is_recording()
            physx.start_recording(ovphysx.OmniPvdDestination.file(str(capture)))
            assert physx.is_recording()
            return capture

        cache = str(output / "cache")
        try:
            physics = OvPhysxCfg(ovd_recording_capable=True, cooked_collider_cache_dir=cache)
            with build_simulation_context(sim_cfg=SimulationCfg(device="cpu", physics=physics)) as sim:
                manager = sim.backend_manager
                assert manager.get_physx_instance() is None
                shared = sim.get_or_create_backend(OvstageBackendCfg(populate_physics=True))
                add_cube(sim)
                sim.reset()
                physx = manager.get_physx_instance()
                assert manager.backend.scene is shared
                sim.step(render=False)
                assert not list(output.glob("*.ovd"))

                conflicting = OvPhysxBackendCfg(device="cpu", cooked_collider_cache_dir=cache)
                with patch.object(ovphysx, "PhysX", wraps=ovphysx.PhysX) as constructor:
                    try:
                        sim.get_or_create_backend(conflicting)
                    except RuntimeError as exc:
                        assert "ovd_recording_capable" in str(exc)
                        assert "False" in str(exc) and "True" in str(exc)
                        assert isinstance(exc.__cause__, RuntimeError), exc.__cause__
                    else:
                        raise AssertionError("A conflicting request started while a capable native owner was live")
                    constructor.assert_not_called()
                assert sim.get_backends(OvPhysxBackendCfg) == (manager.backend,)

                with closing(OvPhysxView(physx, pattern="/World/Cube", device="cpu")) as view:
                    first = start(physx, "first")
                    heights = []
                    for _ in range(3):
                        sim.step(render=False)
                        heights.append(float(view.get_attribute("rigid_body_pose").numpy()[0, 2]))
                    physx.stop_recording()
                assert not physx.is_recording() and first.stat().st_size > 0
                (output / "first-heights.json").write_text(json.dumps(heights), encoding="utf-8")
                t = manager.get_simulation_time()
                sim.step(render=False)
                assert manager.get_simulation_time() > t and manager.get_physx_instance() is physx

                rewarmed = start(physx, "rewarmed")
                sim.step(render=False)
                manager._warmup_done = False
                sim.reset()
                assert manager.get_physx_instance() is physx
                assert not physx.is_recording() and rewarmed.stat().st_size > 0
                t = manager.get_simulation_time()
                sim.step(render=False)
                assert manager.get_simulation_time() > t

                closed = start(physx, "closed")
                sim.step(render=False)
            assert closed.stat().st_size > 0

            physics = OvPhysxCfg(cooked_collider_cache_dir=cache)
            with build_simulation_context(sim_cfg=SimulationCfg(device="cpu", physics=physics)) as sim:
                add_cube(sim)
                sim.reset()
                sim.step(render=False)
                disable_check(sim.backend_manager.get_physx_instance(), output / "after-close.ovd")

            # A live instance freezes the startup key even before any stage attaches.
            native_owner = ovphysx.PhysX()
            try:
                with closing(OvPhysxBackend(conflicting)) as peer:
                    assert peer.physx.handle != native_owner.handle
            finally:
                native_owner.destroy()
        finally:
            ovphysx.set_global_config(key, initial)
        """,
    )
    samples = _read_recorded_cube_heights(tmp_path / "first.ovd")
    live_heights = json.loads((tmp_path / "first-heights.json").read_text(encoding="utf-8"))
    assert len(samples) == len(live_heights) > 1, "Expected a recorded cube pose for each captured step"
    frames, recorded_heights = zip(*samples)
    assert all(later > earlier for earlier, later in zip(frames, frames[1:]))
    assert recorded_heights[-1] < recorded_heights[0], "Expected the cube to fall during recording"
    assert recorded_heights == pytest.approx(live_heights, abs=1e-5, rel=0)


@pytest.mark.parametrize(("query_fails", "cleanup_fails"), [(False, False), (True, False), (False, True)])
def test_ovd_constructor_releases_candidate_after_failed_readback(
    monkeypatch, manager_module, query_fails, cleanup_fails
):
    """A backend with failed startup verification cannot escape into the registry."""
    from isaaclab_ov.physics import OvPhysxBackendCfg

    from isaaclab.sim import SimulationContext

    candidates = []

    class Candidate(_FakePhysX):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self.cleanup_attempted = False
            candidates.append(self)

        def destroy(self):
            self.cleanup_attempted = True
            if cleanup_fails:
                raise RuntimeError("Native teardown still busy")

    def configured_value(key):
        if candidates and query_fails:
            raise RuntimeError("Native query failed")
        return False

    native = _fake_ovphysx_module(lambda: None)
    native.PhysX = Candidate
    native.get_global_config = configured_value
    native.set_global_config = lambda key, value: None
    monkeypatch.setattr(manager_module, "ovphysx", native)
    sim = SimpleNamespace(_backend_registry=[])
    cfg = OvPhysxBackendCfg(device="cpu", ovd_recording_capable=True)
    with pytest.raises(RuntimeError, match="ovd_recording_capable") as error:
        SimulationContext.get_or_create_backend(sim, cfg)

    assert not sim._backend_registry
    assert len(candidates) == 1 and candidates[0].cleanup_attempted
    if cleanup_fails:
        assert "Native teardown still busy" in str(error.value.__cause__)
        assert any("new process" in note for note in error.value.__notes__)


def test_ovd_capability_preserves_positional_determinism():
    """Existing positional construction leaves recording capability off."""
    from isaaclab_ov.physics import OvPhysxCfg

    defaults = OvPhysxCfg()
    args = (
        defaults.class_type,
        defaults.launcher_type,
        defaults.mesh_variant_source_root,
        defaults.deterministic,
        defaults.legacy_joint_friction_replacements,
        defaults.cooked_collider_cache_dir,
        True,
    )

    cfg = OvPhysxCfg(*args)
    assert cfg.enable_enhanced_determinism is True
    assert cfg.ovd_recording_capable is False
    assert OvPhysxCfg(*args, ovd_recording_capable=True).ovd_recording_capable is True


def test_ovd_capability_requires_bool_before_native_startup(monkeypatch, manager_module):
    """Non-bools, including integers and other boolean-like types, never reach the SDK."""
    import numpy as np
    from isaaclab_ov.physics import OvPhysxBackendCfg

    def native_call(*args, **kwargs):
        pytest.fail("Invalid Lab capability reached the native API")

    native = _fake_ovphysx_module(native_call)
    native.PhysX = native_call
    native.get_global_config = native_call
    native.set_global_config = native_call
    monkeypatch.setattr(manager_module, "ovphysx", native)
    for value in (0, 1, "false", None, np.bool_(True)):
        cfg = OvPhysxBackendCfg(device="cpu", ovd_recording_capable=value)
        with pytest.raises(TypeError, match="ovd_recording_capable.*bool"):
            manager_module.OvPhysxBackend(cfg)


def test_retained_binding_preserves_uncaught_failure_exit_status():
    script = _retained_binding_script() + '\nraise RuntimeError("EXPECTED_CHILD_FAILURE")\n'

    completed, output = _run_child(script)

    assert completed.returncode == 1, output[-8000:]
    assert "EXPECTED_CHILD_FAILURE" in output, output[-8000:]
    assert "NORMAL_ATEXIT" in output, output[-8000:]
    assert "OVPHYSX_STOP" in output, output[-8000:]
    _assert_no_atexit_errors(output)


@pytest.mark.kitless
@pytest.mark.parametrize(
    ("device", "rate", "override", "expected"),
    [("cpu", 60, None, True), ("gpu", 120, None, True), ("gpu", 120, False, False), ("cpu", 60, True, True)],
)
def test_scene_settings(monkeypatch, manager, device, rate, override, expected):
    """The simulation timestep, scene queries, and TGS force settings reach the native scene."""
    from isaaclab_ov.physics.ovphysx_manager_cfg import OvPhysxCfg

    from pxr import Usd

    cfg = OvPhysxCfg(
        solver_type=0 if device == "cpu" else 1,
        min_position_iteration_count=2,
        max_position_iteration_count=192,
        min_velocity_iteration_count=1,
        max_velocity_iteration_count=8,
        friction_offset_threshold=0.01,
        gpu_max_num_partitions=1,
    )
    if override is not None:
        cfg.enable_external_forces_every_iteration = override
    assert cfg.enable_external_forces_every_iteration is expected
    sim_cfg = SimpleNamespace(dt=1.0 / rate, enable_scene_query_support=device == "gpu")
    monkeypatch.setattr(manager, "_sim", SimpleNamespace(cfg=sim_cfg))
    stage = Usd.Stage.CreateInMemory()
    prim = stage.DefinePrim("/World/PhysicsScene", "PhysicsScene")
    manager._configure_physx_scene_prim(prim, cfg, device)
    assert prim.GetAttribute("physxScene:enableExternalForcesEveryIteration").Get() is expected
    assert prim.GetAttribute("physxScene:timeStepsPerSecond").Get() == rate
    assert prim.GetAttribute("physxScene:enableSceneQuerySupport").Get() is sim_cfg.enable_scene_query_support
    if override is None:
        assert prim.GetAttribute("physxScene:solverType").Get() == ("PGS" if device == "cpu" else "TGS")
        assert prim.GetAttribute("physxScene:minPositionIterationCount").Get() == 2
        assert prim.GetAttribute("physxScene:maxPositionIterationCount").Get() == 192
        assert prim.GetAttribute("physxScene:minVelocityIterationCount").Get() == 1
        assert prim.GetAttribute("physxScene:maxVelocityIterationCount").Get() == 8
        assert prim.GetAttribute("physxScene:frictionOffsetThreshold").Get() == pytest.approx(0.01)
        if device == "gpu":
            assert prim.GetAttribute("physxScene:gpuMaxNumPartitions").Get() == 1
        else:
            assert not prim.GetAttribute("physxScene:gpuMaxNumPartitions").HasAuthoredValue()


@pytest.mark.kitless
def test_scene_contact_settings_are_authored_only_when_selected(monkeypatch, manager):
    """Optional contact tuning reaches the scene prim; unset fields keep the stage value."""
    from isaaclab_ov.physics.ovphysx_manager_cfg import OvPhysxCfg

    from pxr import Usd

    monkeypatch.setattr(
        manager, "_sim", SimpleNamespace(cfg=SimpleNamespace(dt=1.0 / 60.0, enable_scene_query_support=False))
    )
    stage = Usd.Stage.CreateInMemory()
    default_prim = stage.DefinePrim("/World/DefaultScene", "PhysicsScene")
    # Contact settings are authored the same way on every device, so one device covers them.
    manager._configure_physx_scene_prim(default_prim, OvPhysxCfg(), "cpu")
    for attr in (
        "bounceThreshold",
        "frictionCorrelationDistance",
        "solveArticulationContactLast",
        "solverType",
        "minPositionIterationCount",
        "maxPositionIterationCount",
        "minVelocityIterationCount",
        "maxVelocityIterationCount",
        "frictionOffsetThreshold",
        "gpuMaxNumPartitions",
    ):
        assert not default_prim.GetAttribute(f"physxScene:{attr}").HasAuthoredValue()
    prim = stage.DefinePrim("/World/PhysicsScene", "PhysicsScene")
    cfg = OvPhysxCfg(
        bounce_threshold_velocity=0.01, friction_correlation_distance=0.00625, solve_articulation_contact_last=True
    )
    manager._configure_physx_scene_prim(prim, cfg, "cpu")
    assert prim.GetAttribute("physxScene:bounceThreshold").Get() == pytest.approx(0.01)
    assert prim.GetAttribute("physxScene:frictionCorrelationDistance").Get() == pytest.approx(0.00625)
    assert prim.GetAttribute("physxScene:solveArticulationContactLast").Get() is True


@pytest.mark.parametrize(("device", "gpu_dynamics", "broadphase"), [("cpu", False, "MBP"), ("gpu", True, "GPU")])
def test_scenes_author_device_dynamics_and_broadphase(monkeypatch, manager, device, gpu_dynamics, broadphase):
    """Every physics scene selects the simulation device, since CPU and GPU scenes share one process."""
    from isaaclab_ov.physics.ovphysx_manager_cfg import OvPhysxCfg

    from pxr import Sdf, Usd, UsdPhysics

    monkeypatch.setattr(
        manager, "_sim", SimpleNamespace(cfg=SimpleNamespace(dt=1.0 / 60.0, enable_scene_query_support=False))
    )
    stage = Usd.Stage.CreateInMemory()
    UsdPhysics.Scene.Define(stage, "/World/PhysicsScene")
    # An asset's own scene, authored for the other device.
    asset_scene = UsdPhysics.Scene.Define(stage, "/World/Asset/PhysicsScene").GetPrim()
    asset_scene.CreateAttribute("physxScene:enableGPUDynamics", Sdf.ValueTypeNames.Bool).Set(not gpu_dynamics)
    manager._configure_physics_scenes(stage, "/World/PhysicsScene", OvPhysxCfg(), device)
    for path in ("/World/PhysicsScene", "/World/Asset/PhysicsScene"):
        prim = stage.GetPrimAtPath(path)
        assert "PhysxSceneAPI" in prim.GetMetadata("apiSchemas").GetAddedOrExplicitItems()
        assert prim.GetAttribute("physxScene:enableGPUDynamics").Get() is gpu_dynamics
        assert prim.GetAttribute("physxScene:broadphaseType").Get() == broadphase


def test_construct_physx_forwards_cooked_collider_cache_dir(monkeypatch, manager_module, tmp_path):
    """Configured, default, and unset cache directories reach ``PhysXConfig`` unchanged."""
    from isaaclab_ov.physics.ovphysx_manager_cfg import DEFAULT_COOKED_COLLIDER_CACHE_DIR, OvPhysxBackendCfg, OvPhysxCfg

    monkeypatch.setattr(manager_module, "ovphysx", _fake_ovphysx_module(lambda: None))

    assert OvPhysxCfg().cooked_collider_cache_dir == DEFAULT_COOKED_COLLIDER_CACHE_DIR
    for cache_dir in (DEFAULT_COOKED_COLLIDER_CACHE_DIR, str(tmp_path / "configured_cache"), None):
        backend = manager_module.OvPhysxBackend(OvPhysxBackendCfg(device="cpu", cooked_collider_cache_dir=cache_dir))
        assert backend.physx.config.cooked_collider_cache_dir == cache_dir


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX ownership and mode semantics")
def test_default_cache_dir_is_created_owner_only(manager_module, tmp_path, monkeypatch):
    """The default directory is created ``0o700`` so another user cannot pre-own or read it."""
    import stat

    target = tmp_path / "ovphysx_derived_data_cache_1000"
    monkeypatch.setattr(manager_module, "DEFAULT_COOKED_COLLIDER_CACHE_DIR", str(target))

    assert manager_module._prepare_default_cache_dir(str(target)) == str(target)
    assert stat.S_IMODE(target.stat().st_mode) == 0o700


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX ownership and mode semantics")
def test_default_cache_dir_rejects_a_planted_symlink(manager_module, tmp_path, monkeypatch):
    """A symlink planted at the predictable path is refused instead of written through."""
    victim = tmp_path / "victim"
    victim.mkdir()
    target = tmp_path / "ovphysx_derived_data_cache_1000"
    target.symlink_to(victim)
    monkeypatch.setattr(manager_module, "DEFAULT_COOKED_COLLIDER_CACHE_DIR", str(target))

    with pytest.raises(RuntimeError, match="symlink"):
        manager_module._prepare_default_cache_dir(str(target))


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX ownership and mode semantics")
def test_default_cache_dir_rejects_a_directory_owned_by_another_user(manager_module, tmp_path, monkeypatch):
    """A pre-existing directory this user does not own is refused."""
    import os as _os

    target = tmp_path / "ovphysx_derived_data_cache_1000"
    target.mkdir(mode=0o700)
    monkeypatch.setattr(manager_module, "DEFAULT_COOKED_COLLIDER_CACHE_DIR", str(target))
    monkeypatch.setattr(_os, "getuid", lambda: _os.stat(target).st_uid + 1)

    with pytest.raises(RuntimeError, match="owned"):
        manager_module._prepare_default_cache_dir(str(target))


@pytest.mark.kitless
@pytest.mark.integration
@pytest.mark.parametrize("device", _CPU_DEVICES)
def test_shared_cpu_stage_materializes_clone_worlds(monkeypatch, device):
    """A shared CPU stage imports every world with its placement instead of using native clones."""
    import numpy as np
    import ovphysx
    import warp as wp
    from isaaclab_ov.cloner import ovphysx_replicate
    from isaaclab_ov.physics import OvPhysxCfg
    from isaaclab_ov.sim.views import OvPhysxView
    from isaaclab_ov.stage import OvstageBackendCfg

    from pxr import UsdGeom, UsdPhysics

    from isaaclab.sim import SimulationCfg, build_simulation_context

    def reject_native_clone(*args, **kwargs):
        pytest.fail("CPU worlds must be imported through USD, not native-cloned")

    monkeypatch.setattr(ovphysx.PhysX, "clone", reject_native_clone)
    cfg = SimulationCfg(physics=OvPhysxCfg(), device=device, gravity=(0.0, 0.0, 0.0))
    with build_simulation_context(sim_cfg=cfg) as sim:
        source = "/World/envs/env_0/Cube"
        cube = UsdGeom.Cube.Define(sim.stage, source)
        cube.AddTranslateOp().Set((0.0, 0.0, 1.0))
        UsdPhysics.RigidBodyAPI.Apply(cube.GetPrim())
        UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
        ovphysx_replicate(
            sim.stage,
            sources=[source],
            destinations=["/World/envs/env_{}/Cube"],
            env_ids=np.array([0, 1]),
            mapping=np.array([[True, True]]),
            positions=np.array([[0.0, 0.0, 0.0], [5.0, 0.0, 0.0]]),
        )
        shared = sim.get_or_create_backend(OvstageBackendCfg(populate_physics=True, defer_render_copies=True))
        shared.clone_copies = [(source, [source, "/World/envs/env_1/Cube"])]
        sim.reset()

        with closing(
            OvPhysxView(
                sim.backend_manager.get_physx_instance(), prim_paths=[source, "/World/envs/env_1/Cube"], device=device
            )
        ) as view:
            binding = view.binding_for("rigid_body_pose")
            poses = wp.zeros(tuple(binding.shape), dtype=wp.float32, device=device)
            binding.read(poses)
            np.testing.assert_allclose(poses.numpy()[:, :3], [[0.0, 0.0, 1.0], [5.0, 0.0, 1.0]], atol=1e-6)


@pytest.mark.skipif(not (_CPU_DEVICES and _CUDA_DEVICES), reason="The device sequence requires a CPU and a CUDA device")
def test_cpu_and_cuda_scenes_run_sequentially_in_one_process():
    """A CPU scene must not prevent a later CUDA scene in the same process, or the reverse."""
    cpu, cuda = _CPU_DEVICES[0], _CUDA_DEVICES[0]
    completed, output = _run_child(_device_sequence_script((cpu, cuda, cpu)))

    assert completed.returncode == 0, output[-8000:]
    assert "DEVICE_SEQUENCE_OK" in output, output[-8000:]


@pytest.mark.kitless
@pytest.mark.integration
@pytest.mark.skipif(not _CUDA_DEVICES, reason="Requires a selected CUDA test device")
def test_shared_stage_rejects_joint_only_native_recipe():
    """A joint-only recipe must fail before attachment instead of silently losing its destination."""
    import numpy as np
    from isaaclab_ov.cloner import ovphysx_replicate
    from isaaclab_ov.physics import OvPhysxCfg
    from isaaclab_ov.stage import OvstageBackendCfg

    from pxr import UsdGeom, UsdPhysics

    from isaaclab.sim import SimulationCfg, build_simulation_context

    cfg = SimulationCfg(physics=OvPhysxCfg(), device=_CUDA_DEVICES[0])
    with build_simulation_context(sim_cfg=cfg, auto_add_lighting=False) as sim:
        source = "/World/envs/env_0/Constraints"
        UsdGeom.Xform.Define(sim.stage, source)
        body_path = "/World/envs/env_0/Body"
        body = UsdGeom.Cube.Define(sim.stage, body_path).GetPrim()
        UsdPhysics.RigidBodyAPI.Apply(body)
        UsdPhysics.CollisionAPI.Apply(body)
        joint = UsdPhysics.FixedJoint.Define(sim.stage, source + "/Joint")
        joint.CreateBody1Rel().SetTargets([body_path])
        ovphysx_replicate(
            sim.stage,
            sources=[source],
            destinations=["/World/envs/env_{}/Constraints"],
            env_ids=np.array([0, 1]),
            mapping=np.array([[True, True]]),
        )
        sim.get_or_create_backend(OvstageBackendCfg(populate_physics=True, defer_render_copies=True))

        with pytest.raises(ValueError, match=source + ".*USD replication"):
            sim.reset()
        assert sim.backend_manager.get_physx_instance() is None


@pytest.mark.kitless
@pytest.mark.integration
@pytest.mark.parametrize(
    "device,shared",
    [(device, shared) for device in _CPU_DEVICES for shared in (False, True)]
    + [(device, True) for device in _CUDA_DEVICES],
)
def test_physics_readiness_preserves_priorities_and_stage_writes_across_resets(monkeypatch, device, shared):
    """Shared consumers precede public readiness; owned priorities and ordinal safety stay intact."""
    import warp as wp
    from isaaclab_ov.assets import RigidObject
    from isaaclab_ov.physics import OvPhysxCfg
    from isaaclab_ov.stage import OvstageBackendCfg
    from ovphysx.types import TensorType

    import isaaclab.sim as sim_utils
    from isaaclab.assets import RigidObjectCfg
    from isaaclab.physics import PhysicsEvent
    from isaaclab.sim import SimulationCfg, build_simulation_context

    # A flag without a shared renderer must not change headless callback ordering.
    monkeypatch.setenv("ISAAC_LAB_SHARE_OVSTAGE", "1")
    cfg = SimulationCfg(physics=OvPhysxCfg(), device=device, gravity=(0.0, 0.0, 0.0))
    with build_simulation_context(sim_cfg=cfg) as sim:
        consumers = [
            RigidObject(
                RigidObjectCfg(
                    prim_path="/World/Cube",
                    spawn=sim_utils.CuboidCfg(
                        size=(0.5, 0.5, 0.5),
                        rigid_props=[sim_utils.UsdPhysicsRigidBodyCfg()],
                        collision_props=[sim_utils.UsdPhysicsCollisionCfg()],
                    ),
                )
            )
        ]
        events = []
        manager = sim.backend_manager

        def runtime_ready(_):
            events.append(("ready_first", tuple(asset.is_initialized for asset in consumers)))
            # Native buffers are queryable independently of wrapper initialization order.
            with manager.get_physx_instance().create_tensor_binding(
                prim_paths=["/World/Cube"], tensor_type=TensorType.RIGID_BODY_POSE
            ) as binding:
                assert binding.count == 1
                poses = wp.zeros(tuple(binding.shape), dtype=wp.float32, device=cfg.device)
                binding.read(poses)
                assert wp.to_torch(poses).isfinite().all()
            if shared:
                assert not manager.backend.scene.render_copies_pending
            # A public callback may author a control ordinal immediately. Deferred render
            # copies must already be sealed, including after a forced runtime rebuild.
            manager.set_gravity((0.0, 0.0, -3.72))
            assert manager.get_gravity() == pytest.approx((0.0, 0.0, -3.72))

        manager.register_callback(runtime_ready, PhysicsEvent.PHYSICS_READY, order=-1000)
        for name, event, order in [
            ("model_init", PhysicsEvent.MODEL_INIT, -100),
            ("ready_last", PhysicsEvent.PHYSICS_READY, 20),
        ]:
            manager.register_callback(
                lambda _, name=name: events.append((name, tuple(asset.is_initialized for asset in consumers))),
                event,
                order=order,
            )
        # Stage sharing is selected after assets and listeners have already registered.
        if shared:
            scene = sim.get_or_create_backend(OvstageBackendCfg(populate_physics=True, defer_render_copies=True))
            complete_copies = scene.complete_render_copies

            def check_consumers_before_copies():
                assert all(asset.is_initialized for asset in consumers)
                complete_copies()

            monkeypatch.setattr(scene, "complete_render_copies", check_consumers_before_copies)
        sim.reset()
        assert events == [
            ("model_init", (False,)),
            ("ready_first", (shared,)),
            ("ready_last", (True,)),
        ]

        # Adding an isolated render stage cannot change physics ownership or readiness order.
        sim.get_or_create_backend(OvstageBackendCfg(scene_key=1))
        consumers.append(RigidObject(RigidObjectCfg(prim_path="/World/Cube", spawn=None)))
        for rebuild in (False, True):
            events.clear()
            if rebuild:
                manager._warmup_done = False
            sim.reset()
            construction = [("model_init", (False, False))] if rebuild else []
            assert events == construction + [
                ("ready_first", (shared or not rebuild, shared)),
                ("ready_last", (True, True)),
            ]
        events.clear()
        sim.reset(soft=True)
        assert events == []


@pytest.mark.parametrize(
    ("explicit_warmup", "clone_fails"),
    [(True, False), (False, False), (False, True)],
)
def test_warmup_collects_clone_receipt_before_model_init(
    monkeypatch, manager_module, manager, explicit_warmup, clone_fails
):
    """Both runtime APIs complete cloning before publishing model readiness; clone failures prevent it."""
    from pxr import Usd, UsdPhysics

    from isaaclab.physics import PhysicsEvent

    events = []
    task = object()
    targets = ["/World/env_1", "/World/env_2"]
    transforms = [(1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0), (2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0)]
    env_ids = [4, 8]
    clones = [("/World/env_0", targets, transforms, env_ids, 0)]

    class FakePhysX:
        def clone(self, source, destinations, poses, *, env_ids):
            events.append(("clone", source, destinations, poses, env_ids))
            return task

        def wait_task(self, receipt):
            assert receipt is task
            events.append("wait")
            if clone_fails:
                raise RuntimeError("clone task failed")

    if explicit_warmup:

        class LegacyPhysX(FakePhysX):
            def warmup(self):
                events.append("warmup")

        physx = LegacyPhysX()
    else:
        physx = FakePhysX()

    backend = SimpleNamespace(physx=physx, stage=None, owns_scene=True, load=lambda usda, **kwargs: None)
    stage = Usd.Stage.CreateInMemory()
    UsdPhysics.Scene.Define(stage, "/World/PhysicsScene")
    sim = manager._sim
    sim.stage = stage
    sim.cfg = SimpleNamespace(
        physics_prim_path="/World/PhysicsScene",
        physics=SimpleNamespace(cooked_collider_cache_dir=None, legacy_joint_friction_replacements={}),
        dt=1.0 / 60.0,
        enable_scene_query_support=False,
    )
    sim.get_clone_plan = lambda: None
    sim.get_or_create_backend = lambda cfg, *, scene: backend
    monkeypatch.setattr(manager, "_device", "cuda:0")
    monkeypatch.setattr(manager, "_clone_recipes", clones)
    monkeypatch.setattr(manager_module, "_serialize_stage", lambda *args, **kwargs: ("#usda 1.0", clones))
    monkeypatch.setattr(
        manager, "_scene_data_backend", SimpleNamespace(_defer_setup=lambda *args: events.append("defer_bindings"))
    )
    monkeypatch.setattr(manager, "dispatch_event", lambda event, payload: events.append(event))
    with pytest.raises(RuntimeError, match="clone task failed") if clone_fails else nullcontext():
        manager._warmup_and_load()
    assert events == [("clone", "/World/env_0", targets, transforms, env_ids), "wait"] + (
        [] if clone_fails else (["warmup"] if explicit_warmup else []) + ["defer_bindings", PhysicsEvent.MODEL_INIT]
    )
    assert manager._warmup_done is (not clone_fails)


@pytest.mark.parametrize("fail", [False, True], ids=["success", "attach-failure"])
def test_load_scopes_compiled_stage_cache_opt_out(monkeypatch, manager_module, manager, fail):
    """A subsequent attachment must inherit the original cache setting even after a failed attach."""
    from ovphysx.types import CompiledStageCacheMode, GlobalConfigKey

    key = GlobalConfigKey.COMPILED_STAGE_CACHE
    mode = CompiledStageCacheMode.READ_ONLY

    def get_mode(setting):
        assert setting == key
        return mode

    def set_mode(setting, value):
        assert setting == key
        nonlocal mode
        mode = value

    monkeypatch.setattr(manager_module.ovphysx, "get_global_config", get_mode)
    monkeypatch.setattr(manager_module.ovphysx, "set_global_config", set_mode)
    receipt = object()

    def attach(stage, *, read_ordinal):
        assert mode == CompiledStageCacheMode.DISABLED
        return receipt

    def wait(task):
        assert task is receipt
        assert mode == CompiledStageCacheMode.READ_ONLY
        if fail:
            raise RuntimeError("attach failed")

    backend = manager.backend
    backend.scene = SimpleNamespace(stage=object(), ordinal=2, populate=lambda usda: None)
    backend.physx = SimpleNamespace(attach_ovstage=attach, wait_task=wait)
    with pytest.raises(RuntimeError, match="attach failed") if fail else nullcontext():
        backend.load("#usda 1.0", disable_compiled_stage_cache=True)

    assert mode == CompiledStageCacheMode.READ_ONLY
    assert backend.stage is backend.scene.stage
