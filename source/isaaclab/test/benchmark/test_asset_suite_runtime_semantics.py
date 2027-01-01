# Copyright (c) 2022-2027, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Regression tests for backend-specific asset data setup and refresh behavior."""

import importlib
import inspect
import sys
from dataclasses import replace
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
import torch
import warp as wp
from isaaclab_newton.benchmark.assets import runtime as newton_runtime
from isaaclab_ov.benchmark.assets import runtime as ovphysx_runtime

from isaaclab.benchmark.asset_suites import AssetBenchmarkRequest, get_asset_benchmark_adapter
from isaaclab.benchmark.method_benchmark import MethodBenchmarkRunnerConfig

pytestmark = pytest.mark.benchmark


def _hide_app_launcher(monkeypatch) -> None:
    import isaaclab.app

    app = ModuleType("isaaclab.app")
    app.__path__ = isaaclab.app.__path__
    monkeypatch.setitem(sys.modules, "isaaclab.app", app)


@pytest.fixture(scope="module", autouse=True)
def _initialize_warp_runtime() -> None:
    """Initialize Warp so refresh tests also pass when run as a standalone file."""
    wp.init()


_CONFIG = MethodBenchmarkRunnerConfig(
    num_iterations=1,
    warmup_steps=0,
    num_instances=2,
    num_bodies=3,
    num_joints=4,
    device="cpu",
)


@pytest.mark.parametrize(("component", "num_bodies"), [("rigid_object", 1), ("rigid_object_collection", 3)])
def test_newton_rigid_body_refresh(component, num_bodies, tmp_path) -> None:
    """Refreshing benchmark inputs must also invalidate the cached center-of-mass pose."""
    config = replace(_CONFIG, num_bodies=num_bodies, num_joints=0)
    adapter = get_asset_benchmark_adapter("newton_mjwarp", component)
    request = AssetBenchmarkRequest(config, adapter.physics_variant, "json", tmp_path)

    with adapter.open_targets(request, config, config) as targets:
        data = targets.data_target
        names = ("body_link_pose_w", "body_com_vel_w", "body_com_pos_b", "body_mass", "body_inertia", "body_com_pose_w")
        before = {name: getattr(data, name).torch.clone() for name in names}

        targets.refresh_data(config)

        for name, previous in before.items():
            current = getattr(data, name).torch
            assert current.shape[:2] == (config.num_instances, num_bodies)
            assert not torch.equal(current, previous), name
        if component == "rigid_object":
            torch.testing.assert_close(data.root_link_pose_w.torch, data.body_link_pose_w.torch[:, 0])
            torch.testing.assert_close(data.root_com_vel_w.torch, data.body_com_vel_w.torch[:, 0])


@pytest.mark.ov
def test_ovphysx_data_targets_are_independent_and_properties_preflight_when_available() -> None:
    """OVPhysX property targets should be independent and expose every declared runtime property."""
    if not torch.cuda.is_available():
        pytest.skip("OVPhysX target construction requires CUDA pinned memory")

    from isaaclab_ov.benchmark.assets import runtime as ovphysx_runtime

    from isaaclab.benchmark.asset_suites import (
        get_asset_benchmark_suite,
        resolve_property_benchmarks,
    )

    pytest.importorskip("ovphysx", reason="optional ovphysx runtime is not installed")
    ovphysx_runtime._load_runtime_symbols()

    for component in ("articulation", "rigid_object", "rigid_object_collection"):
        config = replace(
            _CONFIG,
            num_bodies=1 if component == "rigid_object" else _CONFIG.num_bodies,
            num_joints=_CONFIG.num_joints if component == "articulation" else 0,
        )
        create_method_target = {
            "articulation": ovphysx_runtime.create_test_articulation,
            "rigid_object": ovphysx_runtime.create_test_rigid_object,
            "rigid_object_collection": ovphysx_runtime.create_test_collection,
        }[component]
        method_target, _ = create_method_target(
            num_instances=config.num_instances,
            num_bodies=config.num_bodies,
            **({"num_joints": config.num_joints} if component == "articulation" else {}),
            device=config.device,
        )
        data_target, refresh = ovphysx_runtime._create_data_target(component, config)

        assert data_target is not method_target._data
        adapter = get_asset_benchmark_adapter("ovphysx", component)
        suite = get_asset_benchmark_suite(component)
        properties, _ = resolve_property_benchmarks(suite, adapter, data_target)
        assert properties
        previous_timestamp = data_target._sim_timestamp
        refresh(config)
        assert data_target._sim_timestamp == previous_timestamp + 1.0


def test_newton_articulation_open_targets_constructs_real_method_and_data_targets(monkeypatch) -> None:
    """Both Newton targets should retain model dimensions for lazily allocated dynamics quantities."""
    _hide_app_launcher(monkeypatch)
    adapter = get_asset_benchmark_adapter("newton_mjwarp", "articulation")
    request = SimpleNamespace(launcher_args=None, check_shapes=True)

    with newton_runtime.open_asset_targets(adapter, request, _CONFIG, _CONFIG) as targets:
        assert targets.method_target.data.mass_matrix.shape == (2, 10, 10)
        assert targets.data_target.body_com_jacobian_w.shape == (2, 3, 6, 10)
        # The dedicated data target applies joint/body ordering and installs the dynamics stubs.
        assert targets.data_target._jacobian_body_user_to_backend is not None
        assert targets.data_target.mass_matrix is not None
        sim_timestamp = targets.data_target._sim_timestamp
        targets.refresh_data(_CONFIG)
        assert targets.data_target._sim_timestamp == sim_timestamp + 1.0


@pytest.mark.parametrize(
    ("factory_name", "module_name", "class_name"),
    (
        (
            "create_test_articulation",
            "isaaclab_ov.assets.articulation.articulation",
            "Articulation",
        ),
        (
            "create_test_rigid_object",
            "isaaclab_ov.assets.rigid_object.rigid_object",
            "RigidObject",
        ),
        (
            "create_test_collection",
            "isaaclab_ov.assets.rigid_object_collection.rigid_object_collection",
            "RigidObjectCollection",
        ),
        ("_create_data_target", None, None),
    ),
)
def test_ovphysx_factories_use_exported_binding_set_signature(
    monkeypatch, factory_name, module_name, class_name
) -> None:
    """Factory calls match the exported binding constructor without requiring the optional runtime."""
    monkeypatch.setitem(sys.modules, "ovphysx", None)

    class ConstructorAccepted(Exception):
        pass

    from isaaclab_ov.test.fixtures import MockOvPhysxBindingSet

    binding_set_signature = inspect.signature(MockOvPhysxBindingSet)

    class StrictBindingSet:
        def __init__(self, *args, **kwargs):
            binding_set_signature.bind(*args, **kwargs)
            raise ConstructorAccepted

    if module_name is not None:
        monkeypatch.setitem(sys.modules, module_name, SimpleNamespace(**{class_name: object}))
        monkeypatch.setitem(sys.modules, f"{module_name}_data", SimpleNamespace(**{f"{class_name}Data": object}))
    monkeypatch.setattr(ovphysx_runtime, "MockOvPhysxBindingSet", StrictBindingSet, raising=False)
    factory = getattr(ovphysx_runtime, factory_name)

    with pytest.raises(ConstructorAccepted):
        if factory_name == "_create_data_target":
            factory("articulation", _CONFIG)
        else:
            factory(
                num_instances=_CONFIG.num_instances,
                num_bodies=1 if factory_name == "create_test_rigid_object" else _CONFIG.num_bodies,
                **({"num_joints": _CONFIG.num_joints} if factory_name == "create_test_articulation" else {}),
                device=_CONFIG.device,
            )


@pytest.mark.parametrize("read_mode", ("numpy", "structured_warp", "view_preflight"))
def test_mock_ovphysx_binding_reads_latest_data_without_optional_runtime(monkeypatch, read_mode) -> None:
    """Repository mock reads should support every consumer mode and reflect subsequent writes."""
    monkeypatch.setitem(sys.modules, "ovphysx", None)
    bindings_module = importlib.import_module("isaaclab_ov.test.fixtures.views.mock_ovphysx_bindings")
    binding = bindings_module.MockTensorBinding(tensor_type=0, shape=(2, 7), count=2)
    first = np.arange(14, dtype=np.float32).reshape(2, 7)
    latest = first + 100.0

    view = bindings_module.MockOvPhysxView({0: binding})

    def read_binding():
        if read_mode == "numpy":
            destination = np.zeros_like(first)
            binding.read(destination)
            return destination
        if read_mode == "structured_warp":
            destination = wp.zeros((2,), dtype=wp.transformf, device="cpu")
            binding.read(destination)
            return destination.view(wp.float32).numpy()
        return view.get_attribute(0).numpy()

    binding.write(first)
    np.testing.assert_array_equal(read_binding(), first)

    binding.write(latest)
    np.testing.assert_array_equal(read_binding(), latest)
