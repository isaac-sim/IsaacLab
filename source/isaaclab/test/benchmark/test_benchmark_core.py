# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for BaseIsaacLabBenchmark."""

import json
import os
from dataclasses import replace
from types import SimpleNamespace

import pytest

from isaaclab.benchmark import benchmark_core as benchmark_core_module
from isaaclab.benchmark import formatters
from isaaclab.benchmark.benchmark_core import BaseIsaacLabBenchmark, _runtime_measurements
from isaaclab.benchmark.measurements import SingleMeasurement, StringMetadata
from isaaclab.sim import utils as sim_utils

pytestmark = pytest.mark.benchmark

# ==============================================================================
# BaseIsaacLabBenchmark Tests
# ==============================================================================


@pytest.fixture(autouse=True)
def reset_formatters():
    formatters.MetricsFormatter.reset_instances()
    yield
    formatters.MetricsFormatter.reset_instances()


def _minimal_runtime_bundle():
    from isaaclab.benchmark.schema import (
        GpuDeviceInfo,
        Hardware,
        MeanStd,
        Resources,
        RunConfig,
        RunIdentity,
        Runtime,
        RuntimeBundle,
        StartupTime,
        Versions,
    )

    return RuntimeBundle(
        run=RunIdentity(
            run_id="runtime_newton_mjwarp_Isaac-Ant-Direct-v0_20260422-131500_seed42",
            framework=None,
            config=RunConfig(physics_backend="newton_mjwarp", rendering_backend="none"),
            task="Isaac-Ant-Direct-v0",
            seed=42,
            start_time_utc="2026-04-22T13:15:00Z",
            end_time_utc="2026-04-22T13:15:10Z",
            duration_s=10.0,
            status="completed",
            num_envs=16,
        ),
        versions=Versions(
            isaaclab="4.6.8",
            isaacsim=None,
            kit=None,
            newton=None,
            warp=None,
            mjwarp=None,
            torch="2.5.1",
            rsl_rl=None,
            rl_games=None,
            skrl=None,
            sb3=None,
            git_commit=None,
            git_branch=None,
            git_dirty=False,
        ),
        hardware=Hardware(
            hostname="benchmark-host",
            gpu_devices=[GpuDeviceInfo(name="NVIDIA H100 80GB", mem_gb=80.0, compute_cap="9.0")],
            cpu_name="AMD EPYC 7763",
            cpu_count=64,
            ram_gb=512.0,
        ),
        runtime=Runtime(
            startup_time_s=StartupTime(app_launch=1.0, env_creation=2.0, first_step=0.5),
            iterations_completed=1,
            total_wall_time_s=4.0,
            steps_per_iteration=24,
            iteration_time_s=MeanStd(mean=1.0, std=0.0),
            collection_fps=MeanStd(mean=100.0, std=0.0),
            total_fps=MeanStd(mean=100.0, std=0.0),
            iterations_per_s=MeanStd(mean=1.0, std=0.0),
        ),
        resources=Resources(
            gpu_util_pct=MeanStd(mean=80.0, std=5.0),
            gpu_mem_gb=MeanStd(mean=10.0, std=0.5, peak=12.0),
            cpu_util_pct=MeanStd(mean=30.0, std=4.0),
            ram_gb=MeanStd(mean=20.0, std=1.0, peak=24.0),
        ),
    )


def _minimal_training_bundle():
    from isaaclab.benchmark.schema import Learning, LearningCurve, TrainingBundle

    bundle = _minimal_runtime_bundle()
    return TrainingBundle(
        run=replace(bundle.run, framework="rsl_rl", max_iterations=1),
        versions=bundle.versions,
        hardware=bundle.hardware,
        runtime=bundle.runtime,
        resources=bundle.resources,
        learning=Learning(
            ema_alpha=0.95,
            reward=LearningCurve(final_raw=3.0, final_ema=2.5, series_per_iter=[1.0, 3.0]),
            ep_length=LearningCurve(final_raw=20.0, final_ema=18.0, series_per_iter=[10.0, 20.0]),
        ),
        success_rate=0.75,
    )


def _minimal_startup_bundle():
    from isaaclab.benchmark.schema import CProfileFunction, StartupBundle, StartupConfig, StartupPhase

    bundle = _minimal_runtime_bundle()
    return StartupBundle(
        run=replace(bundle.run, num_envs=None),
        versions=bundle.versions,
        hardware=bundle.hardware,
        phases={
            "python_imports": StartupPhase(
                total_time_s=0.25,
                top_functions=[
                    CProfileFunction(
                        name="isaaclab_tasks.utils:import_packages", own_time_s=0.1, cum_time_s=0.2, calls=2
                    )
                ],
            )
        },
        config=StartupConfig(top_n=1, whitelist=None),
    )


def _minimal_play_bundle():
    from isaaclab.benchmark.schema import MeanStd, PlayBundle

    bundle = _minimal_runtime_bundle()
    return PlayBundle(
        run=replace(bundle.run, framework="rsl_rl"),
        versions=bundle.versions,
        hardware=bundle.hardware,
        runtime=bundle.runtime,
        resources=bundle.resources,
        success_rate=0.75,
        reward=MeanStd(mean=4.0, std=1.0, peak=5.0),
        ep_length=MeanStd(mean=20.0, std=2.0, peak=25.0),
        checkpoint_path="model.pt",
    )


def _formatter_keys(benchmark: BaseIsaacLabBenchmark) -> list[str]:
    return [key for key, _ in benchmark._metrics]


def test_benchmark_collects_metadata_measurements_and_writes_json(tmp_path):
    output_path = tmp_path / "nested" / "output"
    benchmark = BaseIsaacLabBenchmark(
        benchmark_name="my_workflow",
        formatter_type="omniperf",
        output_path=str(output_path),
        use_recorders=False,
        output_prefix="test",
        workflow_metadata={
            "metadata": [
                {
                    "name": "camera_resolutions",
                    "data": {"env.scene.tiled_camera": {"width": 64, "height": 48}},
                }
            ]
        },
    )

    benchmark.add_measurement(
        "runtime",
        measurement=[
            SingleMeasurement(name="metric1", value=10.0, unit="ms"),
            SingleMeasurement(name="metric2", value=20.0, unit="ms"),
        ],
    )
    benchmark.add_measurement("runtime", metadata=StringMetadata(name="custom", data="value"))
    benchmark.finalize()

    with open(benchmark.output_file_path) as f:
        data = json.load(f)

    assert output_path.exists()
    assert benchmark.benchmark_name == "my_workflow"
    assert data["benchmark_info"]["workflow_name"] == "my_workflow"
    assert "timestamp" in data["benchmark_info"]
    assert data["benchmark_info"]["camera_resolutions"] == {"env.scene.tiled_camera": {"width": 64, "height": 48}}
    assert data["runtime"]["metric1"] == 10.0
    assert data["runtime"]["metric2"] == 20.0
    assert data["runtime"]["custom"] == "value"


@pytest.mark.parametrize(
    "case, expected_error",
    [
        ("matching", None),
        ("mismatched_depth", "configured 64x48, actual 48x64"),
        ("missing_output", "configured image output is missing"),
        ("empty_outputs", "no image output buffers"),
        ("malformed", "expected a nonempty NHWC image buffer"),
        ("missing_camera", "expected one live camera, found 0"),
        ("uninitialized", "camera is not initialized"),
        ("direct", None),
        ("shared_mount", None),
        ("nested_camera", None),
    ],
)
def test_camera_output_validation_writes_actual_sizes_before_failing(tmp_path, case, expected_error):
    """KPI files must retain measured buffer sizes even when validation rejects a run."""
    import torch

    from isaaclab.benchmark.schema import CameraResolution
    from isaaclab.cloner.cloner_cfg import expand_env_regex_ns
    from isaaclab.sensors import CameraCfg

    class CachedCamera(SimpleNamespace):
        @property
        def data(self):
            pytest.fail("Camera validation must not trigger lazy sensor updates")

    camera_cfg = CameraCfg(
        prim_path="{ENV_REGEX_NS}/Camera",
        spawn=None,
        width=64,
        height=48,
        data_types=["rgb", "distance_to_image_plane"],
    )
    # Only shape metadata matters. The cached buffers deliberately disagree with
    # cfg/image_shape in the mismatch case, so echoing configuration cannot pass.
    rgb = torch.empty((2, 48, 64, 4), dtype=torch.uint8)[..., :3]
    depth = torch.empty((2, 48, 64, 1))
    sensor = CachedCamera()
    sensor.cfg = camera_cfg.copy()
    sensor.cfg.prim_path = expand_env_regex_ns(camera_cfg.prim_path)
    sensor.is_initialized = case != "uninitialized"
    sensor._data = SimpleNamespace(image_shape=(48, 64), output={"rgb": rgb, "distance_to_image_plane": depth})
    if case == "matching":
        import warp as wp

        from isaaclab.utils.warp import ProxyArray

        sensor._data.output["distance_to_image_plane"] = ProxyArray(wp.empty((2, 48, 64, 1), device="cpu"))
    elif case == "mismatched_depth":
        sensor._data.output["distance_to_image_plane"] = torch.empty((2, 64, 48, 1))
    elif case == "missing_output":
        del sensor._data.output["distance_to_image_plane"]
    elif case == "empty_outputs":
        sensor._data.output.clear()
    elif case == "malformed":
        sensor._data.output["distance_to_image_plane"] = torch.empty((2, 48, 64))

    # Direct workflows may use a different private attribute name; identify the
    # camera by its prim path, not a guessed attribute name.
    direct = case == "direct"
    path = "env.camera" if direct else "env.scene.camera"
    env_cfg = (
        SimpleNamespace(camera=camera_cfg) if direct else SimpleNamespace(scene=SimpleNamespace(camera=camera_cfg))
    )
    env = SimpleNamespace(cfg=env_cfg, scene=SimpleNamespace(sensors={}))
    if case == "nested_camera":
        path = "env.scene.tactile.camera_cfg"
        env_cfg.scene = SimpleNamespace(tactile=SimpleNamespace(camera_cfg=camera_cfg))
        env.scene.sensors["tactile"] = SimpleNamespace(cfg=env_cfg.scene.tactile, _camera_sensor=sensor)
    elif direct:
        env._camera = sensor
    elif case != "missing_camera":
        env.scene.sensors["camera"] = sensor
        env._camera_alias = sensor
        if case == "shared_mount":
            env.scene.sensors["other"] = CachedCamera(cfg=sensor.cfg.copy(), is_initialized=False)
    wrapped_env = SimpleNamespace(unwrapped=env)
    bundle = _minimal_runtime_bundle()
    bundle = replace(
        bundle,
        run=replace(
            bundle.run,
            config=replace(
                bundle.run.config,
                camera_resolutions={path: CameraResolution(width=64, height=48)},
            ),
        ),
    )
    benchmark = BaseIsaacLabBenchmark(
        benchmark_name="camera_validation",
        formatter_type="schema,omniperf",
        output_path=str(tmp_path),
        use_recorders=False,
        output_prefix="camera",
    )
    bundle = benchmark.attach_bundle(bundle, camera_env=wrapped_env)
    if expected_error is None:
        benchmark.finalize()
    else:
        with pytest.raises(ValueError, match=expected_error):
            benchmark.finalize()

    schema = json.loads(next(tmp_path.glob("*_schema.json")).read_text())
    kpi = json.loads(next(tmp_path.glob("*_omniperf.json")).read_text())
    validation = schema["camera_resolution_validation"]
    assert schema["run"]["config"]["camera_resolutions"][path] == {"width": 64, "height": 48}
    assert schema["run"]["status"] == ("completed" if expected_error is None else "crashed")
    assert kpi["benchmark_info"]["camera_resolution_validation"]["passed"] == (expected_error is None)
    assert kpi["benchmark_info"]["camera_output_resolutions"] == validation["outputs"]
    assert kpi["benchmark_info"]["camera_resolution_validation"]["errors"] == validation["errors"]
    if case not in ("missing_camera", "uninitialized", "empty_outputs"):
        assert validation["outputs"][path]["rgb"] == {"width": 64, "height": 48}
    if case == "mismatched_depth":
        assert validation["outputs"][path]["distance_to_image_plane"] == {"width": 48, "height": 64}


def test_camera_output_validation_without_cameras(tmp_path):
    """Camera-free tasks need neither sensor imports nor a live camera scene."""
    benchmark = BaseIsaacLabBenchmark(
        benchmark_name="no_cameras",
        formatter_type="schema",
        output_path=str(tmp_path),
        use_recorders=False,
    )
    bundle = benchmark.attach_bundle(_minimal_runtime_bundle(), camera_env=SimpleNamespace())
    benchmark.finalize()
    assert bundle.camera_resolution_validation.outputs == {}
    assert bundle.camera_resolution_validation.errors == []


def test_benchmark_updates_recorders_and_cleans_up(tmp_path):
    benchmark = BaseIsaacLabBenchmark(
        benchmark_name="test_benchmark",
        formatter_type="omniperf",
        output_path=str(tmp_path),
        use_recorders=True,
        output_prefix="test",
    )

    benchmark.add_measurement("runtime", measurement=SingleMeasurement(name="execution_time", value=100.5, unit="ms"))
    benchmark.update_manual_recorders()
    assert benchmark._manual_recorders["CPUInfo"]._n >= 1
    assert benchmark._manual_recorders["MemoryInfo"]._rss_n >= 1

    benchmark.finalize()
    assert os.path.exists(benchmark.output_file_path)
    assert benchmark._manual_recorders is None
    assert benchmark._frametime_recorders is None


def test_benchmark_skips_frametime_recorders_without_kit(monkeypatch, tmp_path, caplog):
    """Frametime recorders are optional when the simulation runs without Kit."""

    def fail_if_called(_extension_name: str) -> None:
        raise AssertionError("enable_extension should not be called without Kit")

    monkeypatch.setattr(benchmark_core_module, "has_kit", lambda: False)
    monkeypatch.setattr(sim_utils, "enable_extension", fail_if_called)

    with caplog.at_level("WARNING"):
        benchmark = BaseIsaacLabBenchmark(
            benchmark_name="kitless",
            formatter_type="omniperf",
            output_path=str(tmp_path),
            use_recorders=True,
            frametime_recorders=True,
        )

    assert benchmark._frametime_recorders == {}
    assert "Kit is not running" in caplog.text


def test_benchmark_skips_frametime_recorders_if_kit_app_stops(monkeypatch, tmp_path, caplog):
    """A disappearing Kit app does not fail optional frametime recorder setup."""

    def raise_missing_kit_app(_extension_name: str) -> None:
        raise RuntimeError("Failed to acquire interface: omni::kit::IApp")

    monkeypatch.setattr(benchmark_core_module, "has_kit", lambda: True)
    monkeypatch.setattr(sim_utils, "enable_extension", raise_missing_kit_app)

    with caplog.at_level("WARNING"):
        benchmark = BaseIsaacLabBenchmark(
            benchmark_name="kitless",
            formatter_type="omniperf",
            output_path=str(tmp_path),
            use_recorders=True,
            frametime_recorders=True,
        )

    assert benchmark._frametime_recorders == {}
    assert "Could not initialize Kit frametime recorders" in caplog.text


def test_formatter_selection_and_output_filenames(tmp_path):
    default_benchmark = BaseIsaacLabBenchmark(
        "default", formatter_type="   ", output_path=str(tmp_path), use_recorders=False
    )
    assert _formatter_keys(default_benchmark) == ["omniperf"]

    single = BaseIsaacLabBenchmark("single", formatter_type="json", output_path=str(tmp_path), use_recorders=False)
    single.add_measurement("runtime", measurement=SingleMeasurement(name="execution_time", value=100.5, unit="ms"))
    single_paths = single.finalize()
    assert os.path.exists(os.path.join(str(tmp_path), f"{single.output_prefix}.json"))
    assert not os.path.exists(os.path.join(str(tmp_path), f"{single.output_prefix}_json.json"))
    assert single_paths == (tmp_path / f"{single.output_prefix}.json",)

    multi = BaseIsaacLabBenchmark(
        "multi",
        formatter_type="schema,json,json",
        output_path=str(tmp_path),
        use_recorders=False,
        output_prefix="test",
    )
    assert _formatter_keys(multi) == ["schema", "json"]
    multi.attach_bundle(_minimal_runtime_bundle())
    multi.add_measurement("runtime", measurement=SingleMeasurement(name="execution_time", value=100.5, unit="ms"))
    multi_paths = multi.finalize()

    schema_path = os.path.join(str(tmp_path), f"{multi.output_prefix}_schema.json")
    json_path = os.path.join(str(tmp_path), f"{multi.output_prefix}_json.json")
    assert os.path.exists(schema_path)
    assert os.path.exists(json_path)
    assert set(multi_paths) == {
        tmp_path / f"{multi.output_prefix}_schema.json",
        tmp_path / f"{multi.output_prefix}_json.json",
    }

    with open(schema_path) as f:
        schema_data = json.load(f)
    with open(json_path) as f:
        json_data = json.load(f)
    assert schema_data != json_data
    assert schema_data["run"]["task"] == "Isaac-Ant-Direct-v0"


def test_attached_bundles_are_projected_to_flat_formatters(tmp_path):
    bundle = _minimal_runtime_bundle()
    physics_scope = "IsaacLab::Physics::step"
    render_scope = "IsaacLab::Renderer::render"
    render_ms = 2.123456789
    profile_metrics = {
        "physics_mean_ms": 2.0,
        "physics_std_ms": 0.5,
        "physics_max_ms": 3.0,
        "physics_calls": 2,
        "render_mean_ms": render_ms,
        "render_std_ms": 0.0,
        "render_max_ms": render_ms,
        "render_calls": 1,
        "environment_step_dt_s": 0.02,
        "renderer_count": 2,
        "roof_valid_return_fraction": 0.75,
        "render_lidar_calls": 4,
        "update_transforms_calls": 5,
        "environment_step_calls": 6,
    }
    cases = [
        (bundle, "runtime", {"Mean Total FPS": 100.0}),
        (
            replace(bundle, extra={"distributed": True, "world_size": 2, "workload_scope": "rank0"}),
            "runtime",
            {"Mean Total FPS": 100.0},
        ),
        (
            replace(bundle, extra=profile_metrics),
            "runtime",
            {
                f"Mean {physics_scope} Time per Call": 2.0,
                f"Std {physics_scope} Time per Call": 0.5,
                f"Max {physics_scope} Time per Call": 3.0,
                f"{physics_scope} Calls": 2,
                f"Mean {render_scope} Time per Call": render_ms,
                f"Std {render_scope} Time per Call": 0.0,
                f"Max {render_scope} Time per Call": render_ms,
                f"{render_scope} Calls": 1,
                "environment_step_dt_s": 0.02,
                "renderer_count": 2,
                "roof_valid_return_fraction": 0.75,
                "IsaacLab::Renderer::render_lidar Calls": 4,
                "IsaacLab::Renderer::update_transforms Calls": 5,
                "IsaacLab::Env::step Calls": 6,
            },
        ),
        (_minimal_training_bundle(), "train", {"Last Reward": 3.0}),
        (_minimal_play_bundle(), "play", {"Mean Reward": 4.0}),
        (_minimal_startup_bundle(), "python_imports", {"Wall Clock Time": 0.25}),
    ]

    for index, (bundle, phase, expected) in enumerate(cases):
        benchmark = BaseIsaacLabBenchmark(
            f"bundle_{index}",
            formatter_type="omniperf",
            output_path=str(tmp_path),
            use_recorders=False,
            output_prefix=f"bundle_{index}",
        )
        benchmark.attach_bundle(bundle)
        benchmark.finalize()

        with open(benchmark.output_file_path) as f:
            data = json.load(f)
        assert {metric: data[phase][metric] for metric in expected} == expected
        if bundle.extra != profile_metrics:
            assert not any(physics_scope in metric or render_scope in metric for metric in data.get("runtime", {}))


def test_environment_step_timing_flat_labels_describe_measurement_mode():
    from isaaclab.benchmark.schema import EnvironmentStepTiming, MeanStd

    bundle = _minimal_runtime_bundle()
    host_return = EnvironmentStepTiming(
        environment_step_time_s=MeanStd(mean=0.08, std=0.01, peak=0.1),
        environment_step_fps=MeanStd(mean=200.0, std=2.0, peak=205.0),
        simulation_step_time_s=None,
        outside_simulation_step_time_s=None,
        outside_simulation_step_fraction=None,
        environment_step_calls=100,
        simulation_step_calls=None,
        measurement_mode="host_return",
    )
    serialized = EnvironmentStepTiming(
        environment_step_time_s=MeanStd(mean=0.08, std=0.01, peak=0.1),
        environment_step_fps=MeanStd(mean=200.0, std=2.0, peak=205.0),
        simulation_step_time_s=MeanStd(mean=0.05, std=0.01, peak=0.07),
        outside_simulation_step_time_s=MeanStd(mean=0.03, std=0.005, peak=0.04),
        outside_simulation_step_fraction=0.375,
        environment_step_calls=100,
        simulation_step_calls=400,
        measurement_mode="serialized_synchronized",
    )

    host_names = {
        measurement.name
        for measurement in _runtime_measurements(replace(bundle.runtime, environment_step_timing=host_return))[
            "runtime"
        ]
    }
    synchronized_names = {
        measurement.name
        for measurement in _runtime_measurements(replace(bundle.runtime, environment_step_timing=serialized))["runtime"]
    }

    assert "Mean Environment Step Host-Return FPS" in host_names
    assert "Mean Serialized Synchronized Environment Step FPS" in synchronized_names
    assert "Mean Total FPS" in host_names
    assert "Mean Total FPS" not in synchronized_names
    assert {
        "Serialized Diagnostic Total Wall Time",
        "Mean Serialized Diagnostic Iteration Time",
        "Mean Serialized Diagnostic Collection FPS",
        "Mean Serialized Diagnostic Total FPS",
        "Mean Serialized Diagnostic Iterations per Second",
    } <= synchronized_names
    synchronized_breakdown_names = {
        "Mean Synchronized Simulation Time per Environment Step",
        "Mean Outside Simulation Time per Environment Step",
        "Outside Simulation Step Fraction",
    }
    assert synchronized_breakdown_names <= synchronized_names
    assert host_names.isdisjoint(synchronized_breakdown_names)


def test_metrics_formatter_factory_registration_cache_and_errors():
    expected = {
        "json": formatters.JSONFileMetrics,
        "osmo": formatters.OsmoKPIFile,
        "omniperf": formatters.OmniPerfKPIFile,
        "summary": formatters.SummaryMetrics,
        "schema": formatters.SchemaBundleFile,
    }
    for key, cls in expected.items():
        assert isinstance(formatters.MetricsFormatter.get_instance(key), cls)

    formatter = formatters.MetricsFormatter.get_instance("omniperf")
    assert formatter is formatters.MetricsFormatter.get_instance("omniperf")
    formatters.MetricsFormatter.reset_instances()
    assert formatter is not formatters.MetricsFormatter.get_instance("omniperf")

    with pytest.raises(ValueError, match="Unknown formatter type"):
        formatters.MetricsFormatter.get_instance("invalid_type")


def test_schema_benchmark_without_bundle_fails_before_writing(tmp_path):
    benchmark = BaseIsaacLabBenchmark(
        "missing_bundle",
        formatter_type="schema",
        output_path=str(tmp_path),
        use_recorders=False,
        output_prefix="missing_bundle",
    )

    with pytest.raises(RuntimeError, match="requires an attached benchmark bundle"):
        benchmark.finalize()

    assert not (tmp_path / f"{benchmark.output_prefix}.json").exists()
