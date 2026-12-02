# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for metrics formatters."""

import json
import os
import re
from dataclasses import replace
from datetime import datetime

import pytest

from isaaclab.benchmark import SCHEMA_VERSION, formatters
from isaaclab.benchmark.measurements import SingleMeasurement, StringMetadata, TestPhase, TestPhaseEncoder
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


@pytest.mark.parametrize("measurements", [[SingleMeasurement(name="fps", value=60.0, unit="Hz")], []])
def test_phase_json_round_trip_keeps_metadata(measurements) -> None:
    """A phase serialized with TestPhaseEncoder reads back with its metadata, with or without measurements."""
    phase = TestPhase(
        phase_name="runtime", measurements=measurements, metadata=[StringMetadata(name="gpu", data="A10")]
    )

    restored = TestPhase.from_json(json.loads(json.dumps(phase, cls=TestPhaseEncoder)))

    assert [(m.name, m.value) for m in restored.measurements] == [(m.name, m.value) for m in measurements]
    assert [(m.name, m.data) for m in restored.metadata] == [("gpu", "A10")]


def test_default_output_filenames_are_unique_with_identical_timestamps(monkeypatch) -> None:
    class FixedDatetime:
        @classmethod
        def now(cls) -> datetime:
            return datetime(2026, 7, 27, 14, 41, 22, 123456)

    monkeypatch.setattr(formatters, "datetime", FixedDatetime)

    first = formatters.get_default_output_filename("benchmark")
    second = formatters.get_default_output_filename("benchmark")

    assert first != second
    assert re.fullmatch(r"benchmark_2026-07-27_14-41-22-123456_[0-9a-f]{8}", first)


def _minimal_runtime_bundle() -> RuntimeBundle:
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


@pytest.fixture(autouse=True)
def reset_formatters():
    formatters.MetricsFormatter.reset_instances()
    yield
    formatters.MetricsFormatter.reset_instances()


@pytest.mark.pr
def test_schema_bundle_file_serializes_bundle_and_rejects_missing_bundle(tmp_path):
    formatter = formatters.MetricsFormatter.get_instance("schema")
    phase = TestPhase(phase_name="runtime")
    phase.measurements.append(SingleMeasurement(name="Test FPS", value=60.0, unit="FPS"))
    formatter.add_metrics(phase)
    profile_metrics = {"physics_mean_ms": 1.123456789, "render_mean_ms": 2.234567891, "physics_calls": 2}
    bundle = replace(_minimal_runtime_bundle(), extra=profile_metrics)
    formatter.finalize(str(tmp_path), "runtime", bundle=bundle)

    with open(os.path.join(str(tmp_path), "runtime.json")) as f:
        data = json.load(f)
    assert isinstance(formatter, formatters.SchemaBundleFile)
    assert data["run"]["task"] == "Isaac-Ant-Direct-v0"
    assert data["run"]["framework"] is None
    assert data["runtime"]["total_fps"]["mean"] == pytest.approx(100.0)
    assert data["extra"] == profile_metrics
    assert "scope_timings" not in data["runtime"]
    assert data["resources"]["gpu_mem_gb"]["peak"] == pytest.approx(12.0)
    assert data["schema_version"] == SCHEMA_VERSION
    assert "Test FPS" not in json.dumps(data)

    with pytest.raises(RuntimeError, match="requires a benchmark bundle"):
        formatter.finalize(str(tmp_path), "missing", bundle=None)
    assert not os.path.exists(os.path.join(str(tmp_path), "missing.json"))


@pytest.mark.parametrize("formatter_cls", [formatters.OsmoKPIFile, formatters.OmniPerfKPIFile])
def test_kpi_formatters_clear_phases_after_finalize(tmp_path, formatter_cls):
    formatter = formatter_cls()
    phase = TestPhase(phase_name="runtime")
    phase.metadata.append(StringMetadata(name="phase", data="runtime"))
    phase.measurements.append(SingleMeasurement(name="FPS", value=60.0, unit="FPS"))

    formatter.add_metrics(phase)
    formatter.finalize(str(tmp_path), "first")
    formatter.finalize(str(tmp_path), "second")

    assert os.path.exists(os.path.join(str(tmp_path), "first.json"))
    assert not os.path.exists(os.path.join(str(tmp_path), "second.json"))


def test_osmo_writes_one_file_per_phase(tmp_path):
    formatter = formatters.OsmoKPIFile()
    for phase_name, value in (("startup", 1.0), ("runtime", 60.0)):
        phase = TestPhase(phase_name=phase_name)
        phase.metadata.append(StringMetadata(name="phase", data=phase_name))
        phase.measurements.append(SingleMeasurement(name="FPS", value=value, unit="FPS"))
        formatter.add_metrics(phase)

    formatter.finalize(str(tmp_path), "metrics")

    assert sorted(path.name for path in tmp_path.glob("*.json")) == ["metrics_runtime.json", "metrics_startup.json"]
    with open(tmp_path / "metrics_runtime.json") as f:
        assert json.load(f)["FPS"] == 60.0
