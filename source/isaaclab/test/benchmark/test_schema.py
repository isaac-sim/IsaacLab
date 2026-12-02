# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for the v1.2 Isaac Lab benchmark schema."""

import dataclasses
import json
import os

import pytest

from isaaclab.benchmark.schema import (
    SCHEMA_VERSION,
    CProfileFunction,
    EnvironmentStepTiming,
    GpuDeviceInfo,
    Hardware,
    Learning,
    LearningCurve,
    MeanStd,
    Resources,
    RunConfig,
    RunIdentity,
    Runtime,
    RuntimeBundle,
    StartupBundle,
    StartupConfig,
    StartupPhase,
    StartupTime,
    TrainingBundle,
    Versions,
)
from isaaclab.benchmark.serialize import write_bundle_file

pytestmark = [pytest.mark.benchmark, pytest.mark.pr]


def _versions() -> Versions:
    return Versions(
        isaaclab="4.6.8",
        isaacsim="5.0.0",
        kit="107.1.0",
        newton="0.1.2",
        warp="1.7.3",
        mjwarp="0.0.4",
        torch="2.5.1",
        rsl_rl="2.3.0",
        rl_games=None,
        skrl=None,
        sb3=None,
        git_commit="3d42b11d513",
        git_branch="develop",
        git_dirty=False,
    )


def _hardware() -> Hardware:
    return Hardware(
        hostname="benchmark-host",
        gpu_devices=[GpuDeviceInfo(name="NVIDIA H100 80GB", mem_gb=80.0, compute_cap="9.0")],
        cpu_name="AMD EPYC 7763",
        cpu_count=64,
        ram_gb=512.0,
    )


def _run_identity(framework="rsl_rl", num_envs=4096, max_iterations=500) -> RunIdentity:
    return RunIdentity(
        run_id="rsl-rl_newton_mjwarp_Isaac-Ant-Direct-v0_20260422-131500_seed42",
        framework=framework,
        config=RunConfig(physics_backend="newton_mjwarp", rendering_backend="none"),
        task="Isaac-Ant-Direct-v0",
        seed=42,
        start_time_utc="2026-04-22T13:15:00Z",
        end_time_utc="2026-04-22T13:47:22Z",
        duration_s=1942.1,
        status="completed",
        num_envs=num_envs,
        max_iterations=max_iterations,
    )


def _runtime() -> Runtime:
    return Runtime(
        startup_time_s=StartupTime(app_launch=18.4, env_creation=22.9, first_step=4.1),
        iterations_completed=500,
        total_wall_time_s=1946.0,
        steps_per_iteration=24,
        iteration_time_s=MeanStd(mean=3.82, std=0.04),
        collection_fps=MeanStd(mean=1_142_000.0, std=9_500.0),
        total_fps=MeanStd(mean=1_071_780.0, std=11_200.0),
        iterations_per_s=MeanStd(mean=0.2618, std=0.0028),
        environment_step_timing=EnvironmentStepTiming(
            environment_step_time_s=MeanStd(mean=0.08, std=0.01, peak=0.1),
            environment_step_fps=MeanStd(mean=200_000.0, std=2_000.0, peak=205_000.0),
            simulation_step_time_s=MeanStd(mean=0.05, std=0.01, peak=0.07),
            outside_simulation_step_time_s=MeanStd(mean=0.03, std=0.005, peak=0.04),
            outside_simulation_step_fraction=0.375,
            environment_step_calls=12000,
            simulation_step_calls=48000,
            measurement_mode="serialized_synchronized",
        ),
    )


def _resources() -> Resources:
    return Resources(
        gpu_util_pct=MeanStd(mean=87.2, std=6.1),  # peak omitted
        gpu_mem_gb=MeanStd(mean=18.4, std=0.3, peak=19.2),
        cpu_util_pct=MeanStd(mean=31.5, std=4.8),
        ram_gb=MeanStd(mean=22.1, std=0.4, peak=24.8),
    )


def _minimal_training_bundle() -> TrainingBundle:
    return TrainingBundle(
        run=_run_identity(),
        versions=_versions(),
        hardware=_hardware(),
        runtime=_runtime(),
        resources=_resources(),
        learning=Learning(
            ema_alpha=0.05,
            reward=LearningCurve(final_raw=1823.4, final_ema=1796.1, series_per_iter=[12.3, 34.5, 58.1]),
            ep_length=LearningCurve(final_raw=987.0, final_ema=962.3, series_per_iter=[4.1, 5.0, 7.2]),
            success_rate=LearningCurve(final_raw=0.95, final_ema=0.91, series_per_iter=[0.1, 0.5, 0.95]),
        ),
        success_rate=0.91,
        checkpoint_path="logs/rsl_rl/ant/2026-04-22_13-15-00/model_499.pt",
        video_path=None,
    )


def test_training_bundle_round_trip(tmp_path):
    """TrainingBundle round-trips through JSON with the reshaped fields."""
    bundle = _minimal_training_bundle()
    path = os.path.join(tmp_path, "training.json")
    write_bundle_file(bundle, path)

    with open(path) as f:
        data = json.load(f)

    assert data["schema_version"] == SCHEMA_VERSION
    assert data["run"]["framework"] == "rsl_rl"
    assert data["run"]["config"]["physics_backend"] == "newton_mjwarp"
    assert data["run"]["config"]["rendering_backend"] == "none"
    assert data["run"]["config"]["presets"] == []
    assert data["runtime"]["collection_fps"]["mean"] == pytest.approx(1_142_000.0)
    assert data["runtime"]["total_fps"]["mean"] == pytest.approx(1_071_780.0)
    timing = data["runtime"]["environment_step_timing"]
    assert timing["warmup_steps"] == 0
    assert timing["outside_simulation_step_fraction"] == pytest.approx(0.375)
    assert timing["measurement_mode"] == "serialized_synchronized"
    assert "overhead_step_time_s" not in timing
    assert "overhead_fraction" not in timing
    # merged MeanStd: util has no peak, memory does
    assert data["resources"]["gpu_util_pct"]["peak"] is None
    assert data["resources"]["ram_gb"]["peak"] == pytest.approx(24.8)
    assert data["learning"]["success_rate"]["final_raw"] == pytest.approx(0.95)
    assert data["learning"]["success_rate"]["series_per_iter"] == pytest.approx([0.1, 0.5, 0.95])
    assert data["success_rate"] == pytest.approx(0.91)
    assert data["checkpoint_path"].endswith("model_499.pt")
    assert data["video_path"] is None
    assert data["versions"]["sb3"] is None


_HOST_RETURN_TIMING = dict(
    environment_step_time_s=MeanStd(mean=0.1, std=0.01),
    environment_step_fps=MeanStd(mean=100.0, std=1.0),
    simulation_step_time_s=None,
    outside_simulation_step_time_s=None,
    outside_simulation_step_fraction=None,
    environment_step_calls=1,
    simulation_step_calls=None,
    measurement_mode="host_return",
)


@pytest.mark.parametrize(
    ("host_return", "changes", "error"),
    [
        (False, dict(measurement_mode="host_return"), "host_return timing cannot contain"),
        (False, dict(simulation_step_time_s=None), "requires a complete simulation breakdown"),
        (
            False,
            dict(
                outside_simulation_step_time_s=MeanStd(mean=0.02, std=0.005, peak=0.04),
                outside_simulation_step_fraction=0.25,
            ),
            "must equal simulation plus outside-simulation time",
        ),
        (False, dict(outside_simulation_step_fraction=0.3), "must match the aggregate timing ratio"),
        *(
            (True, {field: MeanStd(mean=-1.0, std=0.0)}, "environment step time and FPS must be greater than zero")
            for field in ("environment_step_time_s", "environment_step_fps")
        ),
    ],
)
def test_environment_step_timing_rejects_invalid_measurements(host_return, changes, error):
    timing = EnvironmentStepTiming(**_HOST_RETURN_TIMING) if host_return else _runtime().environment_step_timing
    with pytest.raises(ValueError, match=error):
        dataclasses.replace(timing, **changes)


def test_runtime_bundle_round_trip(tmp_path):
    """RuntimeBundle (no learning) round-trips; framework/max_iterations may be None."""
    bundle = RuntimeBundle(
        run=_run_identity(framework=None, max_iterations=None),
        versions=_versions(),
        hardware=_hardware(),
        runtime=_runtime(),
        resources=_resources(),
    )
    path = os.path.join(tmp_path, "runtime.json")
    write_bundle_file(bundle, path)
    with open(path) as f:
        data = json.load(f)
    assert data["run"]["framework"] is None
    assert data["run"]["max_iterations"] is None
    assert "learning" not in data
    assert data["extra"] is None
    assert data["resources"]["gpu_mem_gb"]["peak"] == pytest.approx(19.2)


def test_startup_bundle_reuses_run_identity(tmp_path):
    """StartupBundle reuses RunIdentity with num_envs/max_iterations/framework unset."""
    bundle = StartupBundle(
        run=RunIdentity(
            run_id="startup_physx_Isaac-Ant-Direct-v0_20260422-131500_seed42",
            framework=None,
            config=RunConfig(physics_backend="physx"),
            task="Isaac-Ant-Direct-v0",
            seed=42,
            start_time_utc="2026-04-22T13:15:00Z",
            end_time_utc="2026-04-22T13:15:48Z",
            duration_s=48.7,
            status="completed",
        ),
        versions=_versions(),
        hardware=_hardware(),
        phases={
            "app_launch": StartupPhase(
                total_time_s=18.4,
                top_functions=[CProfileFunction(name="isaaclab.x:y", own_time_s=1.8, cum_time_s=2.4, calls=4312)],
            ),
            "first_step": StartupPhase(total_time_s=4.1, top_functions=[]),
        },
        config=StartupConfig(top_n=30, whitelist="startup_whitelist.yaml"),
    )
    path = os.path.join(tmp_path, "startup.json")
    write_bundle_file(bundle, path)
    with open(path) as f:
        data = json.load(f)
    assert data["run"]["num_envs"] is None
    assert data["phases"]["app_launch"]["top_functions"][0]["calls"] == 4312


def test_mean_std_rejects_peak_below_mean():
    with pytest.raises(ValueError, match="peak"):
        MeanStd(mean=10.0, std=1.0, peak=5.0)


def test_write_bundle_file_is_atomic(tmp_path, monkeypatch):
    """A failure mid-serialise must not clobber an existing good file."""
    import isaaclab.benchmark.serialize as serialize

    path = os.path.join(tmp_path, "training.json")
    write_bundle_file(_minimal_training_bundle(), path)
    with open(path) as fh:
        good = fh.read()

    # Force json.dump to blow up after the temp file is opened.
    def _boom(*a, **k):
        raise RuntimeError("disk full")

    monkeypatch.setattr(serialize.json, "dump", _boom)
    with pytest.raises(RuntimeError):
        write_bundle_file(_minimal_training_bundle(), path)

    # Original file is intact; no leftover .tmp.
    with open(path) as fh:
        assert fh.read() == good
    assert not os.path.exists(path + ".tmp")


def test_run_config_presets_round_trip(tmp_path):
    """RunConfig.presets is an open-ended token list; defaults to [] and round-trips."""
    assert RunConfig(physics_backend="physx").presets == []
    cfg = RunConfig(
        physics_backend="newton_mjwarp",
        rendering_backend="ovrtx",
        presets=["rgb", "ovrtx"],
        physics_solvers=["newton_mjwarp", "newton_vbd"],
        physics_coupling="proxy",
    )
    base = _minimal_training_bundle()
    bundle = dataclasses.replace(base, run=dataclasses.replace(base.run, config=cfg))
    path = os.path.join(tmp_path, "training.json")
    write_bundle_file(bundle, path)
    with open(path) as f:
        data = json.load(f)
    assert data["run"]["config"]["presets"] == ["rgb", "ovrtx"]
    assert data["run"]["config"]["physics_solvers"] == ["newton_mjwarp", "newton_vbd"]
    assert data["run"]["config"]["physics_coupling"] == "proxy"
    assert RunConfig(**data["run"]["config"]) == cfg
    assert RunConfig(physics_backend="newton_mjwarp").physics_coupling is None
    assert "sensor_dtype" not in data["run"]["config"]
    assert "sensor_resolution" not in data["run"]["config"]
