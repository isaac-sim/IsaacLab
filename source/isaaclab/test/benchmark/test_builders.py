# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for benchmark bundle builders (Isaac-Sim-free)."""

import json
import statistics

import pytest

from isaaclab.benchmark import builders
from isaaclab.benchmark.schema import (
    GpuDeviceInfo,
    Hardware,
    MeanStd,
    Resources,
    RunConfig,
    StartupTime,
    Versions,
)
from isaaclab.benchmark.serialize import write_bundle_file

pytestmark = pytest.mark.pr


def _versions():
    return Versions(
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
    )


def _hardware():
    return Hardware(
        hostname="h",
        gpu_devices=[GpuDeviceInfo(name="g", mem_gb=80.0, compute_cap="9.0")],
        cpu_name="c",
        cpu_count=64,
        ram_gb=512.0,
    )


def _resources():
    return Resources(
        gpu_util_pct=MeanStd(80.0, 5.0),
        gpu_mem_gb=MeanStd(10.0, 0.5, 12.0),
        cpu_util_pct=MeanStd(30.0, 4.0),
        ram_gb=MeanStd(20.0, 1.0, 24.0),
    )


def test_build_runtime_uses_effective_aggregate_throughput_when_requested():
    """Aggregate throughput should divide total work by total wall time."""
    rt = builders.build_runtime(
        startup_time_s=StartupTime(0.1, 0.2, 0.3),
        iteration_times_s=[1.0, 3.0],
        collection_fps=[8.0, 8.0 / 3.0],
        total_fps=[8.0, 8.0 / 3.0],
        steps_per_iteration=8,
        aggregate_throughput=True,
    )

    assert rt.iterations_completed == 2
    assert rt.total_wall_time_s == pytest.approx(4.0)
    assert rt.total_fps.mean == pytest.approx(4.0)
    assert rt.total_fps.std == pytest.approx(statistics.stdev([8.0, 8.0 / 3.0]))
    assert rt.collection_fps.mean == pytest.approx(4.0)
    assert rt.collection_fps.std == pytest.approx(statistics.stdev([8.0, 8.0 / 3.0]))
    assert rt.iterations_per_s.mean == pytest.approx(0.5)


@pytest.mark.parametrize("synchronized", [True, False], ids=["serialized_synchronized", "host_return"])
def test_build_runtime_adds_environment_step_timing(synchronized):
    simulation = dict(simulation_step_times_s=[0.5, 0.5], simulation_step_calls=8) if synchronized else {}
    rt = builders.build_runtime(
        startup_time_s=StartupTime(0.1, 0.2, 0.3),
        iteration_times_s=[2.0],
        collection_fps=[4.0],
        total_fps=[4.0],
        steps_per_iteration=8,
        frames_per_environment_step=8,
        environment_step_warmup_steps=3,
        environment_step_times_s=[1.0, 2.0],
        **simulation,
    )

    timing = rt.environment_step_timing
    assert timing is not None
    assert timing.environment_step_time_s.mean == pytest.approx(1.5)
    assert timing.environment_step_time_s.std == pytest.approx(2**-0.5)
    assert timing.environment_step_fps.mean == pytest.approx(16.0 / 3.0)
    assert timing.environment_step_fps.std == pytest.approx(statistics.stdev([8.0, 4.0]))
    assert timing.environment_step_calls == 2
    if synchronized:
        assert timing.simulation_step_time_s.mean == pytest.approx(0.5)
        assert timing.outside_simulation_step_time_s.mean == pytest.approx(1.0)
        assert timing.outside_simulation_step_fraction == pytest.approx(2.0 / 3.0)
        assert timing.simulation_step_calls == 8
        assert timing.measurement_mode == "serialized_synchronized"
    else:
        assert timing.simulation_step_time_s is None
        assert timing.outside_simulation_step_time_s is None
        assert timing.outside_simulation_step_fraction is None
        assert timing.simulation_step_calls is None
        assert timing.measurement_mode == "host_return"


_TIMED = dict(iteration_times_s=[2.0], collection_fps=[4.0], total_fps=[4.0], frames_per_environment_step=8)
_UNTIMED = dict(iteration_times_s=[], collection_fps=[], total_fps=[], frames_per_environment_step=8)


@pytest.mark.parametrize(
    ("kwargs", "error"),
    [
        (
            dict(
                _TIMED, environment_step_times_s=[1.0, 2.0], simulation_step_times_s=[1.1, 1.5], simulation_step_calls=2
            ),
            "simulation time cannot exceed environment-step time",
        ),
        *(
            (
                dict(
                    _TIMED, environment_step_times_s=[1.0, 2.0], simulation_step_times_s=times, simulation_step_calls=2
                ),
                "simulation_step_times_s must contain only positive samples",
            )
            for times in ([], [0.0, 0.5], [-0.1, 0.5])
        ),
        (
            dict(_TIMED, environment_step_times_s=[1.0], simulation_step_times_s=[0.5], simulation_step_calls=0),
            "simulation_step_calls must be greater than zero",
        ),
        (dict(_UNTIMED, environment_step_times_s=[]), "No environment-step timing samples remained after warm-up"),
        *(
            (
                dict(_UNTIMED, environment_step_times_s=times),
                "environment_step_times_s must contain only positive samples",
            )
            for times in ([0.0], [-1.0])
        ),
        *(
            (
                dict(_TIMED, simulation_step_times_s=times, simulation_step_calls=calls),
                "environment_step_times_s is required with simulation timing",
            )
            for times, calls in (([0.5], None), (None, 1))
        ),
    ],
)
def test_build_runtime_rejects_invalid_step_timing(kwargs, error):
    with pytest.raises(ValueError, match=error):
        builders.build_runtime(startup_time_s=StartupTime(0.1, 0.2, 0.3), steps_per_iteration=8, **kwargs)


def test_build_learning_includes_success_rate_curve():
    learning = builders.build_learning(
        reward_series=[1.0, 2.0],
        ep_length_series=[10.0, 20.0],
        success_rate_series=[0.1, 0.5, 0.9],
        ema_alpha=0.25,
    )

    assert learning.success_rate is not None
    assert learning.success_rate.final_raw == pytest.approx(0.9)
    # alpha weights the new sample: 0.1 -> 0.25 * 0.5 + 0.75 * 0.1 = 0.2 -> 0.25 * 0.9 + 0.75 * 0.2 = 0.375.
    assert learning.success_rate.final_ema == pytest.approx(0.375)
    assert learning.success_rate.series_per_iter == pytest.approx([0.1, 0.5, 0.9])
    # An absent success-rate series leaves the curve out.
    absent = builders.build_learning(
        reward_series=[1.0], ep_length_series=[10.0], success_rate_series=[], ema_alpha=0.1
    )
    assert absent.success_rate is None


def test_build_learning_keep_series_false():
    learning = builders.build_learning(
        reward_series=[1.0, 2.0],
        ep_length_series=[10.0],
        success_rate_series=[0.25, 0.75],
        ema_alpha=0.1,
        keep_series=False,
    )
    assert learning.reward.series_per_iter is None
    assert learning.ep_length.series_per_iter is None
    assert learning.success_rate is not None
    assert learning.success_rate.final_raw == pytest.approx(0.75)
    assert learning.success_rate.series_per_iter is None


def test_build_training_bundle_round_trips(tmp_path):
    run = builders.build_run_identity(
        run_id="x",
        framework="rsl_rl",
        config=RunConfig(physics_backend="physx", physics_solvers=["physx"]),
        task="t",
        seed=0,
        start_utc="2026-04-22T13:15:00+00:00",
        end_utc="2026-04-22T13:16:00+00:00",
        num_envs=16,
        max_iterations=5,
    )
    rt = builders.build_runtime(
        startup_time_s=StartupTime(1.0, 2.0, 0.5),
        iteration_times_s=[1.0, 1.0],
        collection_fps=[100.0],
        total_fps=[90.0],
        steps_per_iteration=24,
    )
    learning = builders.build_learning(reward_series=[1.0, 2.0, 3.0], ep_length_series=[10.0, 12.0], ema_alpha=0.1)
    bundle = builders.build_training_bundle(
        run=run,
        versions=_versions(),
        hardware=_hardware(),
        runtime=rt,
        resources=_resources(),
        learning=learning,
        success_rate=0.9,
        checkpoint_path="m.pt",
    )
    assert bundle.learning.reward.final_raw == pytest.approx(3.0)
    path = tmp_path / "training.json"
    write_bundle_file(bundle, str(path))
    data = json.loads(path.read_text())
    assert data["run"]["duration_s"] == pytest.approx(60.0)
    assert data["success_rate"] == pytest.approx(0.9)
    assert data["runtime"]["total_fps"]["mean"] == pytest.approx(90.0)
