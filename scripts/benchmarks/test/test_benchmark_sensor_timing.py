# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for ``scripts/benchmarks/benchmark_sensor_timing.py`` that need no GPU.

Running a scenario launches OVRTX, so these tests resolve scenario overrides into the task configuration and
exercise the parsing, reporting, and CLI paths with recorded measurements instead.
"""

import importlib.util
import io
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[3]
SCRIPT_PATH = ROOT / "scripts" / "benchmarks" / "benchmark_sensor_timing.py"


@pytest.fixture(scope="module")
def sweep():
    """Import ``benchmark_sensor_timing.py`` as a module, bypassing its CLI entry point."""
    spec = importlib.util.spec_from_file_location("benchmark_sensor_timing", SCRIPT_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    yield module
    sys.modules.pop(spec.name, None)


def _scenario(sweep, name: str):
    return next(scenario for scenario in sweep.SCENARIOS if scenario.name == name)


@pytest.mark.parametrize(
    "name",
    [
        "1cam_lazy_every",
        "solid_lazy_staggered",
        "1cam_eager_staggered",
        "2cam_rotary_split_eager_every",
        "4cam_solid_shared_lazy_staggered",
        "1cam_rotary_ovstage_lazy_every",
    ],
)
def test_scenario_overrides_configure_what_the_name_says(sweep, name):
    """Every part of a scenario name reaches the task configuration through the run's Hydra arguments."""
    from isaaclab_ov.physics import OvPhysxCfg
    from isaaclab_ov.renderers import OVRTXRendererCfg

    from isaaclab_tasks.utils.hydra import resolve_task_config

    scenario = _scenario(sweep, name)
    cfg, _ = resolve_task_config(sweep.TASK_NAME, "", overrides=sweep.scenario_overrides(scenario))
    camera, lidar = cfg.scene.tiled_camera, cfg.scene.lidar
    staggered = scenario.rates == "staggered"
    ovstage = scenario.engines == "ovstage"

    assert cfg.num_cameras == scenario.num_cameras
    assert isinstance(camera.renderer_cfg, OVRTXRendererCfg)
    if scenario.num_cameras:
        assert camera.update_period == pytest.approx(1.0 / 30.0 if staggered else 0.0)
    if scenario.lidar is None:
        assert lidar is None
    else:
        assert lidar.scan_type == {"rotary": "rotary", "solid": "solidState"}[scenario.lidar]
        assert lidar.update_period == pytest.approx(0.1 if staggered else 0.0)
    if scenario.engines is not None:
        # Equal renderer configurations share one renderer, and so one engine.
        assert (camera.renderer_cfg == lidar.renderer_cfg) == (scenario.engines != "split")
    assert cfg.scene.lazy_sensor_update == (scenario.update == "lazy")
    assert isinstance(cfg.sim.physics, OvPhysxCfg) == ovstage
    env = sweep.scenario_environment(scenario, resolution=128)
    assert env["ISAAC_LAB_SHARE_OVSTAGE"] == ("1" if ovstage else "0")
    assert env["ISAAC_LAB_OVRTX_USE_OVSTAGE"] == ("1" if ovstage else "0")


def test_parse_steps_gives_each_step_the_samples_it_closes(sweep):
    """Samples belong to the next environment-step sample; samples after the last one are dropped."""
    step, scopes = sweep.STEP_SCOPE, sweep.SCOPES
    timings = [
        [scopes["physics"], 1.0],
        [scopes["update_transforms"], 0.5],
        [scopes["render"], 2.0],
        [step, 5.0],
        [scopes["physics"], 1.5],
        [scopes["render_lidar"], 3.0],
        [scopes["render_lidar"], 4.0],
        ["Unrelated::scope", 9.0],
        [step, 10.0],
        [scopes["render"], 7.0],
    ]
    empty = {"render": 0.0, "render_lidar": 0.0, "update_transforms": 0.0, "physics": 0.0}
    empty |= {f"{name}_calls": 0 for name in empty}

    assert sweep.parse_steps(timings) == [
        empty
        | {"step_ms": 5.0, "physics": 1.0, "physics_calls": 1, "update_transforms": 0.5}
        | {"update_transforms_calls": 1, "render": 2.0, "render_calls": 1},
        empty | {"step_ms": 10.0, "physics": 1.5, "physics_calls": 1, "render_lidar": 7.0, "render_lidar_calls": 2},
    ]


@pytest.mark.parametrize("entry", [["IsaacLab::Env::step", -1.0], ["IsaacLab::Env::step", float("nan")], ["x"]])
def test_parse_steps_rejects_malformed_samples(sweep, entry):
    with pytest.raises(ValueError, match="Expected"):
        sweep.parse_steps([entry])


def _write_run(output_dir: Path, steps: list[list], extra: dict) -> None:
    """Write the profile and runtime bundle that ``runtime.py`` leaves in a run's output directory."""
    output_dir.mkdir(parents=True, exist_ok=True)
    timings = [sample for samples in steps for sample in samples]
    (output_dir / "profile_timings.json").write_text(json.dumps({"timings_ms": timings}))
    bundle = {
        "runtime": {"startup_time_s": {"env_creation": 12.5}},
        "resources": {"gpu_mem_gb": {"mean": 2.0, "std": 0.1, "peak": 3.0}},
        "extra": extra,
    }
    (output_dir / "benchmark_runtime_task.json").write_text(json.dumps(bundle))


@pytest.mark.parametrize("writes_outputs", [False, True])
def test_run_scenario_reports_only_its_own_measurements(sweep, tmp_path, monkeypatch, writes_outputs):
    """A run gets its scenario's arguments and profiling environment; an earlier run's files never stand in."""
    scenario = _scenario(sweep, "1cam_rotary_shared_lazy_staggered")
    output_dir = tmp_path / scenario.name
    step, scopes = sweep.STEP_SCOPE, sweep.SCOPES
    padding = [[scopes["render"], 100.0], [step, 200.0]]
    measured = [
        [[scopes["physics"], 1.0]] * 2 + [[scopes["update_transforms"], 0.5], [scopes["render"], 3.0], [step, 10.0]],
        [[scopes["physics"], 1.0]] * 2
        + [[scopes["update_transforms"], 0.5]] * 2
        + [[scopes["render"], 3.0], [scopes["render_lidar"], 4.0], [step, 14.0]],
    ]
    extra = {"environment_step_dt_s": 1.0 / 60.0, "renderer_count": 1, "lidar_valid_return_fraction": 0.4}
    _write_run(output_dir, [padding] * 3, extra)
    monkeypatch.setattr(sweep, "OUTPUT_PATH", tmp_path)

    monkeypatch.setenv("ISAAC_LAB_SHARE_OVSTAGE", "1")
    monkeypatch.setenv("ISAAC_LAB_OVRTX_USE_OVSTAGE", "1")

    def launch(cmd, **kwargs):
        assert kwargs["env"]["ISAAC_LAB_SHARE_OVSTAGE"] == "0"
        assert kwargs["env"]["ISAAC_LAB_OVRTX_USE_OVSTAGE"] == "0"
        assert cmd[cmd.index("--output_path") + 1] == str(output_dir)
        assert cmd[cmd.index("--num_steps") + 1] == str(2 + 2 * sweep.STEP_PADDING)
        assert cmd[-len(sweep.scenario_overrides(scenario)) :] == sweep.scenario_overrides(scenario)
        assert kwargs["env"]["BENCHMARK_MODE"] == "physics_render"
        assert kwargs["env"]["ISAACLAB_RENDER_PROFILE"] == kwargs["env"]["ISAACLAB_PHYSICS_PROFILE"] == "1"
        assert not list(output_dir.glob("*.json"))
        if writes_outputs:
            steps = [padding] * sweep.STEP_PADDING + measured + [padding] * sweep.STEP_PADDING
            _write_run(output_dir, steps, extra)
        return SimpleNamespace(stdout=io.StringIO("runtime output\n"), wait=lambda: 0)

    monkeypatch.setattr(sweep.subprocess, "Popen", launch)
    args = sweep._build_arg_parser().parse_args(["--num_steps", "2"])

    summary = sweep.run_scenario(scenario, args)

    assert (tmp_path / f"{scenario.name}.log").read_text() == "runtime output\n"
    if not writes_outputs:
        assert summary is None
        return
    assert summary["steps"] == 2
    assert summary["step_ms"] == pytest.approx(12.0)
    assert summary["wall_s_per_sim_s"] == pytest.approx(12.0 / 1000.0 * 60.0)
    assert summary["render_lidar_ms_per_step"] == pytest.approx(2.0)
    assert summary["render_lidar_calls_per_step"] == pytest.approx(0.5)
    assert summary["render_lidar_ms_per_call"] == pytest.approx(4.0)
    assert summary["update_transforms_calls_per_step"] == pytest.approx(1.5)
    assert summary["physics_ms_per_step"] == pytest.approx(2.0)
    assert (summary["renderer_count"], summary["env_creation_s"], summary["gpu_mem_peak_gb"]) == (1, 12.5, 3.0)
    assert summary["lidar_valid_return_fraction"] == 0.4
    assert scenario.name in "\n".join(sweep.format_table([sweep.build_record(scenario, summary)]))


def test_read_run_rejects_missing_final_padding(sweep, tmp_path):
    """Even a run with enough samples for the mean must finish its trailing padding."""
    _write_run(tmp_path, [[[sweep.STEP_SCOPE, 2.0]]] * (2 * sweep.STEP_PADDING), {"environment_step_dt_s": 0.1})
    assert sweep.read_run(tmp_path, 1) is None


def test_interrupted_sweep_reaps_child_and_exits_unsuccessfully(sweep, tmp_path, monkeypatch):
    from unittest.mock import Mock

    child = Mock()
    child.stdout = io.StringIO()
    child.wait.side_effect = [KeyboardInterrupt, -1]
    monkeypatch.setattr(sweep, "OUTPUT_PATH", tmp_path)
    monkeypatch.setattr(sweep.subprocess, "Popen", lambda *args, **kwargs: child)
    monkeypatch.setattr(sys, "argv", [str(SCRIPT_PATH), "1cam_lazy_every"])
    with pytest.raises(SystemExit) as error:
        sweep.main()
    assert error.value.code == 130
    child.terminate.assert_called_once()
    assert child.wait.call_count == 2
    assert child.stdout.closed


def test_cli_reports_failed_runs_and_empty_scans_without_stopping(sweep, monkeypatch, capsys, caplog):
    """A failed scenario is reported and the sweep goes on; a lidar that hit nothing is called out."""
    failed, empty_scan = "1cam_rotary_split_lazy_every", "1cam_rotary_split_lazy_staggered"
    summaries = {failed: None, empty_scan: {"wall_s_per_sim_s": 1.0, "lidar_valid_return_fraction": 0.0}}
    monkeypatch.setattr(sweep, "run_scenario", lambda scenario, args: summaries[scenario.name])
    monkeypatch.setattr(sys, "argv", [str(SCRIPT_PATH), "--json", "1cam_rotary_split_lazy_*"])

    with pytest.raises(SystemExit) as error:
        sweep.main()

    captured = capsys.readouterr()
    records = json.loads(captured.out)["scenarios"]
    assert error.value.code == 1
    assert [(record["name"], record["status"]) for record in records] == [(failed, "failed"), (empty_scan, "ok")]
    assert "'lidar' returned no hits" in caplog.text


def _run_cli(args: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(SCRIPT_PATH), *args], capture_output=True, text=True, cwd=ROOT, timeout=60
    )


def test_cli_lists_unique_scenarios_and_rejects_unmatched_globs():
    """Without a scenario, the CLI lists every name once; a glob that matches none fails before any run."""
    listing = _run_cli(["--json"])
    unmatched = _run_cli(["does-not-exist-*"])

    names = json.loads(listing.stdout)["available_scenarios"]
    assert listing.returncode == 0
    # Each scenario writes to a directory named after it.
    assert len(names) == len(set(names))
    assert "1cam_eager_staggered" in names
    assert not any(name.endswith("_eager_staggered") and ("rotary" in name or "solid" in name) for name in names)
    assert unmatched.returncode == 1
    assert "No scenario found matching: does-not-exist-*" in unmatched.stderr
