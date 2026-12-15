# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

#
# Command to run:
# uv run --no-sync python scripts/benchmarks/benchmark_sensor_timing.py [SCENARIO ...]
#

"""Time OVRTX cameras and lidars together on the render benchmark task.

Each scenario runs ``runtime.py`` once with render and physics profiling. The profile is split at each
environment step: a step owns every renderer and physics sample recorded since the previous step. The report
gives wall time per simulated second, the time and calls each step spends on camera renders, lidar captures,
pose uploads, and physics, the number of renderer engines, startup time, peak GPU memory, and the share of
lidar rays that hit something.

Scenario names read ``<sensors>[_<engines>]_<update>_<rates>``:

- sensors: a camera count (``1cam``, ``2cam``, ``4cam``), a lidar (``rotary`` or ``solid``), or both, such as
  ``2cam_rotary``;
- engines, only when cameras and a lidar run together: ``split`` keeps the lidar on its own engine (the
  default), ``shared`` gives the cameras the lidar's renderer configuration so both use one engine, and
  ``ovstage`` also shares one OVStage between that engine and OvPhysX physics;
- update: ``lazy`` renders a sensor when its data is read; ``eager`` updates sensors on every physics step;
- rates: ``every`` lets each sensor update whenever it is asked; ``staggered`` runs cameras at 30 Hz and lidars
  at 10 Hz. Eager lidar runs only support ``every``.
"""

import argparse
import fnmatch
import json
import logging
import math
import os
import site
import statistics
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

from isaaclab.benchmark.stepping import ENVIRONMENT_STEP_PROFILE_SCOPE, PROFILE_SCOPE_PREFIXES

TASK_NAME = "Isaac-RenderBenchmark-Franka-Cabinet"

CAMERA_COUNTS = (0, 1, 2, 4)
"""Cameras per environment. Copies of the task's camera share one renderer."""

LIDAR_PRESETS = {"rotary": "lidar_rotary", "solid": "lidar_solid_state"}
"""Scenario label of each lidar, mapped to the task preset that adds it."""

ENGINES = ("split", "shared", "ovstage")
UPDATES = ("lazy", "eager")
RATES = ("every", "staggered")

CAMERA_PERIOD_S = 1.0 / 30.0
"""Camera update period in ``staggered`` scenarios [s]: every 4th physics step of the task."""

LIDAR_PERIOD_S = 0.1
"""Lidar update period in ``staggered`` scenarios [s]: one update per scan of the lidar presets."""

STEP_PADDING = 5
"""Environment steps discarded at each end of a run. The first steps compile kernels and fill caches."""

STEP_SCOPE = ENVIRONMENT_STEP_PROFILE_SCOPE
"""Timer that closes each environment step."""

SCOPES = {name: scope for name, scope in PROFILE_SCOPE_PREFIXES.items() if scope != STEP_SCOPE}
"""Report name of each timer that runs inside an environment step, such as ``render_lidar``."""

TABLE_COLUMNS = (
    ("ENGINES", "renderer_count"),
    ("WALL/SIM", "wall_s_per_sim_s"),
    ("STEP ms", "step_ms"),
    ("CAMERA ms", "render_ms_per_step"),
    ("LIDAR ms", "render_lidar_ms_per_step"),
    ("POSES ms", "update_transforms_ms_per_step"),
    ("PHYSICS ms", "physics_ms_per_step"),
    ("RENDERS", "render_calls_per_step"),
    ("CAPTURES", "render_lidar_calls_per_step"),
    ("UPLOADS", "update_transforms_calls_per_step"),
    ("STARTUP s", "env_creation_s"),
    ("GPU GB", "gpu_mem_peak_gb"),
    ("HITS", "lidar_valid_return_fraction"),
)
"""``(heading, record key)`` of each table column. Times and calls are per environment step."""

# Resolved from this file rather than the working directory, so the script runs from anywhere.
SCRIPT_DIR = Path(__file__).resolve().parent
RUNTIME_SCRIPT = SCRIPT_DIR / "runtime.py"
OUTPUT_PATH = SCRIPT_DIR.parent.parent / "benchmarks" / "sensor_timing"

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Scenario:
    """One sensor setup to time. The module docstring describes each field's values."""

    num_cameras: int
    lidar: str | None
    engines: str | None
    update: str
    rates: str

    @property
    def name(self) -> str:
        """Scenario name, ``<sensors>[_<engines>]_<update>_<rates>``."""
        parts = [f"{self.num_cameras}cam"] if self.num_cameras else []
        parts += [part for part in (self.lidar, self.engines) if part]
        return "_".join([*parts, self.update, self.rates])


SCENARIOS = [
    Scenario(num_cameras, lidar, engines, update, rates)
    for num_cameras in CAMERA_COUNTS
    for lidar in (None, *LIDAR_PRESETS)
    if num_cameras or lidar
    for engines in (ENGINES if num_cameras and lidar else (None,))
    for update in UPDATES
    for rates in RATES
    # Eager updates force OVRTX lidar captures even before the configured period expires.
    if not (lidar and update == "eager" and rates == "staggered")
]
"""Every scenario, in report order."""


def scenario_overrides(scenario: Scenario, physics: str | None = None) -> list[str]:
    """Return the Hydra arguments that configure the task for a scenario.

    Args:
        scenario: Scenario to configure.
        physics: Physics preset, or ``None`` for the task default. ``ovstage`` scenarios always use ``ovphysx``,
            which a shared OVStage requires.

    Returns:
        Arguments for ``runtime.py``, such as ``presets=rgb,lidar_rotary`` and ``env.num_cameras=2``.
    """
    presets = ["rgb"] + ([LIDAR_PRESETS[scenario.lidar]] if scenario.lidar else [])
    overrides = ["renderer=ovrtx", f"presets={','.join(presets)}", f"env.num_cameras={scenario.num_cameras}"]
    if scenario.engines == "ovstage":
        physics = "ovphysx"
    if physics:
        overrides.append(f"physics={physics}")
    if scenario.engines in ("shared", "ovstage"):
        # Equal renderer configurations share one renderer, so the cameras join the lidar's engine.
        overrides.append("env.scene.tiled_camera.renderer_cfg.motion_bvh=auto")
    if scenario.update == "eager":
        overrides.append("env.scene.lazy_sensor_update=false")
    if scenario.rates == "staggered":
        if scenario.num_cameras:
            overrides.append(f"env.scene.tiled_camera.update_period={CAMERA_PERIOD_S!r}")
        if scenario.lidar:
            overrides.append(f"env.scene.lidar.update_period={LIDAR_PERIOD_S!r}")
    return overrides


def scenario_environment(scenario: Scenario, resolution: int) -> dict[str, str]:
    """Return the environment variables a scenario's run adds to this process's environment.

    Args:
        scenario: Scenario to run.
        resolution: Width and height of each camera tile [px].

    Returns:
        Variables that turn on the benchmark animation and profiling, set the camera resolution, and select
        the OVStage route of ``ovstage`` scenarios.
    """
    # Pin both flags so a parent shell cannot change the scenario's stage routing.
    ovstage = "1" if scenario.engines == "ovstage" else "0"
    env = {
        "ISAAC_LAB_SHARE_OVSTAGE": ovstage,
        "ISAAC_LAB_OVRTX_USE_OVSTAGE": ovstage,
        "BENCHMARK_MODE": "physics_render",
        "ISAACLAB_RENDER_PROFILE": "1",
        "ISAACLAB_PHYSICS_PROFILE": "1",
        "NEWTON_USE_CUDA_GRAPH": "0",
        "BENCHMARK_RENDER_RESOLUTION": str(resolution),
        "BENCHMARK_SAVE_IMAGE": "0",
        "OMNI_KIT_ACCEPT_EULA": "YES",
    }
    # Launch OVRTX the way benchmark_renderer.py does.
    omniclient = Path(site.getsitepackages()[0]) / "ovrtx/bin/plugins/omni.client.lib/libomniclient.so"
    if sys.platform.startswith("linux") and omniclient.exists():
        env["LD_PRELOAD"] = str(omniclient)
    return env


def parse_steps(timings: list) -> list[dict[str, float]]:
    """Split ordered profile samples into environment steps.

    A step's timer closes after the renders and physics steps it ran, so every sample recorded after one
    step sample, up to and including the next, belongs to that next step. Samples after the last step
    sample belong to no complete step and are dropped.

    Args:
        timings: ``[scope, elapsed_ms]`` pairs in recorded order, as ``profile_timings.json`` stores them.

    Returns:
        One dict per environment step. ``step_ms`` is the step's wall time [ms]. Each :data:`SCOPES` name holds
        the summed time of its samples in the step [ms], and ``<name>_calls`` their count.

    Raises:
        ValueError: If an entry is not a ``[scope, elapsed_ms]`` pair with a finite, nonnegative time.
    """
    names = {scope: name for name, scope in SCOPES.items()}
    steps: list[dict[str, float]] = []
    pending = _empty_step()
    for entry in timings:
        if not isinstance(entry, (list, tuple)) or len(entry) != 2:
            raise ValueError(f"Expected a [scope, elapsed_ms] pair, got {entry!r}.")
        scope, elapsed_ms = entry
        if type(elapsed_ms) not in (int, float) or not math.isfinite(elapsed_ms) or elapsed_ms < 0:
            raise ValueError(f"Expected a finite nonnegative time [ms] for {scope!r}, got {elapsed_ms!r}.")
        if scope == STEP_SCOPE:
            steps.append(pending | {"step_ms": elapsed_ms})
            pending = _empty_step()
        elif (name := names.get(scope)) is not None:
            pending[name] += elapsed_ms
            pending[f"{name}_calls"] += 1
    return steps


def _empty_step() -> dict[str, float]:
    """Return a step with no time and no calls in any scope."""
    return {name: 0.0 for name in SCOPES} | {f"{name}_calls": 0 for name in SCOPES}


def summarize(steps: list[dict[str, float]], bundle: dict) -> dict:
    """Reduce measured steps and the run's result bundle to one scenario's report.

    Args:
        steps: Measured steps from :func:`parse_steps`, padding removed. Must be non-empty.
        bundle: The run's runtime bundle, as ``runtime.py`` writes it.

    Returns:
        Mean step wall time [ms] and wall time per simulated second; time [ms] and calls per step, and time
        per call [ms], for each :data:`SCOPES` name; renderer count; environment creation time [s]; peak GPU
        memory [GB]; and each lidar's ``<sensor>_valid_return_fraction``.
    """
    extra = bundle["extra"]
    step_ms = statistics.mean(step["step_ms"] for step in steps)
    summary = {
        "steps": len(steps),
        "step_ms": step_ms,
        "wall_s_per_sim_s": step_ms / 1000.0 / extra["environment_step_dt_s"],
        "renderer_count": extra.get("renderer_count"),
        "env_creation_s": bundle["runtime"]["startup_time_s"]["env_creation"],
        "gpu_mem_peak_gb": bundle["resources"]["gpu_mem_gb"].get("peak"),
    }
    for name in SCOPES:
        total_ms = sum(step[name] for step in steps)
        calls = sum(step[f"{name}_calls"] for step in steps)
        summary[f"{name}_ms_per_step"] = total_ms / len(steps)
        summary[f"{name}_calls_per_step"] = calls / len(steps)
        summary[f"{name}_ms_per_call"] = total_ms / calls if calls else None
    return summary | {key: value for key, value in extra.items() if key.endswith("_valid_return_fraction")}


def read_run(output_dir: Path, num_steps: int) -> dict | None:
    """Summarize the profile and result bundle that one run wrote.

    Args:
        output_dir: Directory passed to ``runtime.py`` as ``--output_path``.
        num_steps: Steps to measure after skipping :data:`STEP_PADDING` steps.

    Returns:
        The summary from :func:`summarize`, or ``None`` if the run left no usable measurements.
    """
    profile_path = output_dir / "profile_timings.json"
    bundles = sorted(output_dir.glob("benchmark_runtime*.json"))
    if not profile_path.exists() or not bundles:
        logger.error(f"No profile and result bundle in {output_dir}.")
        return None
    try:
        with open(profile_path) as file:
            steps = parse_steps(json.load(file)["timings_ms"])
        expected = num_steps + 2 * STEP_PADDING
        if len(steps) != expected:
            logger.error("Expected %d environment steps in %s, got %d.", expected, profile_path, len(steps))
            return None
        with open(bundles[0]) as file:
            bundle = json.load(file)
        return summarize(steps[STEP_PADDING:-STEP_PADDING], bundle)
    except (KeyError, TypeError, ValueError) as error:
        logger.error(f"Unusable measurements in {output_dir}: {error!r}")
        return None


def run_scenario(scenario: Scenario, args: argparse.Namespace) -> dict | None:
    """Run one scenario through ``runtime.py`` and summarize its measurements.

    Args:
        scenario: Scenario to run.
        args: Parsed command-line arguments.

    Returns:
        The summary from :func:`read_run`, or ``None`` if the run failed.
    """
    output_dir = OUTPUT_PATH / scenario.name
    output_dir.mkdir(parents=True, exist_ok=True)
    # A run must report its own measurements, never a previous run's.
    for stale in output_dir.glob("*.json"):
        stale.unlink()
    log_path = OUTPUT_PATH / f"{scenario.name}.log"

    cmd = [
        sys.executable,
        str(RUNTIME_SCRIPT),
        "--task",
        args.task,
        "--num_envs",
        str(args.num_envs),
        "--warmup_steps",
        "0",
        "--num_steps",
        str(args.num_steps + 2 * STEP_PADDING),
        "--output_path",
        str(output_dir),
        # read_run looks for the schema bundle's file name.
        "--benchmark_formatter",
        "schema",
        *scenario_overrides(scenario, args.physics),
    ]
    env = dict(os.environ) | scenario_environment(scenario, args.resolution)
    # Keep a device the caller chose; otherwise render on the first one, as benchmark_renderer.py does.
    env.setdefault("CUDA_VISIBLE_DEVICES", "0")

    with open(log_path, "w") as file:
        process = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env, text=True)
        try:
            with process.stdout:
                for line in process.stdout:
                    file.write(line)
                    if args.verbose:
                        logger.info("%s", line.rstrip())
            return_code = process.wait()
        except BaseException:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
            raise
    if return_code != 0:
        logger.error(f"Failed with exit code {return_code}, see {log_path} for details.")
        return None
    return read_run(output_dir, args.num_steps)


def build_record(scenario: Scenario, summary: dict | None) -> dict:
    """Combine a scenario with its outcome for reporting.

    Args:
        scenario: Scenario that ran.
        summary: Summary from :func:`run_scenario`, or ``None`` if the run failed.

    Returns:
        The scenario's name and settings, plus either its summary or the log to inspect.
    """
    record = {"name": scenario.name} | asdict(scenario)
    if summary is None:
        return record | {"status": "failed", "log": str(OUTPUT_PATH / f"{scenario.name}.log")}
    return record | {"status": "ok"} | summary


def format_table(records: list[dict]) -> list[str]:
    """Render records as an aligned text table, one row per scenario.

    Args:
        records: Records from :func:`build_record`, in report order.

    Returns:
        The heading, separators, and one row per record. A missing value reads ``-``.
    """
    name_width = max([len("SCENARIO")] + [len(record["name"]) for record in records])
    widths = [max(len(heading), 8) for heading, _ in TABLE_COLUMNS]

    def row(name: str, cells: list[str]) -> str:
        return f"| {name:<{name_width}} | " + " | ".join(f"{cell:>{w}}" for cell, w in zip(cells, widths)) + " |"

    separator = "|" + "-" * (name_width + 2) + "|" + "|".join("-" * (width + 2) for width in widths) + "|"
    lines = [row("SCENARIO", [heading for heading, _ in TABLE_COLUMNS]), separator]
    for record in records:
        if record["status"] == "ok":
            lines.append(row(record["name"], [_format_cell(record.get(key)) for _, key in TABLE_COLUMNS]))
        else:
            lines.append(f"| {record['name']:<{name_width}} | FAILED, see {record['log']}")
    lines.append(separator)
    return lines


def _format_cell(value) -> str:
    """Format one table value: two decimals for a float, ``-`` when missing."""
    if value is None:
        return "-"
    return f"{value:.2f}" if isinstance(value, float) else str(value)


def select_scenarios(patterns: list[str]) -> list[Scenario]:
    """Return the scenarios matching any glob, in report order.

    Args:
        patterns: ``fnmatch`` globs over scenario names.

    Returns:
        Matching scenarios, each once.

    Raises:
        ValueError: If a glob matches no scenario.
    """
    for pattern in patterns:
        if not any(fnmatch.fnmatch(scenario.name, pattern) for scenario in SCENARIOS):
            raise ValueError(f"No scenario found matching: {pattern}")
    return [scenario for scenario in SCENARIOS if any(fnmatch.fnmatch(scenario.name, p) for p in patterns)]


def _build_arg_parser() -> argparse.ArgumentParser:
    """Build the CLI parser, kept separate from module import so tests can import pure helpers."""
    parser = argparse.ArgumentParser("IsaacLab Benchmark: Sweep camera and lidar timing")
    parser.add_argument(
        "--num_steps",
        type=int,
        default=24,
        help="Environment steps to measure. A multiple of 6 holds a whole number of every staggered sensor period.",
    )
    parser.add_argument("--num_envs", type=int, default=256, help="Number of environments")
    parser.add_argument("--resolution", type=int, default=128, help="Camera width and height [px]")
    parser.add_argument(
        "--physics", default=None, help="Physics preset, such as ovphysx. ovstage scenarios always use ovphysx."
    )
    parser.add_argument("--task", default=TASK_NAME, help="Gym task id to profile")
    parser.add_argument("-v", "--verbose", action="store_true", help="Stream each run's output")
    parser.add_argument("--json", action="store_true", help="Write results to stdout as JSON instead of a table")
    parser.add_argument("scenario", nargs="*", help="Scenario names or globs to run; none lists the scenarios")
    return parser


def main() -> None:
    """Parse CLI arguments, run the selected scenarios, and report their results."""
    args = _build_arg_parser().parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if args.num_steps <= 0:
        logger.error("--num_steps must be positive.")
        sys.exit(2)

    if not args.scenario:
        names = [scenario.name for scenario in SCENARIOS]
        if args.json:
            print(json.dumps({"available_scenarios": names}, indent=2))
        else:
            print("Available scenarios:")
            for name in names:
                print("  " + name)
        sys.exit(0)

    try:
        selected = select_scenarios(args.scenario)
    except ValueError as error:
        logger.error("%s", error)
        sys.exit(1)

    records = []
    for scenario in selected:
        logger.info("scenario: %s", scenario.name)
        logger.info("  %s", " ".join(scenario_overrides(scenario, args.physics)))
        try:
            summary = run_scenario(scenario, args)
        except KeyboardInterrupt:
            sys.exit(130)
        records.append(build_record(scenario, summary))
        for key, value in (summary or {}).items():
            if key.endswith("_valid_return_fraction") and value == 0.0:
                sensor = key.removesuffix("_valid_return_fraction")
                logger.warning("'%s' returned no hits, so its timings measure an empty scan.", sensor)

    if args.json:
        report = {
            "task": args.task,
            "num_envs": args.num_envs,
            "num_steps": args.num_steps,
            "resolution": args.resolution,
            "physics": args.physics,
            "scenarios": records,
        }
        print(json.dumps(report, indent=2))
    else:
        print("")
        for line in format_table(records):
            print(line)
        print("")

    sys.exit(1 if any(record["status"] == "failed" for record in records) else 0)


if __name__ == "__main__":
    main()
