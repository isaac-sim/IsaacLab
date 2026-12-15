# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

r"""Benchmark environment runtime (random actions, no policy).

Standalone script that steps an Isaac Lab environment with random actions. The
schema formatter emits a :class:`~isaaclab.benchmark.RuntimeBundle`;
other selected formatters receive equivalent measurement phases.
Supports all physics backends (PhysX, Newton/MJWarp, Newton/Kamino, OVPhysX)
via Hydra preset tokens — no ``--rl_library`` dispatch needed.

Usage example::

    uv run isaaclab benchmark runtime \\
        --task Isaac-Cartpole-Direct \\
        --num_envs 16 --num_steps 1000 --warmup_steps 50 \\
        presets=newton_mjwarp

Use ``isaaclab benchmark runtime_multigpu`` to measure rank 0 while every GPU steps an
independent workload; see :mod:`isaaclab.benchmark.entrypoints.multigpu`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from isaaclab.benchmark import BenchmarkResult

import argparse
import os
import sys
from pathlib import Path


def _parse_args(argv: list[str]) -> tuple[argparse.Namespace, list[str]]:
    """Parse benchmark arguments and retain Hydra overrides in ``sys.argv``.

    Args:
        argv: Command-line arguments excluding the script path.

    Returns:
        Parsed arguments and the remaining Hydra overrides.
    """
    from isaaclab.app import add_launcher_args
    from isaaclab.benchmark.cli import parse_non_negative_int, parse_positive_int
    from isaaclab.benchmark.distributed import add_distributed_arg

    from isaaclab_tasks.utils import setup_preset_cli

    parser = argparse.ArgumentParser(description="Benchmark environment runtime (random actions, no policy).")
    help_requested = "-h" in argv or "--help" in argv
    parser.add_argument("--task", type=str, required=not help_requested, help="Gym task id to benchmark.")
    parser.add_argument("--num_envs", type=int, default=None, help="Number of parallel environments.")
    parser.add_argument(
        "--num_steps", type=parse_positive_int, default=1000, help="Number of environment steps to benchmark."
    )
    parser.add_argument(
        "--warmup_steps",
        type=parse_non_negative_int,
        default=50,
        help="Exact number of environment steps to exclude from timing; zero measures the first step.",
    )
    parser.add_argument(
        "--measure_sync_step",
        action="store_true",
        help="Measure a serialized synchronized simulation and outside-simulation step breakdown.",
    )
    parser.add_argument("--seed", type=int, default=None, help="Environment seed.")
    parser.add_argument("--output_path", type=str, default=".", help="Directory to write the output JSON.")
    parser.add_argument(
        "--benchmark_formatter",
        type=str,
        default="schema",
        help=(
            "Output format(s): comma-separated list of 'schema' (default, the typed benchmark bundle),"
            " 'omniperf', 'osmo', 'json', 'summary'."
            " Example: 'schema,omniperf'."
        ),
    )
    add_distributed_arg(parser)
    add_launcher_args(parser)

    args, remaining = setup_preset_cli(parser, argv)
    sys.argv = [sys.argv[0]] + remaining
    return args, remaining


def run(argv: list[str]) -> BenchmarkResult | None:
    """Run the runtime benchmark and write the selected formatter outputs.

    Args:
        argv: Command-line arguments excluding the script path.

    Returns:
        Completed runtime result, or ``None`` on a distributed rank other than global rank 0.
    """
    import time

    imports_t0 = time.perf_counter_ns()
    import contextlib

    import gymnasium as gym

    from isaaclab.app import launch_simulation
    from isaaclab.benchmark import (
        BaseIsaacLabBenchmark,
        BenchmarkMonitor,
        BenchmarkResult,
        builders,
        capture,
        console,
        stepping,
    )
    from isaaclab.benchmark.distributed import DistributedContext
    from isaaclab.benchmark.metrics import mean_std
    from isaaclab.benchmark.schema import StartupTime
    from isaaclab.benchmark.serialize import write_bundle_file

    # Importing the task packages registers their gym environments so the
    # requested ``--task`` can be resolved.
    import isaaclab_tasks  # noqa: F401
    from isaaclab_tasks.utils import resolve_task_config

    # PLACEHOLDER: Extension template (do not remove this comment)
    with contextlib.suppress(ImportError):
        import isaaclab_tasks_experimental  # noqa: F401

    args, remaining = _parse_args(argv)
    distributed = DistributedContext.from_env(args.distributed, workflow="runtime")
    imports_t1 = time.perf_counter_ns()

    task_config_t0 = time.perf_counter_ns()
    env_cfg, _ = resolve_task_config(args.task, None)
    task_config_t1 = time.perf_counter_ns()

    start_utc = capture.now_utc_iso()
    app_t0 = time.perf_counter_ns()

    with launch_simulation(env_cfg, args):
        app_t1 = time.perf_counter_ns()

        if args.num_envs is not None:
            env_cfg.scene.num_envs = args.num_envs
        # A distributed launch already pinned this rank to its own GPU; honoring --device here
        # would move every rank onto the same one.
        if args.device is not None and not distributed.enabled:
            env_cfg.sim.device = args.device
        if args.seed is not None:
            env_cfg.seed = args.seed

        formatter_types = [value.strip() for value in args.benchmark_formatter.split(",") if value.strip()]
        formatter_types = formatter_types or ["omniperf"]
        cfg = capture.run_config_from_env_cfg(env_cfg)

        benchmark = BaseIsaacLabBenchmark(
            benchmark_name="benchmark_runtime",
            formatter_type=args.benchmark_formatter,
            output_path=args.output_path,
            use_recorders=True,
            frametime_recorders=any(t in ("summary", "omniperf") for t in formatter_types),
            output_prefix=f"benchmark_runtime{'_multigpu' if distributed.enabled else ''}_{args.task}",
            workflow_metadata={
                "metadata": [
                    {"name": "task", "data": args.task},
                    {"name": "num_envs", "data": args.num_envs},
                    {"name": "num_steps", "data": args.num_steps},
                    {"name": "environment_step_warmup_steps", "data": args.warmup_steps},
                    {
                        "name": "environment_step_measurement_mode",
                        "data": ("serialized_synchronized" if args.measure_sync_step else "host_return"),
                    },
                    {"name": "world_size", "data": distributed.world_size},
                ]
            },
        )

        env_t0 = time.perf_counter_ns()
        with contextlib.closing(gym.make(args.task, cfg=env_cfg)) as env:
            env_t1 = time.perf_counter_ns()

            num_envs = env.unwrapped.num_envs

            warmup_step_times_s = stepping.run_runtime_warmup(env, args.warmup_steps)
            environment_step_timer = stepping.EnvironmentStepTimingRecorder(
                env, measure_synchronized_step_breakdown=args.measure_sync_step
            )
            benchmark_mode = getattr(env_cfg, "benchmark_mode", None)
            profile_render = benchmark_mode is not None and os.environ.get("ISAACLAB_RENDER_PROFILE", "0") != "0"
            profile_physics = benchmark_mode is not None and os.environ.get("ISAACLAB_PHYSICS_PROFILE", "0") != "0"
            profile_timings: list[tuple[str, float]] = []
            with (
                stepping.profile_renderers(
                    env.unwrapped.sim.render_context,
                    active=profile_render,
                    timings=profile_timings,
                    include_sensor_scopes=True,
                ),
                stepping.profile_physics_steps(
                    env.unwrapped.sim.backend_manager, active=profile_physics, timings=profile_timings
                ),
                environment_step_timer,
                # Installed inside the step timer, so it wraps that timer's wrapper and restores it first.
                stepping.profile_environment_steps(
                    env, active=profile_render or profile_physics, timings=profile_timings
                ),
                BenchmarkMonitor(benchmark, interval=1.0),
            ):
                step_times_s = stepping.run_runtime_loop(env, args.num_steps, reset=False)

            first_step_s = warmup_step_times_s[0] if warmup_step_times_s else step_times_s[0]

            # Every rank steps its own independent workload so the ranks contend for host and
            # device resources, but only rank 0 reports.
            if not distributed.is_main:
                return None

            benchmark.update_manual_recorders()

            startup = StartupTime(
                app_launch=(app_t1 - app_t0) / 1e9,
                env_creation=(env_t1 - env_t0) / 1e9,
                first_step=first_step_s,
                python_imports=(imports_t1 - imports_t0) / 1e9,
                task_config=(task_config_t1 - task_config_t0) / 1e9,
            )

            fps = [num_envs / t for t in step_times_s if t > 0]
            runtime = builders.build_runtime(
                startup_time_s=startup,
                iteration_times_s=step_times_s,
                collection_fps=fps,
                total_fps=fps,
                steps_per_iteration=num_envs,
                frames_per_environment_step=env.unwrapped.num_envs,
                environment_step_warmup_steps=args.warmup_steps,
                aggregate_throughput=True,
                environment_step_times_s=environment_step_timer.step_times_s,
                simulation_step_times_s=environment_step_timer.simulation_step_times_s,
                simulation_step_calls=environment_step_timer.simulation_step_calls,
            )

            versions = capture.capture_versions(benchmark)
            hardware = capture.capture_hardware(benchmark)
            resources = capture.capture_resources(benchmark)

            end_utc = capture.now_utc_iso()
            stamp = end_utc.translate(str.maketrans("", "", ":-"))[:15]

            seed = args.seed if args.seed is not None else 0
            run_id = capture.synth_run_id(None, cfg.physics_backend, args.task, seed, stamp)

            run = builders.build_run_identity(
                run_id=run_id,
                framework=None,
                config=cfg,
                task=args.task,
                seed=seed,
                start_utc=start_utc,
                end_utc=end_utc,
                num_envs=num_envs,
            )

            # Ranks step independently, so summaries and throughput describe rank 0's workload.
            extra = (
                distributed.bundle_metadata(workload_scope="rank0", num_envs_per_rank=num_envs)
                if distributed.enabled
                else {}
            )
            for prefix, scope in stepping.PROFILE_SCOPE_PREFIXES.items():
                samples = [elapsed_ms for name, elapsed_ms in profile_timings if name == scope]
                if samples:
                    stats = mean_std(samples)
                    extra.update(
                        {
                            f"{prefix}_mean_ms": stats.mean,
                            f"{prefix}_std_ms": stats.std,
                            f"{prefix}_max_ms": max(samples),
                            f"{prefix}_calls": len(samples),
                        }
                    )
            step_dt = getattr(env.unwrapped, "step_dt", None)
            if (profile_render or profile_physics) and step_dt is not None:
                # Lets profile readers convert per-step costs into wall time per simulated second.
                extra["environment_step_dt_s"] = step_dt
            if profile_render:
                extra["renderer_count"] = stepping.renderer_count(env.unwrapped.sim.render_context)
                extra.update(stepping.lidar_valid_return_fractions(env.unwrapped.scene.sensors))

            bundle = builders.build_runtime_bundle(
                run=run,
                versions=versions,
                hardware=hardware,
                runtime=runtime,
                resources=resources,
                extra=extra or None,
            )

            bundle = benchmark.attach_bundle(bundle, camera_env=env)

            output_paths = benchmark.finalize()
            if profile_render or profile_physics:
                profile_path = Path(args.output_path) / "profile_timings.json"
                write_bundle_file({"timings_ms": profile_timings}, str(profile_path))
            result = BenchmarkResult(bundle=bundle, output_paths=output_paths)
            console.print_runtime_report(bundle, output_paths)

    return result


if __name__ == "__main__":
    run(sys.argv[1:])
