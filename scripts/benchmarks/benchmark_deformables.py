# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Benchmark Newton MPM and VBD tasks, one workload per process.

Run the physics diagnostics and the end-to-end training benchmark separately::

    uv run python scripts/benchmarks/benchmark_deformables.py cloth physics --profile-cuda
    uv run python scripts/benchmarks/benchmark_deformables.py cloth training
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
from collections.abc import Callable
from itertools import product
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
import warp as wp

from isaaclab.app import launch_simulation
from isaaclab.app.logging_utils import configure_console_logging
from isaaclab.benchmark import (
    BenchmarkLauncherConfig,
    BenchmarkOutputConfig,
    BenchmarkTrainingRequest,
    Runtime,
    run_training_benchmark,
    stepping,
)
from isaaclab.benchmark.cli import parse_positive_int
from isaaclab.benchmark.recorders import VersionInfoRecorder
from isaaclab.utils.timer import Timer
from isaaclab.utils.warp import ProxyArray

# Use the same tasks and physics configuration as the training benchmark.
TASKS = {
    "pour": ("IsaacContrib-Franka-Pour", "media"),
    "push": ("IsaacContrib-UR10-Particle-Push", "media"),
    "cloth": ("Isaac-Lift-Cloth-Franka", "deformable"),
    "soft": ("Isaac-Lift-Soft-Franka", "deformable"),
    "cable": ("Isaac-Lift-Cable-Franka", "cable"),
}


def _positions(env, asset: str) -> np.ndarray:
    """Snapshot particle, mesh node or cable segment positions in world coordinates [m]."""
    data = env.scene[asset].data
    positions = data.segment_pose_w.torch[..., :3] if asset == "cable" else data.nodal_pos_w.torch
    snapshot = positions.cpu().numpy().copy()
    if not np.isfinite(snapshot).all():
        raise RuntimeError(f"Non-finite positions in {asset}.")
    return snapshot


def beam_corners(initial: np.ndarray, final: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Follow the eight corner nodes of each initially axis-aligned beam through deformation.

    Tetrahedralization can change the interior node count and ordering across runs. Each signed
    diagonal of the undeformed box identifies one corner, independently in each world.
    """
    diagonals = np.array(list(product((-1.0, 1.0), repeat=3)))
    corners = (initial @ diagonals.T).argmax(axis=1)
    worlds = np.arange(len(initial))[:, None]
    return initial[worlds, corners], final[worlds, corners]


def position_error(reference: np.ndarray, positions: np.ndarray) -> dict[str, float]:
    """Measure Euclidean error per corresponding point, without broadcasting across worlds or points."""
    if reference.shape != positions.shape or not np.isfinite(reference).all() or not np.isfinite(positions).all():
        raise ValueError("Expected matching finite positions.")
    distances = np.linalg.norm(positions.astype(np.float64) - reference, axis=-1)
    return {"rms_error_m": float(np.sqrt(np.mean(distances**2))), "max_error_m": float(distances.max())}


def training_throughput(runtime: Runtime) -> tuple[float, float | None]:
    """Return frames/s over all RSL-RL iterations and, when measured, after the first iteration."""
    iterations = runtime.iterations_completed
    seconds = runtime.total_wall_time_s
    frames = runtime.steps_per_iteration
    if iterations < 1 or frames <= 0 or not math.isfinite(seconds) or seconds <= 0:
        raise RuntimeError("Missing training timings. Check the RSL-RL TensorBoard logs.")
    # RSL-RL records the first collection and policy update together as first_step.
    first = runtime.startup_time_s.first_step
    after_first = None
    if iterations > 1 and 0 < first < seconds:
        after_first = (iterations - 1) * frames / (seconds - first)
    return iterations * frames / seconds, after_first


def _reset_ms(reset: Callable, count: int, device: str) -> float:
    """Median synchronized reset time [ms] for the full batch or selected subset."""
    reset()
    samples = []
    for _ in range(count):
        with Timer(synchronize="both", device=device) as timer:
            reset()
        samples.append(timer.total_run_time * 1000)
    return statistics.median(samples)


def _mdp2_mpm_partial_reset(task, count: int, profile: int | None) -> dict:
    """Replay the environment's masked reset stages separately from physics and observation."""
    mask = ProxyArray(wp.zeros(task.num_envs, dtype=wp.bool, device=task.device))
    # Use exactly the scene reset, task events and commits scheduled by Step.RESET.
    work = task._reset_work(mask)
    capture = task.sim.backend_manager.supports_step_capture() and all(capturable for capturable, _ in work)
    if capture:
        # Keep the Torch pool alive for the entire lifetime of the graph.
        pool = torch.cuda.MemPool()
        (reset,) = task.scene_data.capture(work, pool)
    else:

        def reset():
            for _, stage in work:
                stage()

    # Change the mask after recording. Every selected episode must restart on replay.
    mask.torch[1::2] = True
    task.episode_length_buf.fill_(1)
    expected = (~mask.torch).to(task.episode_length_buf.dtype)
    # Read Newton's live particles directly. Replaying the graph bypasses host asset-cache invalidation.
    backend = task.sim.backend_manager.backend
    keep = backend.model.particle_world.numpy() % 2 == 0
    before = backend.state_0.particle_q.numpy()[keep]
    metrics = {"partial_reset_ms": _reset_ms(reset, count, task.device), "partial_reset_captured": capture}
    if not torch.equal(task.episode_length_buf, expected):
        raise RuntimeError("Partial reset did not restart exactly the selected episodes.")
    if capture:
        stream = wp.get_stream(task.device)
        start = stream.record_event(wp.Event(device=task.device, enable_timing=True))
        for _ in range(count):
            reset()
        stop = stream.record_event(wp.Event(device=task.device, enable_timing=True))
        metrics["partial_reset_gpu_ms"] = wp.get_event_elapsed_time(start, stop) / count
    after = backend.state_0.particle_q.numpy()[keep]
    metrics["unselected_world_max_drift_m"] = position_error(before, after)["max_error_m"]
    if capture and profile:
        from deformable_cuda import profile_cuda

        # Capture binds the graph to wp.capture_launch. Reuse it for all three masks.
        graphs = [reset.args[0]]
        metrics["reset_cuda"] = {"partial": profile_cuda(reset, profile, graphs)}
        for name, selected in (("empty", False), ("full", True)):
            mask.torch.fill_(selected)
            metrics["reset_cuda"][name] = profile_cuda(reset, profile, graphs)
    return metrics


def _measure(env, args: argparse.Namespace, asset: str) -> dict:
    """Measure simulation and reset separately from capture, profiling and reference readbacks."""
    from isaaclab.envs import ManagerBasedEnv

    task = env.unwrapped
    env.reset()
    initial = _positions(task, asset)
    actions = torch.zeros(env.action_space.shape, device=task.device)

    for _ in range(args.warmup_steps):
        env.step(actions)
    with stepping.EnvironmentStepTimingRecorder(env, measure_synchronized_step_breakdown=True) as recorder:
        for _ in range(args.num_steps):
            env.step(actions)
    if not recorder.simulation_step_calls:
        raise RuntimeError("No simulation calls observed. Disable outer graph capture for physics diagnostics.")

    final = _positions(task, asset)
    start, end = beam_corners(initial, final) if args.case == "soft" else (initial, final)
    workload = {
        "task": args.task,
        "num_envs": task.num_envs,
        "seed": args.seed,
        "warmup_steps": args.warmup_steps,
        "num_steps": args.num_steps,
        "step_dt_s": task.step_dt,
        "physics_dt_s": task.physics_dt,
        "reference_points_per_env": end.shape[1],
    }
    metrics = {
        **workload,
        "points_per_env": final.shape[1],
        "gpu": torch.cuda.get_device_name(task.device),
        **VersionInfoRecorder().get_initial_data(),
        "newton_capture_requested": task.cfg.sim.physics.use_cuda_graph,
        "newton_capture_enabled": task.sim.backend_manager.supports_step_capture(),
        "simulation_calls": recorder.simulation_step_calls,
        "simulation_ms_per_control_step": 1000 * statistics.mean(recorder.simulation_step_times_s),
        "simulation_ms_per_call": 1000 * sum(recorder.simulation_step_times_s) / recorder.simulation_step_calls,
        "reset_samples": args.resets,
    }
    if args.reference:
        with np.load(args.reference, allow_pickle=False) as ref:
            if workload != json.loads(str(ref["workload"])) or not np.array_equal(start, ref["initial"]):
                raise ValueError("Reference workload or initial positions differ. Compare identical seeded runs.")
            metrics.update(position_error(ref["final"], end))

    if task.num_envs > 1:
        if isinstance(task, ManagerBasedEnv):
            selection = torch.arange(1, task.num_envs, 2, device=task.device)
            metrics["partial_reset_ms"] = _reset_ms(lambda: task.reset(env_ids=selection), args.resets, task.device)
            remaining = _positions(task, asset)[::2]
            metrics["unselected_world_max_drift_m"] = position_error(final[::2], remaining)["max_error_m"]
        elif asset == "media":
            metrics.update(_mdp2_mpm_partial_reset(task, args.resets, args.profile_cuda))
    metrics["full_reset_ms"] = _reset_ms(env.reset, args.resets, task.device)
    metrics["torch_peak_allocated_bytes"] = torch.cuda.max_memory_allocated(task.device)
    metrics["warp_pool_high_bytes"] = wp.get_mempool_used_mem_high(task.device)

    if args.profile_cuda:
        from deformable_cuda import profile_cuda

        backend = task.sim.backend_manager.backend
        metrics["cuda"] = profile_cuda(
            lambda: task.sim.step(visualize=False), args.profile_cuda, backend.graphs.values()
        )

    np.savez(args.output_path / "positions.npz", workload=json.dumps(workload), initial=start, final=end)
    return metrics


def main() -> None:
    """Run one case and write a diagnostic report or the standard RSL-RL bundle."""
    configure_console_logging()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("case", choices=TASKS)
    parser.add_argument("--task", help="Override the Gym task ID while preserving the case's asset layout.")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--num_envs", type=parse_positive_int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output_path", type=Path, default=Path("benchmark_results/deformables"))
    modes = parser.add_subparsers(dest="mode", required=True)
    physics = modes.add_parser("physics", help="Time simulation and resets with CUDA synchronization.")
    physics.add_argument("--warmup_steps", type=parse_positive_int, default=5)
    physics.add_argument("--num_steps", type=parse_positive_int, default=100)
    physics.add_argument("--resets", type=parse_positive_int, default=10)
    physics.add_argument("--eager", action="store_true", help="Disable capture of Newton simulation steps.")
    physics.add_argument("--reference", type=Path, help="Compare against positions.npz from a baseline run.")
    physics.add_argument("--profile-cuda", nargs="?", const=5, type=parse_positive_int, metavar="STEPS")
    training = modes.add_parser("training", help="Benchmark RSL-RL learning with normal capture settings.")
    training.add_argument("--max_iterations", type=parse_positive_int, default=20)
    args = parser.parse_args()
    import isaaclab_tasks_experimental  # noqa: F401
    from isaaclab_experimental.envs.mdp2_env_cfg import MDP2EnvCfg

    from isaaclab_tasks.utils import parse_env_cfg

    default_task, asset = TASKS[args.case]
    if args.case == "pour" and "IsaacContrib-Franka-Pour-MDP2" in gym.registry:
        default_task = "IsaacContrib-Franka-Pour-MDP2"
    args.task = args.task or default_task
    args.output_path /= args.case
    args.output_path.mkdir(parents=True, exist_ok=True)

    if args.mode == "training":
        result = run_training_benchmark(
            BenchmarkTrainingRequest(
                backend="rsl_rl",
                task=args.task,
                num_envs=args.num_envs,
                seed=args.seed,
                max_iterations=args.max_iterations,
                launcher=BenchmarkLauncherConfig(device=args.device, visualizers=()),
                output=BenchmarkOutputConfig(path=args.output_path),
            )
        )
        overall, after_first = training_throughput(result.bundle.runtime)
        print(f"Training throughput for collection and policy updates {overall:.1f} frames/s")
        if after_first is not None:
            print(f"Training throughput after the first iteration {after_first:.1f} frames/s")
        return

    if args.warmup_steps < 2:
        parser.error("Use at least two warmup steps for kernel compilation and graph capture.")
    if args.reference and args.reference.resolve() == (args.output_path / "positions.npz").resolve():
        parser.error("Use a separate --output_path to preserve the reference run.")
    cfg = parse_env_cfg(args.task, device=args.device, num_envs=args.num_envs)
    cfg.seed = args.seed
    if args.eager:
        cfg.sim.physics.use_cuda_graph = False
    if isinstance(cfg, MDP2EnvCfg):
        # Time SimulationContext.step() directly while keeping Newton's own step capture.
        cfg.capture = False
    with torch.cuda.device(args.device), launch_simulation(cfg, {"visualizer": []}):
        with gym.make(args.task, cfg=cfg) as env, torch.inference_mode():
            metrics = _measure(env, args, asset)
    report = json.dumps(metrics, indent=2, allow_nan=False)
    (args.output_path / "physics.json").write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
