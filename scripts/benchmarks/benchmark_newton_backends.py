# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause


"""Capture independent Newton simulations as branches of a single CUDA graph.

Run with a Warp build providing warp.tasks and the Newton dependencies installed.

    uv run python scripts/benchmarks/benchmark_newton_backends.py --worlds 64

Each backend owns its model, state and solver scratch. Keep identical worlds
batched within a backend. Never split coupled solvers or shared callbacks this way.
"""

import argparse
import importlib.util
import statistics

import numpy as np
import warp as wp
from isaaclab_newton.physics import FeatherstoneSolverCfg, NewtonBackend, NewtonBackendCfg, NewtonCfg, create_builder


def make_backend(device: str, worlds: int, substeps: int) -> NewtonBackend:
    """Build a batch of pendulums with its own integrator and time step subdivision."""
    physics = NewtonCfg(solver_cfg=FeatherstoneSolverCfg(), num_substeps=substeps, use_cuda_graph=False)
    builder = create_builder(physics)
    for world in range(worlds):
        builder.begin_world()
        link = builder.add_link(mass=1.0, inertia=wp.diag(wp.vec3(0.01)))
        joint = builder.add_joint_revolute(
            -1,
            link,
            axis=(0.0, 1.0, 0.0),
            parent_xform=wp.transform(wp.vec3(0.0, 0.0, 2.0), wp.quat_identity()),
            child_xform=wp.transform(wp.vec3(0.0, 0.0, 0.5), wp.quat_identity()),
        )
        builder.joint_q[-1] = 0.2 + 0.01 * (world % 40)
        builder.add_articulation([joint])
        builder.end_world()
    physics.solver_cfg.class_type.prepare_builder(physics.solver_cfg, builder)
    backend = NewtonBackend(NewtonBackendCfg(physics_cfg=physics, device=device), builder, dt=0.002)
    backend.init_solver()
    return backend


def record(backends: list[NewtonBackend], parallel: bool) -> wp.Graph:
    """Warm each solver once, then record one step per backend on the current device."""
    import warp.tasks as wt

    for backend in backends:
        backend.step()
    with wp.ScopedCapture() as capture:
        with wt.TaskGroup(enabled=parallel):
            for backend in backends:
                with wt.Task():
                    backend.step()
    return capture.graph


def measure(graph: wp.Graph, iterations: int) -> float:
    """Return mean GPU time per replay in microseconds."""
    start = wp.Event(enable_timing=True)
    stop = wp.Event(enable_timing=True)
    wp.record_event(start)
    for _ in range(iterations):
        wp.capture_launch(graph)
    wp.record_event(stop)
    wp.synchronize_event(stop)
    return 1000.0 * wp.get_event_elapsed_time(start, stop) / iterations


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worlds", type=int, default=64, help="Worlds batched in each backend.")
    parser.add_argument("--iterations", type=int, default=100, help="Graph launches per measurement.")
    args = parser.parse_args()
    if args.worlds < 1 or args.iterations < 1:
        parser.error("Both counts must be positive.")
    if not wp.is_cuda_available():
        parser.error("This benchmark requires CUDA.")
    if importlib.util.find_spec("warp.tasks") is None:
        parser.error("Use a Warp build that provides warp.tasks.")

    with wp.ScopedDevice("cuda:0"):
        # The two simulations advance the same interval with different numbers of solver substeps.
        groups = []
        graphs = []
        try:
            for parallel in (False, True):
                backends = []
                groups.append(backends)
                for substeps in (2, 3):
                    backends.append(make_backend("cuda:0", args.worlds, substeps))
                graphs.append(record(backends, parallel))
            for mode in (0, 1):
                for _ in range(10):
                    wp.capture_launch(graphs[mode])
                for backend in groups[mode]:
                    if not np.any(backend.state_0.joint_qd.numpy()):
                        raise RuntimeError("Pendulums did not advance during warm-up.")
            samples = [[], []]
            for i in range(8):
                for mode in (i % 2, 1 - i % 2):
                    samples[mode].append(measure(graphs[mode], args.iterations))
            for serial, parallel in zip(*groups, strict=True):
                for field in ("joint_q", "joint_qd"):
                    expected = getattr(serial.state_0, field).numpy()
                    actual = getattr(parallel.state_0, field).numpy()
                    if not np.isfinite(actual).all() or not np.isfinite(expected).all():
                        raise RuntimeError(f"Non-finite {field} after replay.")
                    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-6, equal_nan=False)
            serial_us, parallel_us = map(statistics.median, samples)
            print(f"Two backends, worlds per backend = {args.worlds}")
            print(f"Sequential {serial_us:.2f} us per batch, tasks {parallel_us:.2f} us per batch")
            print(
                f"Throughput {2 * args.worlds * 1e6 / parallel_us:.0f} world steps/s ({serial_us / parallel_us:.2f}x)"
            )
        finally:
            wp.synchronize_device()
            graphs.clear()
            for backends in groups:
                for backend in backends:
                    backend.close()


if __name__ == "__main__":
    main()
