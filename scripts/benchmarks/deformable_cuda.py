# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Optional CUDA diagnostics for the deformable benchmarks, collected outside the timing loop."""

import json
import tempfile
from collections.abc import Callable, Iterable
from pathlib import Path

import torch
import warp as wp
from torch import profiler


def count_graph_nodes(graphs: Iterable[wp.Graph]) -> int:
    """Count the top-level nodes of each retained Warp graph once, independent of replay frequency."""
    try:
        from cuda.bindings import driver
    except ImportError as exc:
        raise RuntimeError("Counting CUDA graph nodes requires the cuda-bindings package.") from exc

    total = 0
    for graph in graphs:
        result, _, count = driver.cuGraphGetNodes(driver.CUgraph(graph.graph.value))
        if result != driver.CUresult.CUDA_SUCCESS:
            raise RuntimeError(f"Cannot inspect the CUDA graph ({result}).")
        total += count
    return total


def profile_cuda(step: Callable[[], object], steps: int, graphs: Iterable[wp.Graph]) -> dict[str, int | float]:
    """Profile additional warmed-up calls in an otherwise idle CUDA process.

    Count explicit host waits from CUPTI synchronization records. A pageable readback can block inside a
    copy call without a separate synchronization record, so report device-to-host transfers independently.

    Args:
        step: Advance physics without adding a timing barrier.
        steps: Number of additional calls to profile.
        graphs: Captured graphs used by the callable.

    Returns:
        Graph size and per-call averages for kernels, graph launches, host waits and readbacks.
    """
    if steps <= 0:
        raise ValueError("Profiling requires at least one call.")
    if profiler.ProfilerActivity.CUDA not in profiler.supported_activities():
        raise RuntimeError("CUDA profiling requires PyTorch with CUPTI support.")

    # Count driver and runtime waits alike, without counting the enclosing runtime call a second time.
    torch.cuda.synchronize()
    with profiler.profile(
        activities=[profiler.ProfilerActivity.CPU, profiler.ProfilerActivity.CUDA],
        experimental_config=profiler._ExperimentalConfig(enable_cuda_sync_events=True),
        acc_events=True,
    ) as trace:
        with profiler.record_function("deformable_step"):
            for _ in range(steps):
                step()
        # Verify that CUPTI recorded waits, even for a completely asynchronous step.
        torch.cuda.synchronize()

    # The trace category distinguishes executed kernels from copies, memsets and GPU annotations.
    # A conditional graph can execute a different number of kernels on each replay.
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "trace.json"
        trace.export_chrome_trace(str(path))
        records = json.loads(path.read_text(encoding="utf-8"))["traceEvents"]
        kernels = sum(record.get("cat") == "kernel" and record.get("ph") == "X" for record in records)

    events = trace.events()
    interval = next(
        event.time_range
        for event in events
        if event.name == "deformable_step" and event.device_type == profiler.DeviceType.CPU
    )
    if not any(event.name == "Context Sync" and event.time_range.start >= interval.end for event in events):
        raise RuntimeError("Missing CUPTI synchronization records. Run without another CUDA profiler attached.")

    # Stream Wait Event orders work on the device and does not block the host.
    waits = [
        event
        for event in events
        if event.name in {"Stream Sync", "Event Sync", "Context Sync"}
        and interval.start <= event.time_range.start < interval.end
    ]
    # Queued readbacks can finish after the CPU range ends, before the final synchronization.
    return {
        "graph_nodes": count_graph_nodes(graphs),
        "kernels_per_step": kernels / steps,
        "graph_launches_per_step": sum(event.name in {"cudaGraphLaunch", "cuGraphLaunch"} for event in events) / steps,
        "host_syncs_per_step": len(waits) / steps,
        "host_sync_ms_per_step": sum(event.time_range.elapsed_us() for event in waits) / (steps * 1000),
        "device_to_host_copies_per_step": sum(event.name.startswith("Memcpy DtoH") for event in events) / steps,
    }
