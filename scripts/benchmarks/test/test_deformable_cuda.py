# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""CUDA diagnostics for the deformable benchmarks."""

import pytest
import warp as wp

from isaaclab.test.utils import DeviceScope, test_devices

from scripts.benchmarks.deformable_cuda import profile_cuda


@wp.kernel
def _increment(values: wp.array(dtype=wp.float32)):
    values[wp.tid()] += 1.0


@pytest.mark.parametrize("device", test_devices(DeviceScope.CUDA))
def test_captured_step_profile(device):
    """Replaying a two-node graph twice counts its nodes once and excludes profiler waits."""
    pytest.importorskip("cuda.bindings.driver")
    with wp.ScopedDevice(device):
        values = wp.zeros(4, dtype=wp.float32)
        with wp.ScopedCapture() as capture:
            values.zero_()
            wp.launch(_increment, dim=4, inputs=[values])

        def step():
            wp.capture_launch(capture.graph)
            wp.synchronize_stream()

        step()
        metrics = profile_cuda(step, 2, [capture.graph])

    assert metrics["graph_nodes"] == 2
    assert metrics["kernels_per_step"] == 1  # The other node is a memset.
    assert metrics["graph_launches_per_step"] == 1
    assert metrics["host_syncs_per_step"] == 1
