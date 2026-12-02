# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for WarpGraphCache capture/replay and warm-up behavior."""

from __future__ import annotations

import unittest

import warp as wp
from isaaclab_experimental.deprecated.utils.warp_graph_cache import WarpGraphCache


@wp.kernel
def _add_one(a: wp.array(dtype=wp.float32), b: wp.array(dtype=wp.float32)):
    """Simple warp kernel: b[i] = a[i] + 1."""
    i = wp.tid()
    b[i] = a[i] + 1.0


class TestWarpGraphCache(unittest.TestCase):
    """Tests for :class:`WarpGraphCache`."""

    def setUp(self):
        self.device = "cuda:0"
        self.cache = WarpGraphCache()

    # ------------------------------------------------------------------
    # Warm-up
    # ------------------------------------------------------------------

    def test_warmup_runs_before_capture(self):
        """The function should be called eagerly (warm-up) before graph capture.

        We verify this by counting total invocations on the first call.
        Warm-up = 1, capture = 1, so fn should be called exactly 2 times.
        """
        call_count = [0]
        src = wp.zeros(4, dtype=wp.float32, device=self.device)
        dst = wp.zeros(4, dtype=wp.float32, device=self.device)

        def counted_launch():
            call_count[0] += 1
            wp.launch(_add_one, dim=4, inputs=[src, dst], device=self.device)
            return dst

        # First call: warm-up + capture
        self.cache.capture_or_replay("stage_a", counted_launch)
        self.assertEqual(call_count[0], 2, "First call should invoke fn twice (warm-up + capture)")

        # Second call: replay only
        self.cache.capture_or_replay("stage_a", counted_launch)
        self.assertEqual(call_count[0], 2, "Replay should NOT invoke fn again")

    # ------------------------------------------------------------------
    # Capture / replay correctness
    # ------------------------------------------------------------------

    def test_replay_uses_updated_input(self):
        """Replay re-reads the same input buffer and forwards args/kwargs to *fn*.

        CUDA graph replay re-executes the same kernel on the same memory
        addresses. If we update the input buffer in-place, the output
        should reflect the new values.
        """
        src = wp.full(4, value=1.0, dtype=wp.float32, device=self.device)
        dst = wp.zeros(4, dtype=wp.float32, device=self.device)

        def my_fn(a, b, device="cpu"):
            wp.launch(_add_one, dim=4, inputs=[a, b], device=device)
            return b

        call = {"args": (src, dst), "kwargs": {"device": self.device}}
        first = self.cache.capture_or_replay("replay_test", my_fn, **call)
        self.assertAlmostEqual(first.numpy()[0], 2.0, places=5)

        # Update input in-place
        wp.copy(src, wp.full(4, value=10.0, dtype=wp.float32, device=self.device))

        # Replay — should see updated input
        result = self.cache.capture_or_replay("replay_test", my_fn, **call)
        # Replay returns the cached object from the capture call, not a new buffer.
        self.assertIs(result, first)
        for val in result.numpy():
            self.assertAlmostEqual(val, 11.0, places=5)

    # ------------------------------------------------------------------
    # Invalidation
    # ------------------------------------------------------------------

    def test_invalidate_all(self):
        """Stages are captured independently, and invalidate() drops every cached graph."""
        src = wp.full(4, value=1.0, dtype=wp.float32, device=self.device)
        dst_a = wp.zeros(4, dtype=wp.float32, device=self.device)
        dst_b = wp.zeros(4, dtype=wp.float32, device=self.device)
        counts = {"a": 0, "b": 0}

        def fn_a():
            counts["a"] += 1
            wp.launch(_add_one, dim=4, inputs=[src, dst_a], device=self.device)
            return dst_a

        def fn_b():
            counts["b"] += 1
            wp.launch(_add_one, dim=4, inputs=[src, dst_b], device=self.device)
            wp.launch(_add_one, dim=4, inputs=[dst_b, dst_b], device=self.device)
            return dst_b

        result_a = self.cache.capture_or_replay("a", fn_a)
        result_b = self.cache.capture_or_replay("b", fn_b)
        self.assertEqual(counts, {"a": 2, "b": 2})  # warm-up + capture each
        self.assertAlmostEqual(result_a.numpy()[0], 2.0, places=5)
        self.assertAlmostEqual(result_b.numpy()[0], 3.0, places=5)

        # Replaying one stage neither re-captures nor swaps the other's cached result.
        self.assertIs(self.cache.capture_or_replay("a", fn_a), result_a)
        self.assertIs(self.cache.capture_or_replay("b", fn_b), result_b)
        self.assertEqual(counts, {"a": 2, "b": 2})

        self.cache.invalidate()

        # After invalidation, every stage re-warms and re-captures.
        self.cache.capture_or_replay("a", fn_a)
        self.cache.capture_or_replay("b", fn_b)
        self.assertEqual(counts, {"a": 4, "b": 4})


if __name__ == "__main__":
    unittest.main()
