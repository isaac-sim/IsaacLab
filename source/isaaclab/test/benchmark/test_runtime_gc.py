# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import gc
import weakref

import pytest

from isaaclab.benchmark.entrypoints.runtime import _scope_benchmark_gc


def test_runtime_gc_excludes_warmup_objects_and_restores_collection_on_error():
    class WarmupObject:
        def __init__(self):
            self.cycle = self

    live_object = WarmupObject()
    live_ref = weakref.ref(live_object)
    unreachable_ref = weakref.ref(WarmupObject())

    thresholds = gc.get_threshold()
    has_frozen_objects = gc.get_freeze_count() > 0
    try:
        with pytest.raises(RuntimeError, match="step failed"), _scope_benchmark_gc():
            assert unreachable_ref() is None
            del live_object
            gc.set_threshold(1, 1, 1)
            for _ in range(100):
                WarmupObject()
            assert live_ref() is not None
            raise RuntimeError("step failed")
    finally:
        gc.set_threshold(*thresholds)

    assert gc.isenabled()
    assert (gc.get_freeze_count() > 0) == has_frozen_objects
    gc.collect()
    assert live_ref() is None
