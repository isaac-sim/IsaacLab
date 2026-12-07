# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Warp CUDA graph capture-or-replay utility."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import warp as wp

_UNSEEN = object()
"""Key of a stage that was never run."""


class WarpGraphCache:
    """Caches Warp CUDA graphs by stage name: captures on first call, replays after.

    On the very first call for a given stage, an **eager warm-up** run
    executes *before* graph capture.  This lets one-time initialisation
    code (memory allocations, torch dtype casts, ``hasattr`` guards, etc.)
    run outside the capture context.  Only the steady-state kernel
    launches are then recorded into the graph.

    The return value from the capture run is cached and returned on every
    subsequent replay, ensuring captured stages return the same references
    (e.g. tensor views) as eager stages.

    A graph replays the addresses it recorded, so the stage's Warp array arguments are compared with those of the
    capture: when one has moved, the call runs eagerly and the stage is captured again on the next call with the same
    arrays. On the CPU, or inside a capture of the caller, the stage runs as it is and the caller's graph records its
    launches.

    Usage::

        cache = WarpGraphCache()
        result = cache.capture_or_replay("my_stage", my_warp_function)
        # uncaptured work here ...
        result2 = cache.capture_or_replay("my_stage_post", my_other_function)
    """

    def __init__(self, device: str | None = None):
        """Initialize the cache.

        Args:
            device: Device whose stream the stages run on. Defaults to None, which uses Warp's current device.
        """
        self._device = device
        self._graphs: dict[str, Any] = {}
        self._results: dict[str, Any] = {}
        # addresses of each stage's Warp array arguments at its last call
        self._keys: dict[str, tuple[int, ...]] = {}

    def capture_or_replay(
        self,
        stage: str,
        fn: Callable[..., Any],
        args: tuple = (),
        kwargs: dict[str, Any] | None = None,
    ) -> Any:
        """Capture *fn* into a CUDA graph on the first call, then replay.

        Args:
            stage: Unique name identifying this captured scope.
            fn: The callable to capture. Must contain only CUDA-graph-safe
                operations (pure warp kernels, no Python-level branching on
                GPU data).
            args: Positional arguments forwarded to *fn*. Defaults to ``()``.
            kwargs: Keyword arguments forwarded to *fn*. Defaults to ``None``.

        Returns:
            The cached return value from the first (capture) invocation.
        """
        if kwargs is None:
            kwargs = {}
        device = wp.get_device(self._device)
        if not device.is_cuda or device.is_capturing:
            return fn(*args, **kwargs)
        key = tuple(arg.ptr for arg in args if isinstance(arg, wp.array))
        known = self._keys.get(stage, _UNSEEN)
        if known == key:
            graph = self._graphs.get(stage)
            if graph is None:
                # the arrays repeat after moving: capture, then run this call
                graph = self._capture(stage, device, fn, args, kwargs)
            wp.capture_launch(graph)
            return self._results[stage]
        if known is not _UNSEEN:
            # the arrays moved: run eagerly, and capture once they repeat
            self.invalidate(stage)
            self._keys[stage] = key
            return fn(*args, **kwargs)
        self._keys[stage] = key
        # Warm-up: run eagerly to flush first-call allocations / hasattr guards.
        fn(*args, **kwargs)
        # Capture: allocations already done, only wp.launch calls are recorded.
        self._capture(stage, device, fn, args, kwargs)
        return self._results[stage]

    def invalidate(self, stage: str | None = None) -> None:
        """Drop cached graph(s). If *stage* is ``None``, drop all."""
        if stage is None:
            self._graphs.clear()
            self._results.clear()
            self._keys.clear()
        else:
            self._graphs.pop(stage, None)
            self._results.pop(stage, None)
            self._keys.pop(stage, None)

    def _capture(self, stage: str, device: wp.Device, fn: Callable[..., Any], args: tuple, kwargs: dict[str, Any]):
        """Capture *fn* into the stage's graph without running it, keeping its return value."""
        with wp.ScopedCapture(device=device) as capture:
            self._results[stage] = fn(*args, **kwargs)
        self._graphs[stage] = capture.graph
        return capture.graph
