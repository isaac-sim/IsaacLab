# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Unit tests for the visualization marker registry."""

from __future__ import annotations

import pytest

from isaaclab.markers.vis_marker_registry import VisMarkerRegistry

pytestmark = pytest.mark.unit


class _Owner:
    """Minimal debug-visualization owner; a real class so it can be weak-referenced."""

    def __init__(self) -> None:
        self.calls = 0

    def _debug_vis_callback(self, event) -> None:
        self.calls += 1


def test_debug_vis_registration_ends_when_cleared_or_when_its_owner_is_freed():
    """An owner has one registration, dispatched until the owner clears it or is freed."""
    registry = VisMarkerRegistry()
    cleared, freed = _Owner(), _Owner()
    registry.add_debug_vis_callback(cleared)
    registry.add_debug_vis_callback(cleared)
    registry.add_debug_vis_callback(freed)

    registry.dispatch_callbacks()
    assert cleared.calls == freed.calls == 1

    registry.clear_debug_vis_callback(cleared)
    del freed
    registry.dispatch_callbacks()
    assert cleared.calls == 1
    assert len(registry._debug_vis_callbacks) == 0


def test_consumer_retirement_preserves_other_marker_consumers():
    """Closing one independent renderer must not disable another renderer's marker state."""
    registry = VisMarkerRegistry()
    assert not registry.has_consumers
    first = registry.register_consumer()
    second = registry.register_consumer()
    registry.unregister_consumer(first)
    assert registry.has_consumers
    registry.unregister_consumer(first)
    assert registry.has_consumers
    registry.unregister_consumer(second)
    assert not registry.has_consumers
