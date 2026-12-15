# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for Newton's physics overlays in the Isaac Sim viewer."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

pytest.importorskip("newton")

from isaaclab_visualizers.isaac_sim.isaac_sim_physics_overlays import PhysicsOverlays  # noqa: E402


class _Publisher:
    def __init__(self):
        self.recorded, self.published, self.hidden = {}, 0, 0

    def record(self, name, starts, ends, colors, width, hidden, arrow):
        self.recorded[name] = (starts, ends, colors, width, hidden, arrow)

    def publish(self, renderers):
        self.published += 1

    def hide_all(self, renderers):
        self.hidden += 1


def test_overlays_draw_only_while_switched_on_and_follow_the_visible_envs():
    overlays = object.__new__(PhysicsOverlays)
    overlays.__init__(sim=None, renderer=object(), prefix="test")
    publisher = overlays._meshes = _Publisher()
    calls = []
    viewer = SimpleNamespace(
        capture=None, show_joints=False, show_com=False, show_inertia_boxes=False, show_springs=False
    )
    viewer.set_visible_worlds = lambda worlds, reflow: calls.append(("worlds", worlds, reflow))
    viewer._log_non_shape_state = lambda state: calls.append(("log", viewer.show_joints, viewer.capture is publisher))
    overlays._viewer = viewer
    overlays._state = lambda: "state"
    # Off: nothing is built, logged or published.
    assert overlays.update(None) is False and calls == [] and publisher.published == 0
    overlays.set("joints", True)
    assert overlays.update([0, 2]) is True  # the first frame with overlays needs a render while paused
    assert calls == [("worlds", (0, 2), False), ("log", True, True)] and publisher.published == 1
    assert overlays.update([0, 2]) is False and len(calls) == 3  # same envs: no new visibility call
    # Another overlay switched on while one is drawn needs a render too, or a paused viewer would not show it.
    overlays.set("com", True)
    assert overlays.update([0, 2]) is True and viewer.show_com
    overlays.set("com", False)
    assert overlays.update([0, 2]) is True and not viewer.show_com
    # Switching every overlay off removes the meshes once.
    overlays.set("joints", False)
    assert overlays.update([0, 2]) is True and publisher.hidden == 1
    assert overlays.update([0, 2]) is False and publisher.hidden == 1
