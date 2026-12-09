# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Unit tests for :meth:`SimulationContext.advance`."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from isaaclab.sim.simulation_context import SimulationContext

pytestmark = pytest.mark.unit


class _RenderingContext(SimulationContext):
    is_rendering = True


@pytest.mark.parametrize(("folded", "render_after"), [(False, [6, 12]), (True, [8, 12])])
def test_advance_renders_when_physics_steps_cross_the_render_interval(folded: bool, render_after: list[int]) -> None:
    """Three environment steps of 4 physics steps render every 6 physics steps, also when one call runs all 4."""
    sim = object.__new__(_RenderingContext)
    sim.cfg = SimpleNamespace(dt=0.01, render_interval=6)
    sim.backend_manager = SimpleNamespace(handles_decimation=lambda: folded)
    sim._advanced_steps = 0
    log = []
    sim.step = lambda render: log.append("step")
    sim.render = lambda skip_app_pumping: log.append("render")
    for _ in range(3):
        sim.advance(4, apply=lambda: log.append("apply"), update=log.append)
    steps = 4 if folded else 1
    expected = []
    for tick in range(steps, 13, steps):
        expected += ["apply", "step"] + (["render"] if tick in render_after else []) + [pytest.approx(0.01 * steps)]
    assert log == expected
