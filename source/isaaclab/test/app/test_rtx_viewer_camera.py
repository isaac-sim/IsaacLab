# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Launch-time decisions for the OVRTX viewer camera that a Newton GL window can switch to."""

import sys
import types

import pytest
from isaaclab_visualizers.newton import NewtonGLBackendCfg

import isaaclab.app.sim_launcher as sim_launcher
from isaaclab.visualizers import ImageViewCfg, VisualizerCfg, WindowCfg


def _fake_display(monkeypatch: pytest.MonkeyPatch, width: int = 1920, height: int = 1080) -> None:
    """Make the launcher see an X display of the given size, whatever the host."""
    screen = types.SimpleNamespace(width=width, height=height)
    display = types.SimpleNamespace(get_default_screen=lambda: screen)
    monkeypatch.setitem(
        sys.modules, "pyglet", types.SimpleNamespace(display=types.SimpleNamespace(get_display=lambda: display))
    )
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setenv("DISPLAY", ":0")


@pytest.mark.parametrize(
    ("display", "size", "expected"),
    [(True, (1280, 720), (1280, 720)), (False, (1920, 1080), (1920, 1080)), (True, (1920, 1080), None)],
    ids=["fits", "no-display", "oversized"],
)
def test_window_fits_the_display_keeping_its_aspect(monkeypatch: pytest.MonkeyPatch, display, size, expected) -> None:
    if display:
        _fake_display(monkeypatch)
    else:
        monkeypatch.setattr(sys, "platform", "linux")
        monkeypatch.delenv("DISPLAY", raising=False)

    width, height = WindowCfg(size=size).fit_to_display()

    if expected is not None:
        assert (width, height) == expected
    else:
        assert width <= 0.92 * 1920 and height <= 0.92 * 1080
        assert abs(width / height - 1920 / 1080) < 0.01


@pytest.mark.parametrize(
    ("backend_kwargs", "headless", "view", "expected"),
    [
        ({}, False, None, False),
        ({"rtx_camera": False}, False, None, False),
        ({"rtx_camera": True}, False, None, True),
        ({"rtx_camera": True}, True, None, False),
        ({"initial_renderer": "rtx"}, True, None, True),
        ({"initial_renderer": "rtx"}, False, ImageViewCfg(source="/World/envs/env_0/Camera"), True),
    ],
    ids=[
        "default-off",
        "explicit-off",
        "explicit-on",
        "explicit-on-recording-only",
        "rtx-start-recording-only",
        "rtx-start-with-view",
    ],
)
def test_viewer_camera_is_declared_only_when_requested(backend_kwargs, headless, view, expected) -> None:
    visualizer = VisualizerCfg(backend=NewtonGLBackendCfg(**backend_kwargs), headless=headless, view=view)

    assert sim_launcher._wants_rtx_viewer_camera(visualizer) is expected


@pytest.mark.parametrize(("selection", "declared"), [("newton", False), ("newton_gl", False), ("newton_rtx", True)])
def test_only_the_newton_rtx_selection_adds_the_viewer_camera(selection, declared) -> None:
    from isaaclab.scene import InteractiveSceneCfg
    from isaaclab.sim import SimulationCfg

    cfg = types.SimpleNamespace(
        sim=SimulationCfg(physics=sim_launcher.NewtonCfg()),
        scene=InteractiveSceneCfg(num_envs=2, env_spacing=4.0),
    )

    sim_launcher.validate_launch(cfg, {"visualizer": [selection]})

    cameras = [name for name in vars(cfg.scene) if name.startswith("viewer_camera_")]
    assert bool(cameras) is declared
    if declared:
        # The declared camera renders only while its view is shown, and the backend points at it.
        assert vars(cfg.scene)[cameras[0]].render_on_demand
        assert cfg.sim.visualizer_cfgs[0].backend.rtx_camera_path == f"/World/{cameras[0]}"
