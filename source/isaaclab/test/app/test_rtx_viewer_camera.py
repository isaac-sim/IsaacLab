# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Launch-time decisions for the OVRTX viewer camera that a Newton GL window can switch to."""

import sys
import types

import pytest
from isaaclab_visualizers.newton.newton_visualizer_cfg import NewtonGLBackendCfg, declare_viewer_camera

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


def test_oversized_window_shrinks_to_fit_the_display_keeping_its_aspect(monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_display(monkeypatch)

    width, height = WindowCfg(size=(1920, 1080)).fit_to_display()

    assert width <= 0.92 * 1920 and height <= 0.92 * 1080
    assert abs(width / height - 1920 / 1080) < 0.01


def test_window_that_already_fits_is_unchanged(monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_display(monkeypatch)

    assert WindowCfg(size=(1280, 720)).fit_to_display() == (1280, 720)


def test_window_size_is_unchanged_without_a_display_to_query(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.delenv("DISPLAY", raising=False)

    assert WindowCfg(size=(1920, 1080)).fit_to_display() == (1920, 1080)


@pytest.mark.parametrize(
    ("backend_kwargs", "headless", "view", "expected"),
    [
        ({"rtx_camera": False}, False, None, False),
        ({"rtx_camera": True}, False, None, True),
        ({"rtx_camera": True}, True, None, False),
        ({"initial_renderer": "rtx"}, True, None, True),
        ({"initial_renderer": "rtx"}, False, ImageViewCfg(source="/World/envs/env_0/Camera"), True),
    ],
)
def test_viewer_camera_is_declared_only_when_requested(backend_kwargs, headless, view, expected) -> None:
    from isaaclab.scene import InteractiveSceneCfg

    scene = InteractiveSceneCfg(num_envs=1, env_spacing=4.0)
    viewer = VisualizerCfg(backend=NewtonGLBackendCfg(**backend_kwargs), headless=headless, view=view)
    declare_viewer_camera(scene, 0, viewer)
    assert hasattr(scene, "viewer_camera_0_rtx") is expected
    if expected:
        assert scene.viewer_camera_0_rtx.render_settings.quality == 0


@pytest.mark.parametrize(("selection", "declared"), [("newton", False), ("newton_gl", False), ("newton_rtx", True)])
def test_only_the_newton_rtx_selection_adds_the_viewer_camera(selection, declared) -> None:
    from isaaclab.scene import InteractiveSceneCfg
    from isaaclab.sensors import CameraCfg
    from isaaclab.sim import SimulationCfg

    cfg = types.SimpleNamespace(
        sim=SimulationCfg(physics=sim_launcher.NewtonCfg()),
        scene=InteractiveSceneCfg(num_envs=2, env_spacing=4.0),
    )

    sim_launcher.validate_launch(cfg, {"visualizer": [selection]})

    cameras = [entity for entity in vars(cfg.scene).values() if isinstance(entity, CameraCfg)]
    if declared:
        (camera,) = cameras
        assert camera.render_on_demand
        assert cfg.sim.visualizer_cfgs[0].backend.rtx_camera_path == camera.prim_path
    else:
        assert not cameras
