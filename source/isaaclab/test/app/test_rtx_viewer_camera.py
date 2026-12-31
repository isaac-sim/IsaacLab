# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Launch-time decisions for the OVRTX viewer camera that a Newton GL window can switch to."""

import argparse
import sys
import types

import pyglet
import pytest
from isaaclab_newton.physics import NewtonCfg
from isaaclab_ov.renderers import RtxRenderSettingsCfg
from isaaclab_visualizers.newton import NewtonGLBackendCfg

from isaaclab.app import add_launcher_args, launch_simulation, validate_launch
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import CameraCfg
from isaaclab.sim import SimulationCfg
from isaaclab.visualizers import ImageViewCfg, VisualizerCfg, WindowCfg


@pytest.mark.parametrize(
    ("size", "has_display", "expected"),
    [((2000, 1000), True, (920, 460)), ((800, 450), True, (800, 450)), ((1600, 900), False, (1600, 900))],
)
def test_rtx_camera_matches_the_window_at_launch(monkeypatch, size, has_display, expected):
    monkeypatch.setattr(sys, "platform", "linux")
    if has_display:
        monkeypatch.setenv("DISPLAY", ":0")
    else:
        monkeypatch.delenv("DISPLAY", raising=False)
    screen = types.SimpleNamespace(width=1000, height=750)
    display = types.SimpleNamespace(get_default_screen=lambda: screen)
    monkeypatch.setattr(pyglet, "display", types.SimpleNamespace(get_display=lambda: display))

    viewer = VisualizerCfg(backend=NewtonGLBackendCfg(initial_renderer="rtx"), window=WindowCfg(size=size))
    scene = InteractiveSceneCfg(num_envs=2, env_spacing=4.0)
    sim = SimulationCfg(visualizer_cfgs=[viewer])
    configs = validate_launch((sim, scene))
    assert sim.visualizer_cfgs[0].window.size == size
    camera = next(node for node in configs if isinstance(node, CameraCfg))
    active = next(node for node in configs if isinstance(node, VisualizerCfg))
    assert active.window.size == (camera.width, camera.height) == expected


@pytest.mark.parametrize(
    ("backend", "headless", "view", "expected"),
    [
        (NewtonGLBackendCfg(), False, None, False),
        (NewtonGLBackendCfg(rtx_camera=False), False, None, False),
        (NewtonGLBackendCfg(rtx_camera=True, rtx_render_settings={"omni:rtx:rtpt:spp": ("Int", 2)}), False, None, True),
        (NewtonGLBackendCfg(rtx_camera=True), True, None, False),
        (NewtonGLBackendCfg(initial_renderer="rtx"), True, None, True),
        (NewtonGLBackendCfg(initial_renderer="rtx"), False, ImageViewCfg(source="/World/envs/env_0/Camera"), True),
    ],
)
def test_viewer_camera_is_declared_only_when_requested(backend, headless, view, expected) -> None:
    viewer = VisualizerCfg(backend=backend, headless=headless, view=view)
    scene = InteractiveSceneCfg(num_envs=2, env_spacing=4.0)
    configs = validate_launch(types.SimpleNamespace(sim=SimulationCfg(visualizer_cfgs=viewer), scene=scene))
    cameras = [node for node in configs if isinstance(node, CameraCfg)]
    assert bool(cameras) is expected
    if expected:
        assert cameras[0].render_settings.quality == 0
        active = next(node for node in configs if isinstance(node, VisualizerCfg))
        assert cameras[0].render_settings is active.backend.rtx_render_settings
        if isinstance(backend.rtx_render_settings, dict):
            assert cameras[0].render_settings.samples_per_pixel == 2


@pytest.mark.parametrize("selection", [None, "newton", "newton_gl", "newton_rtx"])
def test_only_the_newton_rtx_selection_adds_the_viewer_camera(selection) -> None:
    cfg = types.SimpleNamespace(
        sim=SimulationCfg(physics=NewtonCfg()),
        scene=InteractiveSceneCfg(num_envs=2, env_spacing=4.0),
    )

    parser = argparse.ArgumentParser()
    add_launcher_args(parser)
    if selection is None:
        cfg.sim.visualizer_cfgs = VisualizerCfg(backend=NewtonGLBackendCfg(initial_renderer="rtx"))
    configs = validate_launch(cfg, parser.parse_args(["--viz", selection] if selection else []))
    viewers = [node for node in configs if isinstance(node, VisualizerCfg)]
    assert bool(viewers) == (selection is not None)
    cameras = [node for node in configs if isinstance(node, CameraCfg)]
    assert not hasattr(cfg.scene, "viewer_camera_0_rtx")
    if selection == "newton_rtx":
        (camera,) = cameras
        assert camera.renderer_cfg is viewers[0].backend.rtx_renderer_cfg
        assert viewers[0].backend.rtx_camera_path == camera.prim_path
    else:
        assert not cameras


def test_validation_preserves_declarations_and_launch_owns_only_its_camera(monkeypatch):
    """A preview cannot erase the viewer, and a conflicting name cannot overwrite user sensors."""
    monkeypatch.setitem(sys.modules, "ovrtx", types.SimpleNamespace(register_schema_paths=lambda: None))
    viewer = VisualizerCfg(
        backend=NewtonGLBackendCfg(initial_renderer="rtx", rtx_render_settings=RtxRenderSettingsCfg(quality=1)),
        eye=(1.0, 2.0, 3.0),
        window=WindowCfg(size=(320, 240)),
    )
    sim = SimulationCfg(device="cpu", visualizer_cfgs=viewer)
    scene = InteractiveSceneCfg(num_envs=1, env_spacing=1.0)
    assert not any(isinstance(c, CameraCfg) for c in validate_launch((sim, scene), {"visualizer": []}))
    with launch_simulation((sim, scene)):
        camera = scene.viewer_camera_0_rtx
        assert camera.offset.pos == viewer.eye and (camera.width, camera.height) == (320, 240)
        assert camera.render_settings.quality == 1
        assert camera.render_on_demand and sim.visualizer_cfgs[0].backend.rtx_camera_path == camera.prim_path
    assert not hasattr(scene, "viewer_camera_0_rtx")
    scene.viewer_camera_0_rtx = CameraCfg(prim_path="/World/other", width=77)
    with pytest.raises(ValueError, match="viewer_camera_0_rtx"):
        validate_launch((sim, scene))
    assert scene.viewer_camera_0_rtx.width == 77
