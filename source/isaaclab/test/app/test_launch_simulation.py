# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause


"""Configured runtimes and recording producers start and close independently of Kit."""

import argparse
import contextlib
import signal
import sys
import types
import warnings

import pytest
from isaaclab_visualizers.newton import NewtonGLBackendCfg

import isaaclab.app.sim_launcher as sim_launcher
from isaaclab.app import SimulationLauncher, launch_simulation
from isaaclab.renderers import RendererCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationCfg
from isaaclab.visualizers import VisualizerCfg


def test_kitless_ovrtx_registers_before_user_code(monkeypatch: pytest.MonkeyPatch):
    calls = []
    monkeypatch.setitem(
        sys.modules, "ovrtx", types.SimpleNamespace(register_schema_paths=lambda: calls.append("register"))
    )
    cfg = types.SimpleNamespace(
        sim=SimulationCfg(
            physics=sim_launcher.NewtonCfg(),
            device="cpu",
            visualizer_cfgs=VisualizerCfg(backend=NewtonGLBackendCfg(initial_renderer="rtx")),
        ),
        scene=InteractiveSceneCfg(num_envs=2, env_spacing=4.0),
    )
    with launch_simulation(cfg, {"visualizer": ["newton"]}):
        calls.append("user")

    assert calls == ["register", "user"]


def test_newton_rtx_selection_launches_newton_in_rtx_without_a_warning():
    cfg = SimulationCfg(physics=sim_launcher.NewtonCfg())
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        sim_launcher.validate_launch(cfg, {"visualizer": ["newton_rtx"]})
    assert [viz.backend.visualizer_type for viz in cfg.visualizer_cfgs] == ["newton"]
    assert [viz.backend.initial_renderer for viz in cfg.visualizer_cfgs] == ["rtx"]


def test_newton_gl_alias_selects_newton_without_a_warning():
    cfg = SimulationCfg(
        physics=sim_launcher.NewtonCfg(),
        visualizer_cfgs=VisualizerCfg(backend=NewtonGLBackendCfg(initial_renderer="rtx")),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        sim_launcher.validate_launch(cfg, {"visualizer": ["newton_gl"]})
    assert [viewer.backend.visualizer_type for viewer in cfg.visualizer_cfgs] == ["newton"]
    assert [viewer.backend.initial_renderer for viewer in cfg.visualizer_cfgs] == ["opengl"]


def test_initial_renderer_opens_in_opengl_and_rtx_needs_the_viewer_camera():
    assert NewtonGLBackendCfg().initial_renderer == "opengl"
    cfg = types.SimpleNamespace(
        sim=SimulationCfg(
            physics=sim_launcher.NewtonCfg(),
            visualizer_cfgs=VisualizerCfg(backend=NewtonGLBackendCfg(initial_renderer="rtx", rtx_camera=False)),
        ),
        scene=InteractiveSceneCfg(num_envs=2, env_spacing=4.0),
    )
    with pytest.raises(ValueError, match="initial_renderer='rtx' requires rtx_camera"):
        sim_launcher.validate_launch(cfg, {})


@pytest.mark.parametrize(("outcome", "exit_code"), [("ok", 0), ("interrupt", 130), ("error", 1)])
def test_config_named_launcher_starts_and_closes(monkeypatch: pytest.MonkeyPatch, outcome, exit_code):
    """A config-selected launcher closes on success, interruption or failure with the matching exit status."""
    events = []

    class FakeLauncher(SimulationLauncher):
        def __init__(self, launcher_args):
            events.append("start")

        def close(self, exit_code=0):
            events.append(exit_code)

    class CustomRendererCfg(RendererCfg):
        launcher_type = "fake_runtime:FakeLauncher"

    monkeypatch.setitem(sys.modules, "fake_runtime", types.SimpleNamespace(FakeLauncher=FakeLauncher))
    cfg = argparse.Namespace(physics=sim_launcher.NewtonCfg(), renderer=CustomRendererCfg())

    with contextlib.suppress(KeyboardInterrupt, RuntimeError), launch_simulation(cfg):
        events.append("user")
        if outcome == "interrupt":
            signal.raise_signal(signal.SIGINT)
        elif outcome == "error":
            raise RuntimeError("user failure")

    assert events == ["start", "user", exit_code]


@pytest.mark.parametrize("producer_count", [0, 1, 2])
def test_shared_view_recording_selects_its_producer_without_a_window(producer_count):
    """Share each perspective producer across recorders, independently of other same-backend viewers."""
    from types import SimpleNamespace

    from isaaclab_newton.physics import NewtonCfg
    from isaaclab_visualizers.newton import NewtonGLBackendCfg

    from isaaclab.envs.utils.video_recorder_cfg import VideoRecorderCfg
    from isaaclab.sim import SimulationCfg
    from isaaclab.visualizers import ImageViewCfg, PerspectiveCameraCfg, WindowCfg

    views = [ImageViewCfg(source=PerspectiveCameraCfg()) for _ in range(producer_count)]
    visualizers = [
        VisualizerCfg(view=view, window=WindowCfg(size=(128, 96)), backend=NewtonGLBackendCfg()) for view in views
    ]
    if producer_count == 1:
        visualizers = visualizers[0]  # SimulationCfg also accepts a single configuration.
        visualizers.backend = []  # Recording supplies the default producer.
    else:
        visualizers.insert(
            0, VisualizerCfg(backend=NewtonGLBackendCfg())
        )  # An unrelated viewer of the same backend must stay inactive.
    cfg = SimpleNamespace(
        sim=SimulationCfg(device="cpu", physics=NewtonCfg(), visualizer_cfgs=visualizers),
        video_recorders=[
            VideoRecorderCfg(source=view) for view in views or [ImageViewCfg(source="front")] for _ in range(2)
        ],
    )
    with launch_simulation(cfg, {"visualizer": [], "headless": True}):
        assert len(cfg.sim.visualizer_cfgs) == producer_count
        for producer, view in zip(cfg.sim.visualizer_cfgs, views, strict=True):
            assert producer.headless
            assert producer.view is view
            assert producer.window.size == (128, 96)


@pytest.mark.parametrize("visualizers,source", [([], "newton"), (["newton"], "newton")])
def test_legacy_recording_reuses_the_display_producer(visualizers, source):
    """Display and multiple legacy recorders create one producer when none was configured."""
    from types import SimpleNamespace

    from isaaclab.envs.utils.video_recorder_cfg import VideoRecorderCfg
    from isaaclab.sim import SimulationCfg

    cfg = SimpleNamespace(
        sim=SimulationCfg(device="cpu", physics=sim_launcher.NewtonCfg()),
        video_recorders=[VideoRecorderCfg(source=f"viz:{source}"), VideoRecorderCfg(source=f"viz:{source}")],
    )
    args = {"visualizer": visualizers}
    with launch_simulation(cfg, args):
        assert len(cfg.sim.visualizer_cfgs) == 1
        assert cfg.sim.visualizer_cfgs[0].headless == (not visualizers)


@pytest.mark.parametrize(
    "options",
    [{"physics": "isaacsim_physx"}, {"visualizer": ["kit"]}, {"require_kit": True}, {"livestream": 1}, {"xr": True}],
)
def test_retired_runtime_requests_fail_before_startup(options, monkeypatch):
    """A retired selection must not silently run a different backend."""
    monkeypatch.setattr(
        sim_launcher, "string_to_callable", lambda _: pytest.fail("Invalid selection started a runtime")
    )
    with pytest.raises(ValueError):
        with launch_simulation(SimulationCfg(device="cpu"), options):
            pytest.fail("Invalid selection reached user code")
