# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for the runtime resolution done by :func:`isaaclab.app.launch_simulation`.

Runtimes are never actually started here: launchers named by configs are faked. No GPU required.
"""

import contextlib
import sys
import types
import warnings

import pytest
from isaaclab_newton.physics import NewtonCfg
from isaaclab_ov.renderers import OVRTXLidarCfg, OVRTXRendererCfg, RtxRenderMode
from isaaclab_visualizers.newton import NewtonGLBackendCfg

import isaaclab.app.sim_launcher as sim_launcher
from isaaclab.app import launch_simulation
from isaaclab.envs.utils.video_recorder_cfg import VideoRecorderCfg
from isaaclab.renderers import RendererCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import CameraCfg
from isaaclab.sim import BackendCfg, SimulationCfg
from isaaclab.utils import configclass
from isaaclab.utils.tensor_processors import TensorProcessorCfg
from isaaclab.visualizers import ImageViewCfg, PerspectiveCameraCfg, VisualizerCfg, WindowCfg


@pytest.mark.parametrize(
    "output, companion, minimal_only",
    [
        ("simple_shading_full_mdl", None, True),
        ("rgb", "minimal-setting", True),
        ("edges", "processor", True),
        ("rgb", "invalid-processor", None),
        ("simple_shading_full_mdl", "nested-camera", False),
        ("simple_shading_full_mdl", "minimal-camera", True),
        ("simple_shading_full_mdl", "unbound-renderer", False),
        ("simple_shading_full_mdl", "lidar", False),
        (None, "unbound-renderer", False),
        ("simple_shading_full_mdl", "viewer", False),
        ("simple_shading_full_mdl", "other-consumer", False),
    ],
)
def test_kitless_ovrtx_registers_before_user_code(monkeypatch, output, companion, minimal_only):
    """Resolve every declared consumer before runtime startup, without rewriting camera settings."""
    calls = []
    monkeypatch.setitem(
        sys.modules, "ovrtx", types.SimpleNamespace(register_schema_paths=lambda: calls.append("register"))
    )
    cfg = types.SimpleNamespace(
        sim=SimulationCfg(
            physics=NewtonCfg(),
            device="cpu",
            visualizer_cfgs=VisualizerCfg(
                backend=NewtonGLBackendCfg(initial_renderer="rtx" if companion == "viewer" else "opengl")
            ),
        ),
        scene=InteractiveSceneCfg(num_envs=2, env_spacing=4.0),
    )
    camera = CameraCfg(data_types=[output] if output else [], renderer_cfg=OVRTXRendererCfg())
    cameras = [camera] if output else []
    cfg.scene.nested = types.SimpleNamespace(cameras=cameras)
    if companion in ("minimal-setting", "invalid-processor"):
        camera.renderer_cfg.apply_render_mode(camera, RtxRenderMode.MINIMAL)
    if companion in ("processor", "invalid-processor"):
        inputs = ["rgb_hdr" if companion == "invalid-processor" else "simple_shading_full_mdl"]
        camera.tensor_processors = [TensorProcessorCfg(inputs=inputs, outputs=[output])]
    elif companion in ("nested-camera", "minimal-camera"):
        cameras.append(
            CameraCfg(
                data_types=["rgb" if companion == "nested-camera" else "simple_shading_full_mdl"],
                renderer_cfg=OVRTXRendererCfg(enable_shadows=True),
            )
        )
    elif companion == "lidar":
        camera.renderer_cfg.motion_bvh = "auto"
        cfg.scene.lidar = OVRTXLidarCfg(
            renderer_cfg=camera.renderer_cfg, azimuth_deg=[0.0], elevation_deg=[0.0], fire_time_ns=[0], channel_id=[0]
        )
    elif companion == "unbound-renderer":
        cfg.other = OVRTXRendererCfg(log_level="warn")
    elif companion == "other-consumer":
        cfg.other = RendererCfg()
        cfg.other.prepare_launch = camera.renderer_cfg.prepare_launch
    settings = [dict(camera.render_settings) for camera in cameras]
    if minimal_only is None:
        with pytest.raises(ValueError, match="rgb_hdr"):
            sim_launcher.validate_launch(cfg)
        with pytest.raises(ValueError, match="rgb_hdr"), launch_simulation(cfg):
            pytest.fail("Invalid configuration reached user code")
        assert calls == []
        return
    with launch_simulation(cfg, {"visualizer": ["newton"]}):
        assert all(camera.renderer_cfg._minimal_only is minimal_only for camera in cameras)
        assert [camera.render_settings for camera in cameras] == settings
        if companion == "unbound-renderer":
            assert cfg.other._minimal_only is False
        calls.append("user")
    assert calls == ["register", "user"]


def test_newton_rtx_selection_launches_newton_in_rtx_without_a_warning():
    cfg = SimulationCfg(physics=NewtonCfg())
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        sim_launcher.validate_launch(cfg, {"visualizer": ["newton_rtx"]})
    assert [viz.backend.visualizer_type for viz in cfg.visualizer_cfgs] == ["newton"]
    assert [viz.backend.initial_renderer for viz in cfg.visualizer_cfgs] == ["rtx"]


def test_newton_gl_alias_selects_newton_without_a_warning():
    cfg = SimulationCfg(
        physics=NewtonCfg(),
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
            physics=NewtonCfg(),
            visualizer_cfgs=VisualizerCfg(backend=NewtonGLBackendCfg(initial_renderer="rtx", rtx_camera=False)),
        ),
        scene=InteractiveSceneCfg(num_envs=2, env_spacing=4.0),
    )
    with pytest.raises(ValueError, match="initial_renderer='rtx' requires rtx_camera"):
        sim_launcher.validate_launch(cfg, {})


@pytest.mark.parametrize("outcome", ["ok", "interrupt", "error", "startup_error"])
def test_launch_contexts_close_in_reverse_order(outcome):
    """Prepare all dependencies before startup, including when a later context fails to enter."""
    events = []

    @contextlib.contextmanager
    def connect(port):
        if port == 8002:
            raise RuntimeError("startup failed")
        events.append(f"start {port}")
        try:
            yield
        finally:
            events.append(f"close {port}")

    @configclass
    class PluginCfg(BackendCfg):
        port: int = 8000

        @staticmethod
        def prepare_launch(consumers, configs):
            events.append("prepare")
            return connect(consumers[0].port)

    @configclass
    class OtherCfg(BackendCfg):
        port: int = 8001

        @staticmethod
        def prepare_launch(consumers, configs):
            events.append("prepare other")
            return connect(consumers[0].port)

    cfg = [PluginCfg(), PluginCfg(), OtherCfg(port=8002 if outcome == "startup_error" else 8001)]
    if outcome == "startup_error":
        with pytest.raises(RuntimeError, match="startup failed"), launch_simulation(cfg):
            pytest.fail("User code must not run after startup failure")
        assert events == ["prepare", "prepare other", "start 8000", "close 8000"]
        return

    error = {"interrupt": KeyboardInterrupt, "error": RuntimeError}.get(outcome)
    with pytest.raises(error) if error else contextlib.nullcontext(), launch_simulation(cfg):
        events.append("user")
        if error:
            raise error()

    assert events == ["prepare", "prepare other", "start 8000", "start 8001", "user", "close 8001", "close 8000"]


def test_deprecated_launcher_resolves_once_and_closes_on_interrupt(monkeypatch):
    from isaaclab.app import SimulationLauncher

    events = []

    class Legacy(SimulationLauncher):
        device = "cpu"

        @staticmethod
        def resolve_configs(configs):
            events.append(len(configs))

        def close(self, exit_code=0):
            events.append(exit_code)

    monkeypatch.setattr(sys.modules[__name__], "Legacy", Legacy, raising=False)
    configs = [RendererCfg(), RendererCfg()]
    for cfg in configs:
        cfg.launcher_type = f"{__name__}:Legacy"
    sim_launcher.validate_launch(configs)
    assert not events
    args = {}
    with (
        pytest.warns(DeprecationWarning, match="launcher_type"),
        pytest.raises(KeyboardInterrupt),
        launch_simulation(configs, args),
    ):
        assert args["device"] == "cpu"
        raise KeyboardInterrupt
    assert events == [2, 130]


@pytest.mark.parametrize("producer_count", [0, 1, 2])
def test_shared_view_recording_selects_its_producer_without_a_window(producer_count):
    """Share each perspective producer across recorders, independently of other same-backend viewers."""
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
    cfg = types.SimpleNamespace(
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


@pytest.mark.parametrize("visualizers, rtx", [([], False), (["newton"], False), ([], True)])
def test_legacy_recording_reuses_the_display_producer(visualizers, rtx):
    """Recorders following the scene share one producer, including its headless RTX camera."""
    scene = InteractiveSceneCfg(num_envs=1, env_spacing=1.0)
    sim = SimulationCfg(device="cpu", physics=NewtonCfg())
    if rtx:
        sim.visualizer_cfgs = VisualizerCfg(backend=NewtonGLBackendCfg(initial_renderer="rtx"))
    recorders = [VideoRecorderCfg(source="viz:newton") for _ in range(2)]
    configs = sim_launcher.validate_launch((scene, sim, recorders), {"visualizer": visualizers})
    (viewer,) = sim.visualizer_cfgs
    assert viewer.headless == (not visualizers)
    assert any(node is viewer.backend for node in configs)
    if rtx:
        (camera,) = [node for node in configs if isinstance(node, CameraCfg)]
        assert camera is scene.viewer_camera_0_rtx
        assert any(node is camera.renderer_cfg for node in configs)
