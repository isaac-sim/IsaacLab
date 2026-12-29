# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Check launch validation and startup ordering without creating native engines."""

import sys
import types
import warnings

import pytest
from isaaclab_newton.physics import NewtonCfg
from isaaclab_newton.renderers import NewtonWarpRendererCfg
from isaaclab_ov.renderers import OVRTXLidarCfg, OVRTXRendererCfg, RtxRenderMode, RtxRenderSettingsCfg, ovrtx_launch
from isaaclab_visualizers.newton import NewtonGLBackendCfg

import isaaclab.app.sim_launcher as sim_launcher
from isaaclab.app import launch_simulation
from isaaclab.envs.utils.video_recorder_cfg import VideoRecorderCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import CameraCfg
from isaaclab.sim import SimulationCfg
from isaaclab.utils.tensor_processors import TensorProcessorCfg
from isaaclab.visualizers import ImageViewCfg, PerspectiveCameraCfg, VisualizerCfg, WindowCfg


@pytest.mark.parametrize(
    "output, companion, minimal_only",
    [
        ("simple_shading_full_mdl", None, True),
        ("rgb", "processor", True),
        ("depth", "hdr-processor", False),
        ("rgb", "invalid-processor", None),
        ("simple_shading_full_mdl", "rgb", False),
        ("simple_shading_full_mdl", "depth", True),
        ("simple_shading_full_mdl", "unbound-renderer", False),
        ("simple_shading_full_mdl", "lidar", False),
        (None, "unbound-renderer", False),
        ("simple_shading_full_mdl", "viewer", False),
        ("simple_shading_full_mdl", "xr", False),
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
    if companion == "invalid-processor":
        camera.render_settings = RtxRenderSettingsCfg(render_mode=RtxRenderMode.MINIMAL)
    if companion in ("processor", "hdr-processor", "invalid-processor"):
        inputs = ["depth" if companion == "processor" else "rgb_hdr"]
        camera.tensor_processors = [TensorProcessorCfg(inputs=inputs, outputs=[output])]
    elif companion in ("rgb", "depth"):
        cameras.append(CameraCfg(data_types=[companion], renderer_cfg=OVRTXRendererCfg(enable_shadows=True)))
    elif companion == "lidar":
        camera.renderer_cfg.motion_bvh = "auto"
        cfg.scene.lidar = OVRTXLidarCfg(
            renderer_cfg=camera.renderer_cfg, azimuth_deg=[0.0], elevation_deg=[0.0], fire_time_ns=[0], channel_id=[0]
        )
    elif companion == "unbound-renderer":
        cfg.other = OVRTXRendererCfg()
    elif companion == "xr":
        from isaaclab_teleop.ovxr_cfg import OvxrRendererCfg

        cfg.other = OvxrRendererCfg()
    settings = [camera.render_settings.copy() if camera.render_settings else None for camera in cameras]
    if minimal_only is None:
        with pytest.raises(ValueError, match="rgb_hdr"):
            sim_launcher.validate_launch(cfg)
        with pytest.raises(ValueError, match="rgb_hdr"), launch_simulation(cfg):
            pytest.fail("Invalid configuration reached user code")
        assert calls == []
        return
    with launch_simulation(cfg, {"visualizer": ["newton"]}):
        assert ovrtx_launch.options.get().minimal_only is minimal_only
        assert [camera.render_settings for camera in cameras] == settings
        calls.append("user")
    assert calls == ["register", "user"]


def test_launch_rejects_incompatible_engine_requirements_before_registration(monkeypatch):
    from isaaclab_teleop.ovxr_cfg import OvxrRendererCfg

    monkeypatch.setitem(
        sys.modules, "ovrtx", types.SimpleNamespace(register_schema_paths=lambda: pytest.fail("started"))
    )
    sim = SimulationCfg(device="cuda:0")
    camera = CameraCfg(renderer_cfg=OVRTXRendererCfg(), data_types=["depth"])
    cfg = (sim, camera, OvxrRendererCfg(active_cuda_gpus=(1,)))
    with pytest.raises(ValueError, match="same rendering GPUs"):
        sim_launcher.validate_launch(cfg)
    with pytest.raises(ValueError, match="same rendering GPUs"), launch_simulation(cfg, {"device": "cpu"}):
        pytest.fail("An incompatible combination reached user code")
    sim_launcher.validate_launch(cfg, {"device": "cuda:1"})
    assert sim.device == "cuda:0"
    with pytest.raises(ValueError, match="each SimulationCfg"):
        sim_launcher.validate_launch((sim, SimulationCfg()))
    with pytest.raises(ValueError, match="recording requires a SimulationCfg"):
        sim_launcher.validate_launch(VideoRecorderCfg(source="viz"))
    monkeypatch.setenv("ISAAC_LAB_OVRTX_READ_GPU_TRANSFORMS", "bad")
    with pytest.raises(ValueError, match="READ_GPU_TRANSFORMS"):
        sim_launcher.validate_launch((sim, camera))


def test_newton_rtx_selection_launches_newton_in_rtx_without_a_warning():
    cfg = SimulationCfg(physics=NewtonCfg())
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        cfg, *_ = sim_launcher.validate_launch(cfg, {"visualizer": ["newton_rtx"]})
    assert [viz.backend.visualizer_type for viz in cfg.visualizer_cfgs] == ["newton"]
    assert [viz.backend.initial_renderer for viz in cfg.visualizer_cfgs] == ["rtx"]


def test_newton_gl_alias_selects_newton_without_a_warning():
    cfg = SimulationCfg(
        physics=NewtonCfg(),
        visualizer_cfgs=VisualizerCfg(backend=NewtonGLBackendCfg(initial_renderer="rtx")),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        cfg, *_ = sim_launcher.validate_launch(cfg, {"visualizer": ["newton_gl"]})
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


def test_launch_requirements_are_scoped_to_the_active_simulation(monkeypatch):
    """Only the active backend interprets overrides, even across nested launches and interruptions."""
    calls = []
    monkeypatch.setitem(sys.modules, "ovrtx", types.SimpleNamespace(register_schema_paths=lambda: calls.append("rtx")))
    camera = CameraCfg(
        data_types=["rgb"],
        renderer_cfg=OVRTXRendererCfg(),
        render_settings=RtxRenderSettingsCfg(render_mode=RtxRenderMode.MINIMAL),
    )
    assert not hasattr(camera, "render_mode")
    assert not hasattr(camera, "shading_mode")
    original = camera.renderer_cfg.copy()
    sim_launcher.validate_launch(camera)
    assert camera.renderer_cfg == original
    assert ovrtx_launch.options.get() is None
    with pytest.raises(KeyboardInterrupt), launch_simulation(camera):
        assert camera.renderer_cfg == original
        with launch_simulation(camera.replace(renderer_cfg=NewtonWarpRendererCfg())):
            assert ovrtx_launch.options.get() is None
        assert ovrtx_launch.options.get().minimal_only
        raise KeyboardInterrupt
    assert calls == ["rtx"]
    assert ovrtx_launch.options.get() is None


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
        if views:
            visualizers[0].backend = []  # Mix an unbound view with configured producers.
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
    configs = sim_launcher.validate_launch((scene, sim, recorders), {"visualizer": visualizers, "max_visible_envs": 3})
    (viewer,) = next(c for c in configs if isinstance(c, SimulationCfg)).visualizer_cfgs
    assert viewer.max_visible_envs == 3 and any(node is viewer for node in configs)
    assert viewer.headless == (not visualizers)
    assert any(node is viewer.backend for node in configs)
    if rtx:
        (camera,) = [node for node in configs if isinstance(node, CameraCfg)]
        assert not hasattr(scene, "viewer_camera_0_rtx")
        assert any(node is camera.renderer_cfg for node in configs)
