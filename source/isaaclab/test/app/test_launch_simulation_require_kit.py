# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for the ``require_kit`` launcher argument read by :func:`isaaclab.app.launch_simulation`.

``require_kit`` lets a tool state that it needs Kit for a reason the config cannot express --
the URDF/MJCF converters set it because they reach a Kit-only importer extension whenever the
standalone importer wheel is absent. The override is additive: it can turn a kitless launch into
a Kit one, never the reverse.

Kit is never actually started here: the Kit launcher named by the config is faked, and constructing it
is the signal that the Kit branch was taken. No Kit/GPU required.
"""

import argparse
import contextlib
import signal
import sys
import types
import warnings

import isaaclab_isaacsim.app as physx_app
import pytest
from isaaclab_ov.renderers import OVRTXLidarCfg, RtxRenderMode
from isaaclab_visualizers.newton import NewtonGLBackendCfg

import isaaclab.app.sim_launcher as sim_launcher
from isaaclab.app import SimulationLauncher, launch_simulation
from isaaclab.physics import PhysicsCfg
from isaaclab.renderers import RendererCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import CameraCfg
from isaaclab.sim import SimulationCfg
from isaaclab.utils.tensor_processors import TensorProcessorCfg
from isaaclab.visualizers import VisualizerCfg


@pytest.fixture
def kit_branch_taken(monkeypatch: pytest.MonkeyPatch):
    """Report whether ``launch_simulation`` entered its Kit branch, without starting Kit."""
    taken: list[bool] = []

    class FakeKitLauncher(SimulationLauncher):
        def __init__(self, launcher_args):
            taken.append(True)

    monkeypatch.setattr(physx_app, "KitLauncher", FakeKitLauncher)
    return taken


@pytest.mark.parametrize(
    "launcher_args",
    [{"require_kit": True}, argparse.Namespace(require_kit=True), {"visualizer": ["kit"], "require_kit": False}],
    ids=["dict", "namespace", "false_preserves_kit_requirement"],
)
def test_require_kit_is_additive(kit_branch_taken, launcher_args):
    with launch_simulation(cfg=SimulationCfg(physics=PhysicsCfg(), device="cpu"), launcher_args=launcher_args):
        pass

    assert kit_branch_taken == [True]


def test_launcher_overrides_only_named_ovrtx_startup_settings():
    parser = argparse.ArgumentParser()
    sim_launcher.add_launcher_args(parser)
    args = parser.parse_args(["--ovrtx_setting", "/test/color=false", "--ovrtx_setting", "/test/label=a=b"])
    sim_cfg = SimulationCfg(physics=sim_launcher.OvPhysxCfg(), ovrtx_settings=["/test/color=true", "/test/count=3"])
    sim_launcher.validate_launch(sim_cfg, args)
    assert sim_cfg.ovrtx_settings == ["/test/color=false", "/test/count=3", "/test/label=a=b"]

    with pytest.raises(ValueError, match="/path=value"):
        sim_launcher.validate_launch(sim_cfg, {"ovrtx_settings": ["missing-assignment"]})


def test_kit_rejects_ovrtx_before_loading_runtime(monkeypatch: pytest.MonkeyPatch):
    class CustomPhysxCfg(sim_launcher.PhysxCfg):
        pass

    calls = []
    monkeypatch.setitem(
        sys.modules, "ovrtx", types.SimpleNamespace(register_schema_paths=lambda: calls.append("register"))
    )
    monkeypatch.setattr(physx_app, "KitLauncher", lambda _: pytest.fail("Invalid runtime reached Kit launch"))

    for cfg, launcher_args in (
        (types.SimpleNamespace(physics=PhysicsCfg(), renderer=sim_launcher.OVRTXRendererCfg()), {"require_kit": True}),
        (
            SimulationCfg(
                physics=CustomPhysxCfg(),
                visualizer_cfgs=VisualizerCfg(backend=NewtonGLBackendCfg(initial_renderer="rtx")),
            ),
            {"visualizer": ["newton"]},
        ),
    ):
        with pytest.raises(ValueError, match="OVRTX runtime"):
            with launch_simulation(cfg, launcher_args):
                pass

    assert calls == []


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
            physics=sim_launcher.NewtonCfg(),
            device="cpu",
            visualizer_cfgs=VisualizerCfg(
                backend=NewtonGLBackendCfg(initial_renderer="rtx" if companion == "viewer" else "opengl")
            ),
        ),
        scene=InteractiveSceneCfg(num_envs=2, env_spacing=4.0),
    )
    camera = CameraCfg(data_types=[output] if output else [], renderer_cfg=sim_launcher.OVRTXRendererCfg())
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
                renderer_cfg=sim_launcher.OVRTXRendererCfg(enable_shadows=True),
            )
        )
    elif companion == "lidar":
        camera.renderer_cfg.motion_bvh = "auto"
        cfg.scene.lidar = OVRTXLidarCfg(
            renderer_cfg=camera.renderer_cfg, azimuth_deg=[0.0], elevation_deg=[0.0], fire_time_ns=[0], channel_id=[0]
        )
    elif companion == "unbound-renderer":
        cfg.other = sim_launcher.OVRTXRendererCfg(log_level="warn")
    elif companion == "other-consumer":
        cfg.other = RendererCfg()
        cfg.other.launcher_type = sim_launcher.OVRTXRendererCfg.launcher_type
    settings = [dict(camera.render_settings) for camera in cameras]
    if minimal_only is None:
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


def test_kit_run_drops_the_implicit_ovrtx_viewer_camera(monkeypatch: pytest.MonkeyPatch):
    """A Kit run cannot load the OVRTX runtime, so its Newton GL window keeps the OpenGL view only."""
    from isaaclab_visualizers.newton import NewtonGLBackendCfg

    from isaaclab.scene import InteractiveSceneCfg
    from isaaclab.visualizers import VisualizerCfg, WindowCfg

    monkeypatch.setattr(WindowCfg, "fit_to_display", lambda self: (640, 360))  # As on a small display.

    visualizer = VisualizerCfg(window=WindowCfg(size=(5000, 3000)), backend=NewtonGLBackendCfg(rtx_camera=True))
    cfg = types.SimpleNamespace(
        sim=SimulationCfg(physics=sim_launcher.NewtonCfg(), visualizer_cfgs=visualizer),
        scene=InteractiveSceneCfg(num_envs=2, env_spacing=4.0),
    )

    configs, kit_sources = sim_launcher.validate_launch(cfg, {"require_kit": True})

    assert kit_sources
    assert not [name for name in vars(cfg.scene) if name.startswith("viewer_camera_")]
    # The camera only justified fitting the window to the display and listing scene cameras, so none of it stays.
    launched = cfg.sim.visualizer_cfgs[0]  # The launcher may hold a copy of the declaration.
    assert launched.window.size == (5000, 3000) and not launched.streaming_view
    assert not [node for node in configs if isinstance(node, sim_launcher.OVRTXRendererCfg)]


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


@pytest.mark.parametrize("visualizers,source", [([], "newton"), (["newton"], "newton"), ([], "kit")])
def test_legacy_recording_reuses_the_display_producer(kit_branch_taken, visualizers, source):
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
        assert args.get("enable_cameras", False) == (source == "kit")
    assert kit_branch_taken == [True] * (source == "kit")


def test_launching_kit_warns_with_the_reason_it_is_needed(kit_branch_taken):
    with pytest.warns(FutureWarning, match=r"Running on Isaac Sim \(Kit\) is deprecated .*explicit Kit requirement"):
        with launch_simulation(SimulationCfg(physics=PhysicsCfg(), device="cpu"), {"require_kit": True}):
            pass

    assert kit_branch_taken == [True]


def test_close_removes_temporary_usd_layers_before_kit_exits(monkeypatch: pytest.MonkeyPatch, tmp_path):
    """Kit's close terminates the process without atexit handlers, so temporary layers go first."""
    from pathlib import Path

    import isaaclab.utils.assets as assets_utils

    monkeypatch.setattr(assets_utils.tempfile, "gettempdir", lambda: str(tmp_path))
    temporary = Path(assets_utils._temporary_usd_dir())
    (temporary / "isaaclab_usd_layer").mkdir(parents=True)
    existed_at_kit_close = []
    launcher = physx_app.KitLauncher.__new__(physx_app.KitLauncher)
    launcher._app = types.SimpleNamespace(
        update=lambda: None, close=lambda exit_code: existed_at_kit_close.append(temporary.exists())
    )

    launcher.close()

    assert existed_at_kit_close == [False]


@pytest.mark.parametrize("launcher_args", [{"livestream": 1}, {"xr": True}], ids=["livestream", "xr"])
def test_livestream_and_xr_launch_kit_without_the_deprecation_warning(kit_branch_taken, launcher_args):
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message="Running on Isaac Sim")
        with launch_simulation(
            SimulationCfg(physics=PhysicsCfg(), device="cpu"), {"require_kit": True, **launcher_args}
        ):
            pass

    assert kit_branch_taken == [True]


def test_the_xr_environment_variable_launches_kit_without_the_deprecation_warning(kit_branch_taken, monkeypatch):
    monkeypatch.setenv("XR", "1")
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message="Running on Isaac Sim")
        with launch_simulation(SimulationCfg(physics=PhysicsCfg(), device="cpu"), {"require_kit": True}):
            pass

    assert kit_branch_taken == [True]


@pytest.mark.kitless
def test_physics_selector_preserves_matching_configs_and_replaces_other_selections():
    """Explicit backend and solver selections retain tuning; automatic PhysX keeps its release meaning."""
    from isaaclab_newton.physics import NewtonCfg, VBDSolverCfg
    from isaaclab_ov.physics import OvPhysxCfg

    from isaaclab.physics import PhysxAutoCfg

    kit_physics = sim_launcher.PhysxCfg(gpu_max_rigid_contact_count=123456)
    cfg = SimulationCfg(physics=kit_physics, device="cpu")
    with pytest.warns(FutureWarning, match="'isaacsim_physx' runs on Isaac Sim"):
        sim_launcher.validate_launch(cfg, {"physics": "isaacsim_physx"})
    assert cfg.physics.to_dict() == kit_physics.to_dict()

    tuned_ovphysx = OvPhysxCfg(enable_enhanced_determinism=True, gpu_max_rigid_contact_count=123456)
    for physics, selector, expected in (
        (tuned_ovphysx, "ovphysx", tuned_ovphysx),
        (NewtonCfg(num_substeps=4), "newton_mjwarp", NewtonCfg(num_substeps=4)),
        (
            NewtonCfg(solver_cfg=VBDSolverCfg(), num_substeps=4),
            "newton_vbd",
            NewtonCfg(solver_cfg=VBDSolverCfg(), num_substeps=4),
        ),
        (NewtonCfg(), "ovphysx", OvPhysxCfg()),
        (NewtonCfg(num_substeps=4), "newton_vbd", NewtonCfg(solver_cfg=VBDSolverCfg())),
        (PhysxAutoCfg(isaacsim_physx=kit_physics, ovphysx=tuned_ovphysx), "physx", tuned_ovphysx),
    ):
        cfg = SimulationCfg(physics=physics, device="cpu")
        sim_launcher.validate_launch(cfg, {"physics": selector, "visualizer": []})
        assert cfg.physics.to_dict() == expected.to_dict()


@pytest.mark.kitless
@pytest.mark.parametrize("kit", [False, True], ids=["ovphysx", "isaacsim-physx"])
def test_automatic_rtx_preserves_camera_palette_and_kit_settings(kit):
    """Runtime selection retains the existing camera palette and explicit Kit renderer tuning."""
    from isaaclab.sensors import CameraCfg
    from isaaclab.sim import PinholeCameraCfg

    from isaaclab_tasks.utils.presets import MultiBackendRendererCfg, set_isaac_rtx_global_settings

    palette = {"class:cube": (255, 36, 66, 255)}
    scene = InteractiveSceneCfg(num_envs=1, env_spacing=1.0)
    scene.camera = CameraCfg(
        prim_path="{ENV_REGEX_NS}/Camera",
        height=8,
        width=16,
        spawn=PinholeCameraCfg(),
        renderer_cfg=MultiBackendRendererCfg().rtx,
        semantic_segmentation_mapping=palette,
    )
    set_isaac_rtx_global_settings(scene.camera.renderer_cfg, antialiasing_mode="DLAA")
    cfg = types.SimpleNamespace(
        sim=SimulationCfg(physics=sim_launcher.PhysxCfg() if kit else sim_launcher.OvPhysxCfg()), scene=scene
    )

    sim_launcher.validate_launch(cfg, {"visualizer": []})

    renderer = scene.camera.renderer_cfg
    assert isinstance(renderer, sim_launcher.IsaacRtxRendererCfg if kit else sim_launcher.OVRTXRendererCfg)
    assert renderer.semantic_segmentation_mapping == palette
    if kit:
        assert renderer.global_settings.antialiasing_mode == "DLAA"


def test_validation_does_not_import_runtime_launchers():
    """Validation accepts a backend whose launcher is not installed; only a launch imports the launcher."""
    renderer = RendererCfg()
    renderer.launcher_type = "_isaaclab_missing_backend.app:Launcher"
    cfg = types.SimpleNamespace(sim=SimulationCfg(physics=PhysicsCfg(), device="cpu"), renderer=renderer)

    configs, kit_sources = sim_launcher.validate_launch(cfg, {})
    assert any(node is renderer for node in configs)
    assert not kit_sources
    with pytest.raises(ModuleNotFoundError) as error, sim_launcher.launch_simulation(cfg):
        pytest.fail("A launch whose launcher is not installed reached user code")
    assert error.value.name == "_isaaclab_missing_backend"
