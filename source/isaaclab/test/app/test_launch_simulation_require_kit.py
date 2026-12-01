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
from collections.abc import Sequence

import isaaclab_isaacsim.app as physx_app
import pytest
from isaaclab_ov.renderers import OVRTXLidarCfg, OVRTXRendererCfg, RtxRenderMode
from isaaclab_visualizers.newton import NewtonGLBackendCfg

import isaaclab.app.sim_launcher as sim_launcher
from isaaclab.app import SimulationLauncher, launch_simulation
from isaaclab.physics import PhysicsCfg
from isaaclab.renderers import RendererCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import CameraCfg
from isaaclab.sim import SimulationCfg
from isaaclab.utils.tensor_processors import TensorProcessorCfg
from isaaclab.visualizers import VisualizerCfg, WindowCfg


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


def test_the_launcher_physics_selector_warns_for_isaac_sim_and_still_selects_it():
    from isaaclab_isaacsim.physics import PhysxCfg

    cfg = SimulationCfg(device="cpu")
    with pytest.warns(FutureWarning, match="'isaacsim_physx' runs on Isaac Sim"):
        sim_launcher.validate_launch(cfg, {"physics": "isaacsim_physx"})
    assert isinstance(cfg.physics, PhysxCfg)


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


def _ovrtx_camera(
    *data_types: str,
    mode: RtxRenderMode | None = None,
    processors: Sequence[TensorProcessorCfg] = (),
    renderer: OVRTXRendererCfg | None = None,
    name: str = "Camera",
) -> CameraCfg:
    camera = CameraCfg(
        prim_path=f"/World/{name}",
        width=16,
        height=16,
        data_types=list(data_types),
        renderer_cfg=OVRTXRendererCfg() if renderer is None else renderer,
        tensor_processors=list(processors),
    )
    if mode is not None:
        OVRTXRendererCfg.apply_render_mode(camera, mode)
    return camera


def _ovrtx_lidar() -> OVRTXLidarCfg:
    return OVRTXLidarCfg(
        prim_path="/World/Lidar", azimuth_deg=[0.0], elevation_deg=[0.0], fire_time_ns=[0], channel_id=[0]
    )


def _lidar_sharing_the_camera_renderer() -> dict[str, CameraCfg | OVRTXLidarCfg]:
    camera, lidar = _ovrtx_camera("simple_shading_full_mdl"), _ovrtx_lidar()
    # Assignment shares the renderer object; passing it to the lidar's constructor would copy it.
    lidar.renderer_cfg = camera.renderer_cfg
    return {"camera": camera, "lidar": lidar}


@pytest.mark.kitless
@pytest.mark.parametrize(
    "entries, minimal_only",
    [
        pytest.param(lambda: {"camera": _ovrtx_camera("rgb", mode=RtxRenderMode.MINIMAL)}, True, id="minimal-rgb"),
        pytest.param(lambda: {"camera": _ovrtx_camera("simple_shading_constant_diffuse")}, True, id="shortcut"),
        pytest.param(
            lambda: {
                "camera": _ovrtx_camera("rgb", "simple_shading_diffuse_mdl", mode=RtxRenderMode.REAL_TIME_PATH_TRACING)
            },
            True,
            id="shortcut-precedence",
        ),
        pytest.param(lambda: {"camera": _ovrtx_camera("rgb")}, False, id="default-rgb"),
        pytest.param(
            lambda: {
                "camera": _ovrtx_camera(
                    "edges", processors=[TensorProcessorCfg(inputs=["simple_shading_full_mdl"], outputs=["edges"])]
                )
            },
            True,
            id="processor-input",
        ),
        pytest.param(
            lambda: {
                "camera": _ovrtx_camera(
                    "processed",
                    mode=RtxRenderMode.MINIMAL,
                    processors=[
                        TensorProcessorCfg(inputs=["rgb"], outputs=["rgb_hdr"]),
                        TensorProcessorCfg(inputs=["rgb_hdr"], outputs=["processed"]),
                    ],
                )
            },
            True,
            id="processor-produced-hdr",
        ),
        pytest.param(
            lambda: {
                "camera": _ovrtx_camera(
                    "rgb",
                    mode=RtxRenderMode.MINIMAL,
                    processors=[TensorProcessorCfg(inputs=["rgb_hdr"], outputs=["rgb"])],
                )
            },
            False,
            id="minimal-with-hdr-processor-input",
        ),
        pytest.param(
            lambda: {"a": _ovrtx_camera("simple_shading_full_mdl"), "b": _ovrtx_camera("rgb", name="B")},
            False,
            id="mixed",
        ),
        pytest.param(
            lambda: {
                "a": _ovrtx_camera("simple_shading_full_mdl"),
                "b": _ovrtx_camera(
                    "rgb", mode=RtxRenderMode.MINIMAL, renderer=OVRTXRendererCfg(enable_shadows=True), name="B"
                ),
            },
            True,
            id="renderer-per-camera",
        ),
        pytest.param(
            lambda: {"camera": _ovrtx_camera("simple_shading_full_mdl"), "lidar": _ovrtx_lidar()}, False, id="lidar"
        ),
        pytest.param(_lidar_sharing_the_camera_renderer, False, id="lidar-sharing-the-camera-renderer"),
        pytest.param(lambda: {"renderer": OVRTXRendererCfg()}, False, id="no-camera"),
    ],
)
def test_ovrtx_starts_minimal_only_when_every_consumer_is_a_minimal_camera(entries, minimal_only):
    """Every OVRTX renderer config records whether native startup can omit real-time path tracing and path tracing."""
    scene = InteractiveSceneCfg(num_envs=1, env_spacing=1.0)
    vars(scene).update(entries())
    cfg = types.SimpleNamespace(sim=SimulationCfg(physics=sim_launcher.NewtonCfg(), device="cpu"), scene=scene)

    configs, _ = sim_launcher.validate_launch(cfg, {"visualizer": []})

    renderers = [node for node in configs if isinstance(node, OVRTXRendererCfg)]
    assert renderers and all(renderer._minimal_only is minimal_only for renderer in renderers)


@pytest.mark.kitless
@pytest.mark.parametrize(
    "with_scene, viewer_settings, minimal_only",
    [
        pytest.param(True, {}, False, id="declared"),
        pytest.param(
            True, {"omni:rtx:rendermode": ("Token", RtxRenderMode.MINIMAL.value)}, True, id="declared-minimal"
        ),
        pytest.param(False, {}, False, id="undeclared"),
    ],
)
def test_ovrtx_minimal_only_startup_counts_the_newton_rtx_viewer_camera(
    monkeypatch, with_scene, viewer_settings, minimal_only
):
    """The Newton window's RTX camera renders through OVRTX; without a scene it cannot be declared before startup."""
    monkeypatch.setattr(WindowCfg, "fit_to_display", lambda self: (64, 64))
    viewer = VisualizerCfg(backend=NewtonGLBackendCfg(rtx_camera=True, rtx_render_settings=viewer_settings))
    camera = _ovrtx_camera("simple_shading_full_mdl")
    sim = SimulationCfg(physics=sim_launcher.NewtonCfg(), device="cpu", visualizer_cfgs=viewer)
    if with_scene:
        scene = InteractiveSceneCfg(num_envs=1, env_spacing=1.0)
        scene.camera = camera
        cfg = types.SimpleNamespace(sim=sim, scene=scene)
    else:
        cfg = types.SimpleNamespace(sim=sim, camera=camera)

    configs, _ = sim_launcher.validate_launch(cfg, {})

    renderers = [node for node in configs if isinstance(node, OVRTXRendererCfg)]
    assert len(renderers) == (2 if with_scene else 1)
    assert all(renderer._minimal_only is minimal_only for renderer in renderers)


@pytest.mark.kitless
def test_ovrtx_startup_decision_follows_the_revalidated_configuration():
    """Adding a real-time path tracing camera before launch clears an earlier Minimal-only decision."""
    scene = InteractiveSceneCfg(num_envs=1, env_spacing=1.0)
    scene.camera = _ovrtx_camera("simple_shading_full_mdl")
    cfg = types.SimpleNamespace(sim=SimulationCfg(physics=sim_launcher.NewtonCfg(), device="cpu"), scene=scene)
    sim_launcher.validate_launch(cfg, {"visualizer": []})
    assert scene.camera.renderer_cfg._minimal_only

    scene.extra = _ovrtx_camera("rgb", renderer=scene.camera.renderer_cfg, name="Extra")
    sim_launcher.validate_launch(cfg, {"visualizer": []})

    assert not scene.camera.renderer_cfg._minimal_only
