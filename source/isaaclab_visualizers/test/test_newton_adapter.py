# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Unit tests for Newton viewer adapter helpers."""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
from contextlib import nullcontext
from functools import partial
from types import SimpleNamespace
from unittest.mock import Mock, call

import numpy as np
import pytest
import torch
import warp as wp
from isaaclab_newton.assets import MPMObject
from isaaclab_newton.physics import NewtonCfg, NewtonManager
from isaaclab_visualizers.newton import (
    NewtonGLBackendCfg,
    NewtonGLVisualizer,
    ParticleSurfaceRenderer,
)
from isaaclab_visualizers.newton import newton_visualization_markers as newton_markers
from isaaclab_visualizers.newton import newton_visualizer as newton_visualizer_module
from isaaclab_visualizers.newton.newton_visualizer import NewtonViewerGL
from isaaclab_visualizers.newton_adapter import (
    VISUALIZER_INFINITE_PLANE_SIZE,
    expand_infinite_plane_scale,
    log_geo_with_expanded_plane_scale,
)
from newton import ModelFlags

from isaaclab.sim import SimulationContext
from isaaclab.test.utils import DeviceScope, test_devices
from isaaclab.utils import validate
from isaaclab.utils.warp import ProxyArray
from isaaclab.visualizers import PerspectiveCameraCfg, SceneCameraCfg, TrackingCameraCfg, VisualizerCfg, WindowCfg
from isaaclab.visualizers.base_visualizer import BaseVisualizer


@pytest.mark.parametrize(
    ("scale", "expected"),
    [
        (
            (0.0, 0.0, 1.0, 0.0),
            (VISUALIZER_INFINITE_PLANE_SIZE, VISUALIZER_INFINITE_PLANE_SIZE, 1.0, 0.0),
        ),
        ((-1.0, 25.0), (VISUALIZER_INFINITE_PLANE_SIZE, 25.0)),
        ((25.0, 0.0), (25.0, VISUALIZER_INFINITE_PLANE_SIZE)),
        ((100.0, 50.0, 1.0), (100.0, 50.0, 1.0)),
    ],
)
def test_expand_infinite_plane_scale(scale, expected):
    assert expand_infinite_plane_scale(scale) == expected


def test_log_geo_with_expanded_plane_scale_delegates_with_adjusted_plane_scale():
    calls = []

    def _log_geo(*args):
        calls.append(args)
        return "logged"

    assert log_geo_with_expanded_plane_scale(_log_geo, 1, "ground", 1, (0.0, 25.0), 0.0, True) == "logged"
    assert calls == [("ground", 1, (VISUALIZER_INFINITE_PLANE_SIZE, 25.0), 0.0, True, None, False)]


def test_log_geo_with_expanded_plane_scale_preserves_non_plane_scale():
    calls = []

    def _log_geo(*args):
        calls.append(args)

    log_geo_with_expanded_plane_scale(_log_geo, 1, "box", 2, (0.0, 25.0), 0.0, True, hidden=True)
    assert calls == [("box", 2, (0.0, 25.0), 0.0, True, None, True)]


def test_newton_visualizer_log_mesh_requires_initialized_viewer():
    visualizer = _make_newton_visualizer(None)
    points = wp.zeros(3, dtype=wp.vec3)
    indices = wp.zeros(3, dtype=wp.int32)

    with pytest.raises(RuntimeError, match="must be initialized"):
        visualizer.log_mesh("/surface", points, indices)


def test_particle_surface_renderer_rebuilds_a_static_surface_only_on_a_new_revision():
    """Material that does not move is extracted once per revision, with the extractor given for it."""
    model = SimpleNamespace(device=wp.get_device("cpu"), particle_radius=object(), particle_flags=object())
    backend_manager = SimpleNamespace(backend=SimpleNamespace(model=model, state_0=SimpleNamespace(particle_q=None)))
    viewer = _Viewer()
    visualizer = _make_newton_visualizer(viewer, cfg=VisualizerCfg(enable_markers=False, backend=NewtonGLBackendCfg()))
    static_surface = Mock()
    vertices, indices = wp.zeros(4, dtype=wp.vec3), wp.zeros(6, dtype=wp.int32)
    static_surface.extract.return_value.to_arrays.return_value = (vertices, indices, wp.zeros(4, dtype=wp.vec3))
    renderer = ParticleSurfaceRenderer(
        [visualizer],
        Mock(world_count=1),
        path="/sand",
        color=(0.7, 0.6, 0.4),
        opacity=1.0,
        use_cuda_graph=False,
        backend_manager=backend_manager,
        static_surface=static_surface,
    )
    positions, radii = wp.zeros(3, dtype=wp.vec3), wp.zeros(3, dtype=float)

    renderer.update_static(0, 5, positions, radii)
    renderer.update_static(0, 5, positions, radii)
    assert static_surface.extract.call_count == 1
    assert renderer.static_revision(0) == 5 and renderer.static_revision(1) is None
    visualizer.step(0.1)
    assert viewer.logged_mesh[0] == "/sand_static_0"
    assert len(viewer.logged_mesh[1]) == 4 and not viewer.logged_mesh[3]["hidden"]

    renderer.update_static(0, 6, positions, radii)
    assert static_surface.extract.call_count == 2
    # no particles hide the surface without an extraction
    renderer.update_static(0, 7, wp.zeros(0, dtype=wp.vec3), wp.zeros(0, dtype=float))
    assert static_surface.extract.call_count == 2
    visualizer.step(0.1)
    assert viewer.logged_mesh[3]["hidden"]


def test_particle_surface_renderer_stages_latest_mesh_and_hides_empty_surface(monkeypatch: pytest.MonkeyPatch):
    """A reusable extractor must stage visible and empty meshes through the viewer API."""
    model = SimpleNamespace(
        device=wp.get_device("cpu"),
        particle_radius=object(),
        particle_flags=object(),
        particle_world=object(),
    )
    state = SimpleNamespace(particle_q=object())
    backend_manager = SimpleNamespace(backend=SimpleNamespace(model=model, state_0=state))

    viewer = _Viewer()
    visualizer = _make_newton_visualizer(viewer, cfg=VisualizerCfg(enable_markers=False, backend=NewtonGLBackendCfg()))
    surface = Mock(world_count=2)
    mesh = surface.extract.return_value
    vertices = wp.zeros(4, dtype=wp.vec3)
    indices = wp.zeros(6, dtype=wp.int32)
    normals = wp.zeros(4, dtype=wp.vec3)
    mesh.to_arrays.side_effect = [(vertices, indices, normals), (None, None, None)]
    renderer = ParticleSurfaceRenderer(
        [visualizer],
        surface,
        path="/water",
        color=(0.1, 0.2, 0.8),
        opacity=0.65,
        use_cuda_graph=False,
        backend_manager=backend_manager,
    )

    assert viewer.events == []
    assert renderer.update() == 2
    assert viewer.events == []
    surface.extract.assert_called_with(
        state.particle_q,
        model.particle_radius,
        particle_flags=model.particle_flags,
        particle_world=model.particle_world,
    )
    visualizer.step(0.1)
    assert viewer.logged_mesh[0] == "/water"
    assert viewer.logged_mesh[1] is vertices
    assert viewer.logged_mesh[3]["dynamic"] and not viewer.logged_mesh[3]["hidden"]
    assert viewer.logged_mesh[3]["opacity"] == 0.65
    assert viewer.events == ["begin_frame", "log_state", "log_mesh", "end_frame"]

    assert renderer.update() == 0
    visualizer.step(0.1)
    assert viewer.logged_mesh[3]["hidden"]
    assert viewer.logged_mesh[1].shape[0] == 0
    assert viewer.logged_mesh[2].shape[0] == 0


def test_newton_visualizer_draws_one_surface_per_mpm_material(monkeypatch: pytest.MonkeyPatch):
    """The viewer builds a surface for each visible MPM material that asks for one and updates it on every frame."""
    renderers = []

    class _Renderer:
        def __init__(self, visualizers, surface, **settings):
            self.surface, self.settings, self.updates = surface, settings, 0
            renderers.append(self)

        def update(self):
            self.updates += 1

    monkeypatch.setattr("isaaclab_visualizers.newton.particle_surface.ParticleSurfaceRenderer", _Renderer)
    monkeypatch.setattr(newton_visualizer_module.newton.geometry, "ParticleSurface", lambda **settings: settings)

    def material(visual_surface, visible=True):
        asset = object.__new__(MPMObject)
        asset.cfg = SimpleNamespace(spawn=SimpleNamespace(visible=visible, visual_surface=visual_surface))
        asset._particle_mask = object()
        asset._streaming_pool = None
        return asset

    surface_cfg = SimpleNamespace(
        voxel_size=0.05,
        kernel_radius=None,
        threshold=0.25,
        anisotropic=False,
        field_smooth_iterations=0,
        mesh_smooth_iterations=1,
        max_grid_cells=1 << 20,
        color=(0.1, 0.2, 0.3),
        opacity=0.5,
        roughness=0.4,
    )
    materials = {
        "sand": material(surface_cfg),
        "sand_light": material(surface_cfg),
        "particles": material(None),
        "hidden": material(surface_cfg, visible=False),
        "cloth": object(),
    }
    viewer = _Viewer()
    viewer.show_particles = True
    provider = _SceneDataProvider(scene=SimpleNamespace(deformable_objects=materials))
    visualizer = _make_newton_visualizer(viewer, provider)
    visualizer.backend.model.world_count, visualizer.backend.model.device = 2, "cpu"

    visualizer._log_particle_surfaces()
    visualizer._log_particle_surfaces()

    assert len(renderers) == 2 and [renderer.updates for renderer in renderers] == [2, 2]
    assert renderers[0].surface["voxel_size"] == 0.05 and renderers[0].surface["world_count"] == 2
    settings = renderers[0].settings
    # every material has a mesh of its own, named after the material's unique name in the scene
    assert settings["path"] == "/Visuals/particle_surface/sand"
    assert renderers[1].settings["path"] == "/Visuals/particle_surface/sand_light"
    assert renderers[1].settings["particle_mask"] is materials["sand_light"].particle_mask
    assert settings["color"] == (0.1, 0.2, 0.3) and settings["opacity"] == 0.5 and settings["use_cuda_graph"]
    assert settings["particle_mask"] is materials["sand"].particle_mask
    assert viewer.show_particles is False

    # the surfaces are built again for a new viewer
    visualizer.close()
    assert visualizer._particle_surfaces == {}


def test_newton_visualizer_draws_the_sand_a_cached_streaming_pool_left(monkeypatch: pytest.MonkeyPatch):
    """The sand a cached pool keeps is drawn again only when a pool moved, joined to one ground sheet."""
    events = []

    class _Renderer:
        finish = None

        def __init__(self, visualizers, surface, **settings):
            self.settings, self.revision = settings, None

        def update(self):
            events.append("live")

        def static_revision(self, world):
            return self.revision

        def update_static(self, world, revision, positions, radii, finish):
            self.revision = revision
            events.append(("resting", world, revision, positions))
            finish("vertices", "indices", "normals")

    class _SandGround:
        def __init__(self, pool, visualizers, **settings):
            self.settings = settings
            events.append(("ground", settings["path"]))

        def update(self):
            events.append("sheet")

        def cut(self, world, vertices, indices, keep_inside):
            events.append(("cut", world, keep_inside))

        def blend(self, world, vertices, normals):
            events.append(("blend", world))

    monkeypatch.setattr("isaaclab_visualizers.newton.particle_surface.ParticleSurfaceRenderer", _Renderer)
    monkeypatch.setattr(newton_visualizer_module, "SandGround", _SandGround)
    monkeypatch.setattr(newton_visualizer_module.newton.geometry, "ParticleSurface", lambda **settings: settings)

    pool = SimpleNamespace(resting_revision=3, tile_radius=0.04, resting_particles=lambda world: (f"q{world}", "r"))
    asset = object.__new__(MPMObject)
    surface_cfg = SimpleNamespace(
        voxel_size=0.05,
        kernel_radius=None,
        threshold=0.25,
        anisotropic=False,
        field_smooth_iterations=0,
        mesh_smooth_iterations=0,
        max_grid_cells=None,
        color=(0.1, 0.2, 0.3),
        opacity=1.0,
        roughness=0.4,
    )
    asset.cfg = SimpleNamespace(
        spawn=SimpleNamespace(visible=True, visual_surface=surface_cfg),
        streaming=SimpleNamespace(particle_cache=object()),
    )
    asset._particle_mask = object()
    asset._streaming_pool = pool
    provider = _SceneDataProvider(scene=SimpleNamespace(deformable_objects={"sand": asset}))
    visualizer = _make_newton_visualizer(_Viewer(), provider)
    visualizer.backend.model.world_count, visualizer.backend.model.device = 2, "cpu"

    visualizer._log_particle_surfaces()
    renderer = visualizer._particle_surfaces["sand"]
    # the extractor of the sand at rest covers one world and is not captured
    assert "world_count" not in renderer.settings["static_surface"]
    assert visualizer._sand_grounds["sand"].settings["blend_width"] == pytest.approx(0.15)
    assert events == [
        ("ground", "/Visuals/particle_surface_ground/sand"),
        "sheet",
        ("resting", 0, 3, "q0"),
        ("cut", 0, False),
        ("blend", 0),
        ("resting", 1, 3, "q1"),
        ("cut", 1, False),
        ("blend", 1),
        "live",
    ]
    # the live surface keeps the part inside the pools of all worlds
    renderer.finish("vertices", "indices", "normals")
    assert events[-1] == ("cut", -1, True)

    # nothing but the live surface is rebuilt until a pool moves
    events.clear()
    visualizer._log_particle_surfaces()
    assert events == ["live"]
    pool.resting_revision = 4
    visualizer._log_particle_surfaces()
    assert events[1:3] == ["sheet", ("resting", 0, 4, "q0")] and len(visualizer._sand_grounds) == 1

    visualizer.close()
    assert visualizer._sand_grounds == {}


def test_particle_surface_renderer_reconstructs_only_the_masked_particles():
    """A particle mask clears the flags of the other particles before every extraction."""
    device = wp.get_device("cpu")
    model = SimpleNamespace(
        device=device,
        particle_radius=object(),
        particle_flags=wp.array([1, 1, 0, 1], dtype=wp.int32, device=device),
        particle_world=object(),
    )
    backend_manager = SimpleNamespace(
        backend=SimpleNamespace(model=model, state_0=SimpleNamespace(particle_q=object()))
    )
    visualizer = _make_newton_visualizer(
        _Viewer(), cfg=VisualizerCfg(enable_markers=False, backend=NewtonGLBackendCfg())
    )
    surface = Mock(world_count=1)
    surface.extract.return_value.to_arrays.return_value = (None, None, None)
    renderer = ParticleSurfaceRenderer(
        [visualizer],
        surface,
        path="/sand",
        color=(0.5, 0.5, 0.5),
        opacity=1.0,
        use_cuda_graph=False,
        backend_manager=backend_manager,
        particle_mask=wp.array([True, False, True, True], dtype=wp.bool, device=device),
    )

    renderer.update()
    np.testing.assert_array_equal(surface.extract.call_args.kwargs["particle_flags"].numpy(), [1, 0, 0, 1])
    # the model's flags are read again on every update
    model.particle_flags.assign([0, 1, 1, 1])
    renderer.update()
    np.testing.assert_array_equal(surface.extract.call_args.kwargs["particle_flags"].numpy(), [0, 0, 1, 1])


class _MarkerRegistry:
    def __init__(self) -> None:
        self.groups: dict[str, object] = {}

    def set_group(self, group_id: str, marker) -> None:
        self.groups[group_id] = marker

    def remove_group(self, group_id: str) -> None:
        self.groups.pop(group_id)

    def get_groups(self) -> dict[str, object]:
        return self.groups


class _FakeSimulationContext:
    current: object | None = None

    @classmethod
    def instance(cls):
        return cls.current


@pytest.fixture
def marker_registry(monkeypatch: pytest.MonkeyPatch):
    """Marker registry that ``NewtonVisualizationMarkers`` finds through a fake simulation context."""
    registry = _MarkerRegistry()
    monkeypatch.setattr(newton_markers.sim_utils, "SimulationContext", _FakeSimulationContext)
    _FakeSimulationContext.current = SimpleNamespace(vis_marker_registry=registry)
    yield registry
    _FakeSimulationContext.current = None


def test_newton_marker_registry_lifecycle(marker_registry: _MarkerRegistry):
    """Construction caches the registry; close survives context teardown and is idempotent."""
    marker = newton_markers.NewtonVisualizationMarkers(
        newton_markers.VisualizationMarkersCfg(prim_path="/Visuals/test", markers={}), visible=False
    )
    assert marker_registry.groups == {marker.group_id: marker}

    # the context is torn down before markers close during interpreter shutdown
    _FakeSimulationContext.current = None

    marker.close()
    marker.close()

    assert marker._registry is None
    assert marker_registry.groups == {}


def test_importing_newton_visualizer_lets_pyglet_resolve_a_screen_without_monitors():
    """On a monitor-free X server, importing the module must still let pyglet resolve a default screen."""
    pytest.importorskip("pyglet.display.xlib")
    code = textwrap.dedent(
        """
        from types import SimpleNamespace

        from pyglet.display import xlib

        xlib._have_xrandr = True
        import isaaclab_visualizers.newton.newton_visualizer  # noqa: F401

        screen = object.__new__(xlib.XlibScreen)
        display = SimpleNamespace(get_screens=lambda: [screen], _screens=[screen])
        assert xlib.XlibDisplay.get_default_screen(display) is screen
        """
    )
    # a fresh interpreter: the workaround runs at import, and only when DISPLAY is set
    result = subprocess.run(
        [sys.executable, "-c", code],
        env={**os.environ, "DISPLAY": ":99"},
        capture_output=True,
        text=True,
        timeout=300,
    )

    assert result.returncode == 0, result.stderr[-2000:]


def test_newton_visualizer_set_camera_view_before_and_after_viewer_creation():
    """Camera updates change configuration before launch and the active viewer afterward."""

    from newton._src.viewer.camera import Camera

    visualizer = NewtonGLVisualizer(VisualizerCfg(backend=NewtonGLBackendCfg()))
    visualizer.set_camera_view((1, 2, 3), (0, 0, 1))
    assert visualizer.cfg.eye == (1.0, 2.0, 3.0)
    assert visualizer.cfg.lookat == (0.0, 0.0, 1.0)

    viewer = object.__new__(NewtonViewerGL)
    viewer.camera = Camera(width=64, height=64, up_axis="Z")
    viewer._camera_revision = 0
    visualizer._viewer = viewer
    visualizer.set_camera_view((2, 3, 4), (1, 1, 2))
    assert (viewer.camera.pos.x, viewer.camera.pos.y, viewer.camera.pos.z) == (2.0, 3.0, 4.0)
    expected = np.array([-1.0, -2.0, -2.0]) / 3.0
    np.testing.assert_allclose(viewer.camera.get_front(), expected, atol=1e-6)
    assert visualizer.cfg.eye == (2.0, 3.0, 4.0)
    assert visualizer.cfg.lookat == (1.0, 1.0, 2.0)


def test_visualizers_borrow_scene_camera_outputs(monkeypatch):
    """Resolved sources preserve selection and sensor ownership without visualizer scene discovery."""
    monkeypatch.setattr(SimulationContext, "instance", Mock(side_effect=AssertionError("No global scene lookup")))
    pixels = torch.arange(4, dtype=torch.uint8).reshape(4, 1, 1, 1).expand(4, 2, 3, 3).clone()
    camera = SimpleNamespace(
        _view=None,
        num_instances=4,
        cfg=SimpleNamespace(prim_path="/Scenes/world_[^/]+/Camera", data_types=["rgba"]),
        data=SimpleNamespace(
            output={
                "rgba": ProxyArray(wp.from_torch(torch.cat((pixels, torch.full_like(pixels[..., :1], 255)), dim=-1)))
            }
        ),
        close=Mock(),
        update=Mock(),
    )
    provider = SimpleNamespace(
        num_envs=4, get_camera_sensors=Mock(side_effect=AssertionError("Sources must already be bound"))
    )
    sim = object.__new__(SimulationContext)
    sim._scene_data_provider, sim._backend_registry, sim._physics_step_count = provider, [], 0
    sim.backend_manager = NewtonManager(NewtonCfg())
    viewers = []
    for ids in ([0, 2], [1, 3]):
        cfg = VisualizerCfg(
            streaming_envs=ids,
            cameras=[SceneCameraCfg(prim_path="{ENV_REGEX_NS}/Camera")],
            backend=NewtonGLBackendCfg(),
        )
        visualizer = cfg.backend.class_type(cfg)
        BaseVisualizer.initialize(visualizer, sim, cameras=[camera])
        assert not hasattr(visualizer, "_clone_plan")
        assert not hasattr(visualizer, "_resolve_camera_pose_from_usd_path")
        assert not hasattr(visualizer, "_streaming_params")
        assert not hasattr(visualizer, "_resolved_visible_env_ids")
        assert not hasattr(visualizer, "_resolve_initial_camera_pose")
        assert visualizer.current_image_view.camera is camera
        assert visualizer.physics_backend == "newton"
        image = visualizer.render_tiled_rgb_array()
        np.testing.assert_array_equal(np.unique(image), ids)
        assert visualizer.render_tiled_rgb_array() is image
        viewers.append(visualizer)

    # A new step or reset refreshes the composite, not the sensor's lifetime.
    frame = viewers[0].render_tiled_rgba_array()
    camera.data.output["rgba"].torch[..., :3].add_(10)
    sim._physics_step_count += 1
    np.testing.assert_array_equal(np.unique(viewers[0].render_tiled_rgb_array()), [10, 12])
    assert viewers[0].render_tiled_rgba_array() is frame
    viewers[1].reset(soft=True)
    np.testing.assert_array_equal(np.unique(viewers[1].render_tiled_rgb_array()), [11, 13])
    np.testing.assert_array_equal(np.unique(image), [1, 3])  # The earlier CPU frame is independently owned.
    camera.update.assert_not_called()
    camera.close.assert_not_called()
    SimulationContext.instance.assert_not_called()


@pytest.mark.parametrize("components", [3, 4], ids=["gl-rgb", "rtx-rgba"])
def test_newton_visualizer_render_rgb_array_returns_viewer_frame(monkeypatch, components):
    frame = wp.full((4, 6, components), 128, dtype=wp.uint8, device="cpu")
    viewer = _Viewer()
    viewer.get_frame = lambda output: frame
    visualizer = _make_newton_visualizer(viewer)

    monkeypatch.setattr(
        "isaaclab.visualizers.image_view.compose_image",
        Mock(side_effect=AssertionError("Perspective frames need no image composition")),
    )
    pixels = visualizer.render_rgb_array()
    np.testing.assert_array_equal(pixels, frame.numpy()[..., :3])
    assert visualizer.current_image_view.frame.data is frame
    assert visualizer.render_rgb_array() is visualizer.render_rgb_array()
    frame.zero_()
    np.testing.assert_array_equal(pixels, np.full((4, 6, 3), 128, dtype=np.uint8))


def test_newton_visualizer_render_rgb_array_requires_initialized_viewer():
    visualizer = NewtonGLVisualizer(VisualizerCfg(backend=NewtonGLBackendCfg()))

    with pytest.raises(RuntimeError, match="must be initialized"):
        visualizer.render_rgb_array()


def test_newton_viewer_camera_speed_boost_when_shift_held(monkeypatch):
    viewer = NewtonViewerGL.__new__(NewtonViewerGL)
    viewer._camera_speed = 4.0

    monkeypatch.setattr(NewtonViewerGL, "is_key_down", lambda self, key: True)
    assert viewer.camera_speed == pytest.approx(8.0)

    monkeypatch.setattr(NewtonViewerGL, "is_key_down", lambda self, key: False)
    assert viewer.camera_speed == pytest.approx(4.0)


def test_newton_viewer_camera_speed_setter_validates(monkeypatch):
    viewer = NewtonViewerGL.__new__(NewtonViewerGL)
    monkeypatch.setattr(NewtonViewerGL, "is_key_down", lambda self, key: False)

    viewer.camera_speed = 6.0
    assert viewer._camera_speed == pytest.approx(6.0)

    with pytest.raises(ValueError, match="camera_speed must be finite and nonnegative"):
        viewer.camera_speed = -1.0


def test_newton_viewer_camera_keys_ignore_mouse_capture(monkeypatch):
    """Mouse capture permits camera movement; text entry blocks it."""
    from newton._src.viewer.camera import Camera
    from newton._src.viewer.gui.viewer_gui import ViewerGui
    from newton.viewer import ViewerGL
    from pyglet.window import key

    # Keep the window controls in one subclass, without the retired shared-UI mixin.
    assert NewtonViewerGL.__bases__ == (ViewerGL,)
    viewer = NewtonViewerGL.__new__(NewtonViewerGL)
    viewer.camera = Camera(width=64, height=64, up_axis="Z")
    viewer._camera_speed = 1.0
    viewer._paused = False
    viewer._rendering_paused = False
    viewer.renderer = SimpleNamespace(is_key_down=lambda symbol: symbol == key.W)

    gui = ViewerGui.__new__(ViewerGui)
    gui.ui = SimpleNamespace(
        is_available=True,
        is_capturing=lambda: True,
        imgui=SimpleNamespace(
            get_current_context=lambda: object(),
            is_popup_open=lambda *_: False,
            PopupFlags_=SimpleNamespace(any_popup=1),
            internal=SimpleNamespace(get_active_id=lambda: 0),
        ),
        io=SimpleNamespace(
            want_capture_mouse=True, want_capture_keyboard=False, want_text_input=False, key_ctrl=False, key_super=False
        ),
    )
    gui._viewer = viewer
    gui._ui_callbacks = {"side": []}
    gui._cam_vel = np.zeros(3, dtype=np.float32)
    gui._cam_damp_tau = 0.01
    gui._loading_splash_active = False
    fake_implot = SimpleNamespace(create_context=lambda: object(), set_imgui_context=lambda context: None)
    monkeypatch.setitem(sys.modules, "imgui_bundle", SimpleNamespace(implot=fake_implot))
    viewer.gui = gui
    monkeypatch.setattr(ViewerGL, "__init__", lambda self, *args, **kwargs: None)

    start = np.asarray(viewer.camera.pos)
    NewtonViewerGL.__init__(viewer, window_cfg=WindowCfg())
    viewer._update_camera(1.0)
    moved = np.asarray(viewer.camera.pos)
    assert not np.array_equal(moved, start)

    gui.ui.io.want_capture_keyboard = True
    gui.ui.io.want_text_input = True
    viewer._update_camera(1.0)
    np.testing.assert_array_equal(viewer.camera.pos, moved)


class _FakeTrainingControlsImgui:
    """Minimal imgui double that drives ``_render_training_controls`` by label."""

    def __init__(self, clicked_label: str | None = None):
        self._clicked_label = clicked_label

    def button(self, label):
        return label == self._clicked_label

    def text(self, _text):
        pass

    def slider_float(self, _label, value, _min_value, _max_value, _format):
        return False, value

    class HoveredFlags_:
        allow_when_disabled = 1

    def is_item_hovered(self, *_flags):
        return False

    def set_tooltip(self, _text):
        pass


def test_newton_gl_viewer_rendering_pause_state_stays_in_sync_with_space_key():
    """Space toggles ``_paused`` directly (Newton's own key handler); the "Pause Rendering"
    button and ``is_rendering_paused()`` must reflect that instead of a separately tracked flag,
    or the UI desyncs from the actual paused state that gates rendering.
    """
    viewer = NewtonViewerGL.__new__(NewtonViewerGL)
    viewer._paused = False
    viewer._paused_training = False
    viewer._reset_requested = False
    viewer.window_cfg = WindowCfg()

    assert viewer.is_rendering_paused() is False

    # Simulate Newton's own Space key handler (newton/_src/viewer/viewer_gui.py), which
    # toggles ``_paused`` directly and bypasses the Isaac Lab "Pause Rendering" button.
    viewer._paused = not viewer._paused

    assert viewer.is_rendering_paused() is True
    viewer._render_training_controls(_FakeTrainingControlsImgui())  # must not raise: no click

    # The button must read the post-Space state and toggle it back correctly.
    resume_click = _FakeTrainingControlsImgui(clicked_label="Resume Rendering")
    viewer._render_training_controls(resume_click)
    assert viewer.is_rendering_paused() is False


def test_newton_gl_viewer_skips_picking_only_while_a_fullscreen_image_is_shown(monkeypatch):
    """Clicks on a fullscreen sensor image, which Newton dispatches during ``end_frame()``, must not
    pick in the hidden perspective scene, and picking must resume once a frame shows the scene again.
    """
    from newton.viewer import ViewerGL

    viewer = NewtonViewerGL.__new__(NewtonViewerGL)
    viewer._close_requested = False
    viewer._fullscreen_image_active = False  # Set by NewtonViewerGL.__init__, which __new__ skips.
    picks = []
    monkeypatch.setattr(ViewerGL, "log_image", lambda self, name, image, *, fullscreen=False: None)
    monkeypatch.setattr(ViewerGL, "on_mouse_press", lambda self, *args: picks.append(args))
    # Newton dispatches window input from inside end_frame(), after the frame's images were logged.
    monkeypatch.setattr(ViewerGL, "end_frame", lambda self: self.on_mouse_press(1, 2, 4, 0))

    viewer.log_image("Streaming View", np.zeros((2, 2, 3), dtype=np.uint8), fullscreen=True)
    viewer.end_frame()
    assert picks == []

    viewer.end_frame()
    assert picks == [(1, 2, 4, 0)]

    viewer.picking_enabled = False
    viewer.image_matches_camera = True  # The image comes from the picking camera, e.g. the OVRTX viewer camera.
    viewer.log_image("Streaming View", np.zeros((2, 2, 3), dtype=np.uint8), fullscreen=True)
    viewer.end_frame()
    assert picks == [(1, 2, 4, 0)] * 2


def test_newton_viewer_particle_color_override(monkeypatch):
    from newton.viewer import ViewerGL

    viewer = NewtonViewerGL.__new__(NewtonViewerGL)
    viewer.device = "cpu"
    viewer.objects = {}
    viewer.particle_color = (0.1, 0.2, 0.3)
    viewer._particle_color_buffer = None
    viewer._particle_color_buffer_value = None
    points = wp.zeros(4, dtype=wp.vec3, device="cpu")
    calls = []
    monkeypatch.setattr(ViewerGL, "log_points", lambda self, *args: calls.append(args))

    viewer.log_points("/model/particles", points)
    name, _, _, colors, hidden = calls[-1]
    assert name == "/model/particles" and hidden is False
    assert colors.shape == (4,)
    np.testing.assert_allclose(colors.numpy(), np.tile([0.1, 0.2, 0.3], (4, 1)), rtol=1.0e-6)

    # Newton retains uploaded colors until the batch grows or the color changes.
    viewer.objects[name] = SimpleNamespace(num_instances=4)
    viewer.log_points(name, points)
    assert calls[-1][3] is None
    points = wp.zeros(6, dtype=wp.vec3, device="cpu")
    viewer.log_points(name, points)
    np.testing.assert_allclose(calls[-1][3].numpy(), np.tile([0.1, 0.2, 0.3], (6, 1)), rtol=1.0e-6)
    viewer.objects[name].num_instances = 6
    viewer.particle_color = (0.3, 0.2, 0.1)
    viewer.log_points(name, points)
    np.testing.assert_allclose(calls[-1][3].numpy(), np.tile([0.3, 0.2, 0.1], (6, 1)), rtol=1.0e-6)

    custom_colors = wp.zeros(6, dtype=wp.vec3, device="cpu")
    viewer.log_points("/user/custom_points", points, colors=custom_colors)
    assert calls[-1][3] is custom_colors


@pytest.mark.parametrize("show_particles", [True, False])
def test_newton_viewer_fast_paths_all_active_mpm_particles(monkeypatch, show_particles):
    import newton as nt

    viewer = NewtonViewerGL.__new__(NewtonViewerGL)
    viewer._mpm_particle_flags_cache_key = None
    viewer._mpm_particles_all_active = False
    viewer.model_changed = False
    viewer.particle_color = None
    viewer.show_particles = NewtonGLBackendCfg().show_particles if show_particles else False
    viewer.model = SimpleNamespace(
        mpm=object(),
        particle_count=3,
        particle_radius=0.01,
        particle_flags=wp.array(
            [int(nt.ParticleFlags.ACTIVE)] * 3,
            dtype=wp.int32,
            device="cpu",
        ),
    )
    state = SimpleNamespace(particle_q=wp.zeros(3, dtype=wp.vec3, device="cpu"))
    log_points_calls = []

    def log_points(self, name, points, radii=None, colors=None, hidden=False):
        log_points_calls.append((name, points, hidden))

    monkeypatch.setattr(viewer, "_qualify", lambda name: name)
    monkeypatch.setattr(NewtonViewerGL, "log_points", log_points)
    viewer._log_particles(state)

    assert len(log_points_calls) == 1
    name, points, hidden = log_points_calls[0]
    assert name == "/model/particles"
    assert points is (state.particle_q if show_particles else None)
    assert hidden is not show_particles


def test_newton_viewer_inactive_mpm_particles_use_newton_filter(monkeypatch):
    import newton as nt
    from newton.viewer import ViewerGL

    viewer = NewtonViewerGL.__new__(NewtonViewerGL)
    viewer.show_particles = NewtonGLBackendCfg().show_particles
    viewer._mpm_particle_flags_cache_key = None
    viewer._mpm_particles_all_active = False
    viewer.model = SimpleNamespace(
        mpm=object(),
        particle_count=2,
        particle_flags=wp.array([int(nt.ParticleFlags.ACTIVE), 0], dtype=wp.int32, device="cpu"),
    )
    state = object()
    fallback_calls = []

    monkeypatch.setattr(ViewerGL, "_log_particles", lambda self, state: fallback_calls.append(state))

    viewer._log_particles(state)

    assert fallback_calls == [state]


class _Viewer:
    def __init__(self):
        self.device = "cpu"
        self.show_contacts = False
        self.show_lidar_hits = False
        self.paused = False
        self.logged_state = None
        self.logged_contacts = None
        self.logged_arrows = None
        self.logged_mesh = None
        self.events = []
        self.closed = False
        self.camera = SimpleNamespace(get_view_matrix=lambda: np.eye(4, dtype=np.float32).ravel())
        self.picking = None
        self.renderer = SimpleNamespace(window=SimpleNamespace(get_framebuffer_size=lambda: (640, 480)))

    def is_paused(self):
        return self.paused

    def is_running(self):
        return True

    def begin_frame(self, _time):
        self.events.append("begin_frame")

    def log_state(self, state):
        self.events.append("log_state")
        self.logged_state = state

    def log_image(self, name, image, *, fullscreen=False):
        self.events.append("log_image")
        self.logged_image = (name, image, fullscreen)

    def log_mesh(self, name, points, indices, **kwargs):
        self.events.append("log_mesh")
        self.logged_mesh = (name, points, indices, kwargs)

    def log_contacts(self, contacts, state):
        self.logged_contacts = (contacts, state)

    def log_arrows(self, name, starts, ends, colors):
        self.logged_arrows = (name, starts, ends, colors)

    def end_frame(self):
        self.events.append("end_frame")

    def close(self):
        # Mirrors ViewerBase.close(), which every real viewer inherits.
        self.closed = True

    def get_frame(self, output=None):
        return wp.zeros((4, 6, 3), dtype=wp.uint8, device="cpu")


class _Proxy:
    def __init__(self, tensor):
        self.torch = tensor


class _ContactSensorData:
    def __init__(self, net_normal_forces_w, pos_w):
        self.net_normal_forces_w = _Proxy(net_normal_forces_w)
        self.pos_w = _Proxy(pos_w)
        self.contact_pos_w = None
        self.normal_force_matrix_w = None


class _ContactSensor:
    def __init__(self, net_normal_forces_w, pos_w, force_threshold=1.0):
        self.cfg = SimpleNamespace(force_threshold=force_threshold)
        self.data = _ContactSensorData(net_normal_forces_w, pos_w)


class _SceneDataProvider:
    def __init__(self, contact_sensors=None, scene=None):
        self._contact_sensors = contact_sensors or {}
        self._scene = scene

    def get_contact_sensors(self):
        return self._contact_sensors

    def get_interactive_scene(self):
        return self._scene

    def create_mapping(self, paths):
        return None

    def get_transforms(self, output, **kwargs):
        output.transforms = self.poses
        return True


def _make_newton_visualizer(viewer, scene_data_provider=None, state=None, *, cfg=None):
    cfg = cfg or VisualizerCfg(enable_markers=False, backend=NewtonGLBackendCfg())
    visualizer = cfg.backend.class_type(cfg)
    visualizer._is_initialized = True
    visualizer._is_closed = False
    visualizer._sim_time = 0.0
    visualizer.cfg.window.fps = 1e9
    visualizer._runtime_headless = False
    visualizer._viewer = viewer
    state = state or SimpleNamespace(body_q=wp.empty(1, dtype=wp.transform, device="cpu"))
    visualizer.backend = SimpleNamespace(
        model=SimpleNamespace(num_envs=1, body_count=len(state.body_q)),
        state_0=state,
        geometry_offsets={},
        contacts=None,
        geometry_change_version=0,
    )
    visualizer._geometry_change_version = 0
    provider = scene_data_provider or _SceneDataProvider()
    provider.poses = state.body_q
    visualizer._transform_mapping = None
    visualizer._live_plot_sources = []
    visualizer._sim = SimpleNamespace(
        get_scene_data_provider=lambda: provider,
        get_physics_step_count=lambda: visualizer._sim_time,
        is_rendering=True,
        render_generation=0,
        backend_manager=NewtonManager(NewtonCfg()),
    )
    from isaaclab.visualizers import ImageView, ImageViewCfg

    view = ImageView(ImageViewCfg(source=PerspectiveCameraCfg()))
    view.render = partial(visualizer._capture_view, view)
    visualizer.current_image_view, visualizer._image_views = view, [view]
    if viewer is not None and isinstance(visualizer, NewtonGLVisualizer):
        visualizer._viewer_picking_binding.bind(viewer)
    return visualizer


def test_newton_visualizer_forwards_and_neutralizes_picking():
    viewer = _Viewer()
    viewer.picking_enabled = True
    viewer.picking = SimpleNamespace(release=Mock())
    viewer.apply_forces = Mock()
    visualizer = _make_newton_visualizer(viewer)
    visualizer._picking_enabled = True
    callback = visualizer._viewer_picking_binding.apply

    state = object()
    callback(state)
    viewer.apply_forces.assert_called_once_with(state)

    view = visualizer.current_image_view
    visualizer.close()

    assert view.render is None
    with pytest.raises(RuntimeError, match="Bind a perspective"):
        view.read(1)

    assert viewer.picking_enabled is False
    viewer.picking.release.assert_called_once_with()
    assert visualizer._viewer is None
    assert visualizer._viewer_picking_binding._viewer is None
    assert visualizer._viewer_picking_binding._retained_picking is viewer.picking

    callback(object())
    assert visualizer._viewer_picking_binding._retained_picking is None


@pytest.mark.parametrize("picking", [False, True])
def test_newton_visualizer_hard_reset_rebinds_viewer_model(monkeypatch, picking):
    from isaaclab_newton.physics import NewtonBackendCfg

    new_model = SimpleNamespace(body_label=["/Object"])
    new_state = object()
    backend = SimpleNamespace(model=new_model, state_0=new_state, geometry_change_version=3)
    sim = SimpleNamespace(get_or_create_backend=Mock(return_value=backend), backend_manager=Mock())
    monkeypatch.setattr(SimulationContext, "instance", Mock(side_effect=AssertionError("No global resource lookup")))

    viewer = _Viewer()
    viewer.picking_enabled = False
    viewer.set_model = Mock()
    viewer.renderer = SimpleNamespace()
    viewer.register_ui_callback = Mock()
    viewer._render_training_controls = Mock()
    viewer.set_visible_worlds = Mock()
    viewer.set_world_offsets = Mock()
    visualizer = _make_newton_visualizer(viewer)
    sim.get_scene_data_provider = visualizer._sim.get_scene_data_provider
    visualizer._sim = sim
    cfg = visualizer.newton_cfg = NewtonBackendCfg(physics_cfg=object(), device="cpu")
    visualizer._env_ids = visualizer._cfg_visible_env_ids = [1, 3]
    visualizer._visible_env_count = None
    visualizer._picking_enabled = picking
    visualizer.cfg.backend.world_spacing = (2.0, 0.0, 0.0)
    visualizer.cfg.backend.show_contacts = True

    visualizer.reset(soft=False)
    visualizer.reset(soft=False)

    assert visualizer.backend is backend
    sim.get_or_create_backend.assert_called_with(cfg)
    viewer.set_model.assert_called_once_with(new_model)
    assert visualizer._geometry_change_version == 3
    assert viewer._view_controls == visualizer._draw_streaming_view_controls
    assert viewer.register_ui_callback.call_args_list == [
        call(viewer._render_training_controls, position="side"),
    ]
    viewer.set_visible_worlds.assert_called_once_with([1, 3])
    viewer.set_world_offsets.assert_called_once_with((2.0, 0.0, 0.0))
    assert viewer.show_contacts is True
    assert viewer.picking_enabled is picking
    if picking:
        assert viewer.wind is None
        # The new backend's step must apply picking forces again.
        sim.backend_manager.register_state_force_callback.assert_called_once_with(
            visualizer._viewer_picking_binding.apply
        )
    else:
        sim.backend_manager.register_state_force_callback.assert_not_called()
    assert visualizer._viewer_picking_binding._viewer is viewer


def test_newton_visualizer_notifies_native_viewer_once_per_geometry_change():
    viewer = _Viewer()
    viewer.notify_model_changed = lambda flags: viewer.events.append(("notify", flags))
    visualizer = _make_newton_visualizer(viewer)
    visualizer.backend.geometry_change_version = 1

    visualizer.step(0.1)
    visualizer.step(0.1)

    assert viewer.events.count(("notify", ModelFlags.SHAPE_TYPE_AND_SOURCE)) == 1
    assert viewer.events.index(("notify", ModelFlags.SHAPE_TYPE_AND_SOURCE)) < viewer.events.index("log_state")


def test_newton_visualizer_logs_native_contacts_when_available(monkeypatch):
    state = SimpleNamespace(body_q=wp.empty(1, dtype=wp.transform, device="cpu"))
    contacts = object()
    viewer = _Viewer()
    visualizer = _make_newton_visualizer(viewer, state=state)
    visualizer.backend.contacts = contacts

    visualizer.step(0.1)

    assert viewer.logged_state is state
    assert viewer.logged_contacts == (contacts, state)


def test_newton_visualizer_logs_staged_mesh_inside_frame(monkeypatch):
    from isaaclab_tasks.contrib.rizon_sharpa_coffee.rendering import CoffeeGLVisualizer

    state = SimpleNamespace(body_q=wp.empty(1, dtype=wp.transform, device="cpu"))
    viewer = _Viewer()
    visualizer = _make_newton_visualizer(
        viewer,
        state=state,
        cfg=VisualizerCfg(enable_markers=False, backend=NewtonGLBackendCfg(class_type=CoffeeGLVisualizer)),
    )
    visualizer.rendering = SimpleNamespace(draw=lambda viewer: viewer.events.append("coffee"))
    points = wp.zeros(3, dtype=wp.vec3)
    indices = wp.zeros(3, dtype=wp.int32)

    normals = wp.zeros(3, dtype=wp.vec3)

    # Two submissions for one mesh publish only the latest data, inside the next frame.
    visualizer.log_mesh("/surface", wp.ones(6, dtype=wp.vec3), indices, dynamic=True)
    visualizer.log_mesh(
        "/surface",
        points,
        indices,
        normals=normals,
        color=(0.1, 0.2, 0.3),
        roughness=0.2,
        dynamic=True,
        opacity=0.35,
    )
    assert viewer.events == []
    visualizer.step(0.1)

    assert viewer.events == ["begin_frame", "coffee", "log_state", "log_mesh", "end_frame"]
    assert viewer.logged_mesh == (
        "/surface",
        points,
        indices,
        {
            "normals": normals,
            "uvs": None,
            "texture": None,
            "hidden": False,
            "backface_culling": True,
            "color": (0.1, 0.2, 0.3),
            "roughness": 0.2,
            "metallic": None,
            "dynamic": True,
            "opacity": 0.35,
        },
    )
    assert visualizer._pending_mesh_submissions == {}
    assert "_MeshSubmission" not in vars(newton_visualizer_module)


def test_newton_visualizer_logs_staged_mesh_for_bodyless_state(monkeypatch):
    state = SimpleNamespace(body_q=wp.empty(0, dtype=wp.transform, device="cpu"))
    viewer = _Viewer()
    visualizer = _make_newton_visualizer(viewer, state=state)
    points = wp.zeros(3, dtype=wp.vec3)
    indices = wp.zeros(3, dtype=wp.int32)

    visualizer.log_mesh("/surface", points, indices, dynamic=True)
    visualizer.step(0.1)

    assert viewer.events == ["begin_frame", "log_mesh", "end_frame"]
    assert viewer.logged_state is None


def test_newton_gl_visualizer_logs_staged_mesh_while_paused(monkeypatch):
    viewer = _Viewer()
    viewer.paused = True
    visualizer = _make_newton_visualizer(viewer)
    points = wp.zeros(3, dtype=wp.vec3)
    indices = wp.zeros(3, dtype=wp.int32)

    visualizer.log_mesh("/surface", points, indices, dynamic=True)
    visualizer.step(0.1)

    assert viewer.events == ["begin_frame", "log_mesh", "end_frame"]
    assert viewer.logged_state is None


def test_newton_scene_camera_view_refreshes_when_rendering_without_physics_step():
    """A render-only loop, which never advances the physics step, still shows the scene camera's new pixels."""
    viewer = _Viewer()
    cameras = [SceneCameraCfg(prim_path="/Camera"), PerspectiveCameraCfg()]
    visualizer = _make_newton_visualizer(
        viewer, cfg=VisualizerCfg(cameras=cameras, enable_markers=False, backend=NewtonGLBackendCfg())
    )
    pixels = wp.zeros((1, 4, 6, 3), dtype=wp.uint8, device="cpu")
    view = visualizer.current_image_view
    view.cfg.source = "/Camera"
    view.camera = Mock(
        cfg=SimpleNamespace(height=4, data_types=["rgb"]),
        _data=SimpleNamespace(intrinsic_matrices=SimpleNamespace(torch=torch.eye(3)[None])),
        data=SimpleNamespace(output={"rgb": SimpleNamespace(warp=pixels)}),
    )
    visualizer._select_camera(0)

    visualizer._render_frame()
    pixels.fill_(200)  # the camera rendered again; the physics step count did not move
    visualizer._sim.render_generation += 1
    visualizer._render_frame()
    assert viewer.logged_image[1].numpy()[0, 0, 0] == 200


def test_newton_rtx_viewer_camera_renders_unless_the_scene_captured_it(monkeypatch):
    """The window renders its own viewer camera each frame, except after a scene capture or while paused."""
    visualizer = _make_newton_visualizer(_Viewer())
    monkeypatch.setattr(type(visualizer), "rtx_rendering", property(lambda self: True))
    monkeypatch.setattr(visualizer, "is_training_paused", lambda: False)
    camera = visualizer.current_image_view.camera = Mock(_capture_count=3)
    visualizer._presented_capture_count = 3

    visualizer._refresh_live_rtx_view()  # nothing captured it since the last presented frame
    camera._invalidate_buffers.assert_called_once()

    camera._invalidate_buffers.reset_mock()
    camera._capture_count = 4  # an eager scene update already rendered it
    visualizer._refresh_live_rtx_view()
    camera._invalidate_buffers.assert_not_called()

    monkeypatch.setattr(visualizer, "is_training_paused", lambda: True)
    visualizer._presented_capture_count = 4
    visualizer._refresh_live_rtx_view()
    camera._invalidate_buffers.assert_not_called()


def test_newton_scene_camera_replaces_perspective_rendering(monkeypatch):
    """Image mode bypasses scene uploads, preserves pause, and can return to perspective."""
    viewer = _Viewer()
    cameras = [SceneCameraCfg(prim_path="/Camera"), PerspectiveCameraCfg()]
    visualizer = _make_newton_visualizer(
        viewer, cfg=VisualizerCfg(cameras=cameras, enable_markers=False, backend=NewtonGLBackendCfg())
    )
    image = wp.full((4, 6, 4), 127, dtype=wp.uint8, device="cpu")
    visualizer.current_image_view.cfg.source = "/Camera"
    visualizer.current_image_view.camera = Mock(
        cfg=SimpleNamespace(height=4),
        _data=SimpleNamespace(intrinsic_matrices=SimpleNamespace(torch=torch.eye(3)[None])),
    )
    visualizer._select_camera(0)
    visualizer.current_image_view.frame.data = image
    visualizer.current_image_view.frame.timestamp = 0.0
    visualizer.current_image_view.read = Mock(return_value=image)
    provider = visualizer._sim.get_scene_data_provider()
    provider.get_transforms = Mock(wraps=provider.get_transforms)
    markers = Mock()
    visualizer.backend.contacts = contacts = object()
    monkeypatch.setattr(newton_visualizer_module, "render_newton_visualization_markers", markers)

    visualizer.step(0.1)
    viewer.paused = True
    visualizer.step(0.1)
    assert viewer.events == ["begin_frame", "log_image", "end_frame"] * 2
    name, displayed, fullscreen = viewer.logged_image
    assert name == "Streaming View" and displayed is image and fullscreen
    visualizer.current_image_view.read.assert_called_once()
    provider.get_transforms.assert_not_called()
    assert viewer.logged_contacts is None
    markers.assert_not_called()

    viewer.paused = False
    visualizer.current_image_view.camera = None
    visualizer.step(0.1)
    assert viewer.events[-3:] == ["begin_frame", "log_state", "end_frame"]
    provider.get_transforms.assert_called_once()
    assert viewer.logged_contacts[0] is contacts


@pytest.mark.rendering
@pytest.mark.parametrize("device", test_devices(DeviceScope.DEFAULT_CUDA))
def test_newton_scene_camera_controls_apply_uniformly_to_active_copies(monkeypatch, device):
    """Only compatible cameras are offered; selection is lazy and navigation follows live parent poses."""
    import gymnasium as gym
    from isaaclab_newton.renderers import NewtonWarpRendererCfg

    from isaaclab.app import launch_simulation
    from isaaclab.sensors import CameraCfg
    from isaaclab.sim import PinholeCameraCfg

    import isaaclab_tasks  # noqa: F401
    from isaaclab_tasks.utils import resolve_task_config

    cfg, _ = resolve_task_config("Isaac-Cartpole", "", overrides=("physics=newton_mjwarp",))
    cfg.scene.num_envs = 2
    cfg.seed = 0
    cfg.scene.depth_camera = CameraCfg(
        prim_path="{ENV_REGEX_NS}/Robot/cart/DepthCamera",
        width=64,
        height=48,
        data_types=["depth"],
        renderer_cfg=NewtonWarpRendererCfg(),
        spawn=PinholeCameraCfg(focal_length=24.0),
        offset=CameraCfg.OffsetCfg(pos=(-5.0, 0.0, 0.0), convention="world"),
    )
    cfg.scene.color_camera = cfg.scene.depth_camera.copy()
    cfg.scene.color_camera.prim_path = "{ENV_REGEX_NS}/Robot/cart/ColorCamera"
    cfg.scene.color_camera.data_types = ["rgba"]
    cfg.scene.back_camera = cfg.scene.color_camera.copy()
    cfg.scene.back_camera.prim_path = "{ENV_REGEX_NS}/Robot/cart/BackCamera"
    cfg.sim.visualizer_cfgs = [
        VisualizerCfg(
            headless=True,
            window=WindowCfg(size=(128, 128)),
            streaming_view=True,
            streaming_envs=[0],
            backend=NewtonGLBackendCfg(),
        )
    ]
    with launch_simulation(cfg, {"visualizer": ["newton"], "device": device}):
        env = gym.make("Isaac-Cartpole", cfg=cfg)
        try:
            env.reset()
            depth, color = env.unwrapped.scene["depth_camera"], env.unwrapped.scene["color_camera"]
            back = env.unwrapped.scene["back_camera"]
            visualizer = env.unwrapped.sim.visualizers[0]
            depth_frame = depth.frame.torch.clone()
            color_frame = color.frame.torch.clone()
            back_frame = back.frame.torch.clone()
            assert visualizer.current_image_view.camera is None
            assert isinstance(visualizer._image_views[0].cfg.source, PerspectiveCameraCfg)
            # A depth-only sensor is listed too, showing its own channel.
            assert [view.camera.cfg.prim_path for view in visualizer._image_views[1:]] == [
                depth.cfg.prim_path,
                color.cfg.prim_path,
                back.cfg.prim_path,
            ]
            assert visualizer._image_views[1].cfg.channels == ("depth",)

            visualizer._select_camera(2)
            assert visualizer._image_views[2].cfg.envs == (0,)  # An explicit streaming_envs=[0] is kept as chosen.
            visualizer._image_views[2].cfg.envs = (0,)
            torch.testing.assert_close(color.frame.torch, color_frame)
            image = visualizer.render_tiled_rgb_array()
            np.testing.assert_array_equal(image, color.data.output["rgb"].torch[0].cpu().numpy())
            assert np.ptp(image) > 0
            torch.testing.assert_close(depth.frame.torch, depth_frame)

            # Exercise the real GL image sink without downloading the sensor pixels.
            with monkeypatch.context() as gpu_display:
                gpu_display.setattr(torch.Tensor, "cpu", Mock(side_effect=AssertionError("Display downloaded pixels")))
                visualizer._sim_time += cfg.sim.dt
                visualizer._log_streaming_image()

            # Give the copies different orientations, then move their parent without refreshing measurements.
            orientations = torch.tensor([[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 2**-0.5, 2**-0.5]], device=device)
            color.set_world_poses(orientations=orientations, convention="opengl")
            cached = color.data.pos_w.torch.clone()
            robot = env.unwrapped.scene["robot"]
            joint_positions = robot.data.joint_pos.torch.clone()
            joint_positions[:, robot.find_joints("slider_to_cart")[0]] += 1.0
            robot.write_joint_state_to_sim_index(position=joint_positions, velocity=torch.zeros_like(joint_positions))
            env.unwrapped.sim.forward()
            env.unwrapped.sim.step(render=False)
            live = color._view.get_world_poses()[0].torch.clone()
            assert torch.all(torch.linalg.vector_norm(live - cached, dim=-1) > 0.5)
            torch.testing.assert_close(color.data.pos_w.torch, cached)
            inactive = back._view.get_world_poses()[0].torch.clone()

            # Supply a known mouse/keyboard delta; sensors, body motion, and camera writes remain real.
            viewer = _Viewer()
            viewer.camera.fov = visualizer._navigation_fov
            delta = np.asarray([[0, -1, 0, 0.25], [1, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], dtype=np.float32)
            after = np.linalg.inv(delta).T.ravel()
            viewer.camera.get_view_matrix = Mock(return_value=after)
            visualizer._navigation_view = np.eye(4, dtype=np.float32)
            with monkeypatch.context() as controls:
                controls.setattr(visualizer, "_viewer", viewer)
                controls.setattr(visualizer, "_runtime_headless", False)
                visualizer.step(0.0)
                pos, quat = color._view.get_world_poses()
                expected_delta = torch.tensor([[0.25, 0.0, 0.0], [0.0, 0.25, 0.0]], device=device)
                expected_quat = torch.tensor([[0.0, 0.0, 2**-0.5, 2**-0.5], [0.0, 0.0, 1.0, 0.0]], device=device)
                torch.testing.assert_close(pos.torch, live + expected_delta)
                torch.testing.assert_close(quat.torch, expected_quat, atol=1e-6, rtol=1e-6)
                torch.testing.assert_close(back._view.get_world_poses()[0].torch, inactive)
                torch.testing.assert_close(back.frame.torch, back_frame)

                # Switching only binds; the next display captures the newly selected sensor alone.
                color_frame = color.frame.torch.clone()
                back.update(cfg.sim.dt)
                viewer.paused = True
                visualizer._select_camera(3)
                torch.testing.assert_close(back.frame.torch, back_frame)
                viewer.camera.get_view_matrix = Mock(return_value=after)
                visualizer.step(0.0)
                assert torch.all(back.frame.torch > back_frame)
                torch.testing.assert_close(color.frame.torch, color_frame)
                torch.testing.assert_close(back._view.get_world_poses()[0].torch, inactive)
                torch.testing.assert_close(depth.frame.torch, depth_frame)
        finally:
            env.close()


def test_newton_visualizer_headless_renders_frame_on_demand(monkeypatch):
    """Headless viewers share on-demand binding, preserve pause, and close frames even on errors."""

    state = SimpleNamespace(
        body_q=wp.empty(1, dtype=wp.transform, device="cpu"), particle_q=wp.empty(3, dtype=wp.vec3, device="cpu")
    )
    viewer = _Viewer()
    events = []
    markers = Mock(side_effect=lambda *args, **kwargs: events.append("render-markers"))
    monkeypatch.setattr(newton_visualizer_module, "render_newton_visualization_markers", markers)
    visualizer = _make_newton_visualizer(
        viewer, state=state, cfg=VisualizerCfg(enable_markers=True, backend=NewtonGLBackendCfg())
    )
    visualizer._sim.get_physics_step_count = lambda: 0
    provider = visualizer._sim.get_scene_data_provider()
    fresh_poses = wp.full(1, wp.transform((1.0, 2.0, 3.0), (0.0, 0.0, 0.0, 1.0)), device="cpu")
    visualizer._sim.is_rendering = False
    visualizer._sim.forward = lambda: setattr(provider, "poses", fresh_poses)
    visualizer._sim.vis_marker_registry = SimpleNamespace(dispatch_callbacks=lambda: events.append("update-markers"))
    provider.get_transforms = Mock(wraps=provider.get_transforms)
    provider.get_geometry_points = Mock()
    visualizer.backend.geometry_offsets = {"/Cloth": 0}
    visualizer._runtime_headless = True
    visualizer.step(0.1)
    assert viewer.logged_state is None
    provider.get_transforms.assert_not_called()

    assert visualizer.render_rgb_array().shape == (4, 6, 3)
    assert viewer.logged_state is state
    assert state.body_q is fresh_poses
    assert events == ["update-markers", "render-markers"]
    assert viewer.events == ["begin_frame", "log_state", "end_frame"]
    assert markers.call_count == 1
    provider.get_geometry_points.assert_called_once_with(output=state.particle_q, offsets={"/Cloth": 0})

    viewer.paused = True
    visualizer.render_rgb_array()
    assert len(viewer.events) == 3
    provider.get_transforms.assert_called_once()

    viewer.paused = False
    # Marker/camera edits can request a new presentation without advancing physics.
    pixels = wp.full((4, 6, 3), 37, dtype=wp.uint8, device="cpu")
    monkeypatch.setattr(viewer, "get_frame", lambda output=None: pixels)
    visualizer.step(0.0)
    refreshed = visualizer.render_rgb_array()
    np.testing.assert_array_equal(refreshed, np.full((4, 6, 3), 37, dtype=np.uint8))
    pixels.fill_(38)
    assert visualizer.render_rgb_array() is refreshed
    visualizer.step(0.0)
    np.testing.assert_array_equal(visualizer.render_rgb_array(), np.full((4, 6, 3), 38, dtype=np.uint8))
    assert (refreshed == 37).all()

    visualizer._runtime_headless = False
    visualizer.cfg.window.fps = 20.0
    clock = iter((0.0, 0.01, 0.025, 0.05, 0.1))
    monkeypatch.setattr(newton_visualizer_module.time, "monotonic", lambda: next(clock))
    viewer.events.clear()
    for dt in (0.0, 10.0, 0.1, 0.0):
        visualizer.step(dt)
    assert viewer.events == ["begin_frame", "log_state", "end_frame"] * 2
    visualizer.render_rgb_array()
    assert viewer.events == ["begin_frame", "log_state", "end_frame"] * 2

    visualizer._runtime_headless = True
    visualizer.step(0.1)
    provider.poses = wp.empty(1, dtype=wp.transform, device="cpu")
    viewer.log_state = Mock(side_effect=RuntimeError("render failed"))
    with pytest.raises(RuntimeError, match="render failed"):
        visualizer.render_rgb_array()
    assert state.body_q is provider.poses
    assert viewer.events[-2:] == ["begin_frame", "end_frame"]

    visualizer._runtime_headless = False
    viewer.events.clear()
    with pytest.raises(RuntimeError, match="render failed"):
        visualizer.step(0.1)
    assert viewer.events == ["begin_frame", "end_frame"]


def test_headless_streaming_recording_advances_with_physics(monkeypatch, tmp_path):
    """Recording advances without viewer steps, while repeated reads in one physics step reuse the image."""
    from unittest.mock import PropertyMock

    from isaaclab.envs.utils.video_recorder import VideoRecorder
    from isaaclab.envs.utils.video_recorder_cfg import VideoRecorderCfg

    clip = Mock()
    monkeypatch.setitem(sys.modules, "moviepy.video.io.ImageSequenceClip", SimpleNamespace(ImageSequenceClip=clip))
    pixels = wp.full((2, 4, 6, 4), 10, dtype=wp.uint8, device="cpu")
    camera = Mock(cfg=SimpleNamespace(prim_path="/Camera", data_types=["rgb"]))
    acquired = PropertyMock(return_value=SimpleNamespace(output={"rgb": ProxyArray(pixels)}))
    type(camera).data = acquired
    cfg = VisualizerCfg(headless=True, streaming_view=True, streaming_envs=[0, 1], backend=NewtonGLBackendCfg())
    visualizer = NewtonGLVisualizer(cfg)
    sim = object.__new__(SimulationContext)
    sim.cfg = SimpleNamespace(visualizer_cfgs=[cfg], dt=0.01)
    sim._has_gui = False
    sim.get_setting = lambda name: False
    sim._physics_step_count, sim._backend_registry = 0, []
    sim.backend_manager = Mock(step=Mock(return_value=1))
    sim._scene_data_provider = SimpleNamespace(num_envs=2)
    sim._visualizers = [visualizer]
    BaseVisualizer.initialize(visualizer, sim, cameras=[camera])
    recorder = VideoRecorder(
        VideoRecorderCfg(source="viz:newton:streaming_view", video_length=3, fps=30, output_dir=str(tmp_path)),
        SimpleNamespace(sim=sim),
    )

    assert not sim.is_rendering
    for value in (10, 20, 30):
        pixels.fill_(value)
        sim.step(render=False)
        frame = recorder._capture()
        recorder.step()
        assert recorder._capture() is frame
    assert visualizer._sim_time == 0.0
    frames = clip.call_args.args[0]
    assert len(frames) == 3
    for frame, value in zip(frames, (10, 20, 30), strict=True):
        np.testing.assert_array_equal(frame, np.full_like(frame, value))
    assert acquired.call_count == 3


def test_newton_live_plots_read_updated_scalar_and_array_history():
    from newton._src.viewer.plot_logger import PlotLogger

    viewer = _Viewer()
    viewer._plot_logger = plots = PlotLogger(4, get_window=lambda: None)
    viewer.log_scalar = plots.log_scalar
    viewer.gui = SimpleNamespace(ui=SimpleNamespace(dpi_scale=1.0))
    viewer._implot = Mock(begin_plot=Mock(return_value=True))
    imgui = Mock(collapsing_header=Mock(return_value=True))
    imgui.get_content_region_avail.return_value.x = 200
    plots._render_array_heatmap = Mock()
    visualizer = _make_newton_visualizer(
        viewer, cfg=VisualizerCfg(live_plots_update_interval=1, backend=NewtonGLBackendCfg())
    )
    samples = iter((1.25, 2.5))
    visualizer.add_live_plots({}, scalars={"metrics": {"loss": lambda: next(samples)}})

    for value in (1.25, 2.5):
        visualizer._render_live_plots()
        visualizer._live_plots_panel_imgui(imgui)
        viewer._implot.plot_line.assert_called()
        label, array = viewer._implot.plot_line.call_args.args
        assert label == "loss" and array[-1] == value
    np.testing.assert_allclose(array[-2:], [1.25, 2.5])

    heatmap = np.arange(4, dtype=np.float32).reshape(2, 2)
    plots.log_array("heatmap", heatmap)
    visualizer._live_plots_panel_imgui(imgui)
    plots._render_array_heatmap.assert_called_once_with(imgui, "heatmap", heatmap, 180.0, dpi_scale=1.0)


@pytest.mark.parametrize("device", test_devices(DeviceScope.CUDA))
@pytest.mark.parametrize("origins", ["tracked", "filtered", "physx"])
def test_newton_visualizer_contact_sensor_fallback_obeys_show_contacts(monkeypatch, device, origins):
    state = SimpleNamespace(body_q=wp.empty(1, dtype=wp.transform, device="cpu"))
    viewer = _Viewer()
    viewer.device = device
    positions = torch.tensor(
        [[[10.0, 20.0, 30.0], [40.0, 50.0, 60.0]], [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]], device=device
    )
    sensor = _ContactSensor(
        net_normal_forces_w=torch.tensor([[[0.0, 0.0, 2.0], [0.0, 0.0, 0.5]]], device=device).repeat(2, 1, 1),
        pos_w=positions,
        force_threshold=1.0,
    )
    if origins == "filtered":
        sensor.data.contact_pos_w = _Proxy(positions.unsqueeze(2))
        sensor.data.normal_force_matrix_w = _Proxy(sensor.data.net_normal_forces_w.torch.unsqueeze(2))
        sensor.data.pos_w = None
    elif origins == "physx":
        poses = torch.zeros((2, 2, 7), device=device)
        poses[..., :3] = positions.transpose(0, 1)  # PhysX orders body poses before environments.
        sensor.body_physx_view = SimpleNamespace(get_transforms=lambda: wp.from_torch(poses.reshape(-1, 7)))
        sensor.data.pos_w = None
        monkeypatch.setattr(BaseVisualizer, "physics_backend", property(lambda self: "physx"))
    scene_data_provider = _SceneDataProvider({"contact_forces": sensor})
    visualizer = _make_newton_visualizer(viewer, scene_data_provider, state=state)
    visualizer.backend.model.num_envs = 2
    visualizer._env_ids = [1]
    visualizer.step(0.1)
    assert viewer.logged_arrows == ("/contacts", None, None, None)

    viewer.show_contacts = True
    with monkeypatch.context() as display:
        display.setattr(torch.Tensor, "numpy", Mock(side_effect=AssertionError("Arrow display downloaded arrays")))
        visualizer.step(0.1)

    name, starts, ends, colors = viewer.logged_arrows
    assert name == "/contacts"
    assert len(starts) == len(ends) == 1
    assert starts.device == ends.device == wp.get_device(device)
    assert colors == (0.0, 1.0, 0.0)
    torch.testing.assert_close(wp.to_torch(starts).cpu(), torch.tensor([[1.0, 2.0, 3.0]]))
    torch.testing.assert_close(wp.to_torch(ends).cpu(), torch.tensor([[1.0, 2.0, 3.1]]))


# ── USD marker inference and None-normal guard ────────────────────────


class UsdFileCfg:
    """Minimal stand-in that duck-types ``isaaclab.sim.spawners.UsdFileCfg``."""

    def __init__(self, usd_path, scale=None):
        self.usd_path = usd_path
        self.scale = scale


def test_infer_newton_marker_cfg_generic_usd_loads_mesh():
    import os

    import newton
    from isaaclab_visualizers.newton.newton_visualization_markers import _infer_newton_marker_cfg

    usd_path = os.path.join(os.path.dirname(newton.__file__), "tests", "assets", "cube_cylinder.usda")
    spec = _infer_newton_marker_cfg(UsdFileCfg(usd_path))

    assert spec.renderer == "mesh"
    assert spec.mesh_type == "usd"
    assert spec.preloaded_mesh is not None
    assert spec.preloaded_mesh.vertices.shape[0] > 0


def test_infer_newton_marker_cfg_missing_usd_falls_back_to_renderer_none():
    from isaaclab_visualizers.newton.newton_visualization_markers import _infer_newton_marker_cfg

    spec = _infer_newton_marker_cfg(UsdFileCfg("/nonexistent/missing.usd"))

    assert spec.renderer == "none"


def test_infer_newton_marker_cfg_arrow_x_usd_still_maps_to_builtin_arrow():
    from isaaclab_visualizers.newton.newton_visualization_markers import _infer_newton_marker_cfg

    spec = _infer_newton_marker_cfg(UsdFileCfg("/assets/arrow_x.usd"))

    assert spec.renderer == "mesh"
    assert spec.mesh_type == "arrow"
    assert spec.preloaded_mesh is None


def test_infer_newton_marker_cfg_frame_prim_usd_still_maps_to_frame_renderer():
    from isaaclab_visualizers.newton.newton_visualization_markers import _infer_newton_marker_cfg

    spec = _infer_newton_marker_cfg(UsdFileCfg("/assets/frame_prim.usd"))

    assert spec.renderer == "frame"


@pytest.mark.parametrize("device", test_devices())
def test_marker_batches_preserve_selected_instances(device, marker_registry, monkeypatch) -> None:
    """Shared geometry keeps each prototype's color/scale, filtering, and live tensor updates."""
    from isaaclab.sim import CuboidCfg, GroundPlaneCfg, PreviewSurfaceCfg, UsdFileCfg

    mesh = SimpleNamespace(
        vertices=np.zeros((3, 3), dtype=np.float32), indices=np.array([0, 1, 2], dtype=np.int32), normals=None, uvs=None
    )
    monkeypatch.setattr(newton_markers, "_create_mesh", lambda cfg: mesh)
    # Batch membership must use the initialization-time lookup, not per-frame set searches.
    monkeypatch.setattr(torch, "isin", lambda *args, **kwargs: pytest.fail("marker batching must use lookup tables"))
    cfg = newton_markers.VisualizationMarkersCfg(
        prim_path="/test",
        markers={
            "red": UsdFileCfg(
                usd_path="/assets/arrow_x.usd",
                scale=(1, 2, 3),
                visual_material=PreviewSurfaceCfg(diffuse_color=(1, 0, 0)),
            ),
            "box": CuboidCfg(size=(1, 1, 1), visual_material=PreviewSurfaceCfg(diffuse_color=(0, 0, 1))),
            "unsupported": GroundPlaneCfg(),
            "green": UsdFileCfg(
                usd_path="/assets/arrow_x.usd",
                scale=(3, 2, 1),
                visual_material=PreviewSurfaceCfg(diffuse_color=(0, 1, 0)),
            ),
        },
    )
    marker = newton_markers.NewtonVisualizationMarkers(cfg)
    viewer = SimpleNamespace(device=device, model=Mock(), world_offsets=None, log_mesh=Mock(), log_instances=Mock())
    stream = torch.cuda.Stream(device=device) if torch.device(device).type == "cuda" else None
    with torch.cuda.stream(stream) if stream is not None else nullcontext():
        positions = torch.tensor([[0, 0, 0], [1, 0, 0], [2, 0, 0], [3, 0, 0]], dtype=torch.float32, device=device)
        marker.visualize(positions, None, torch.full_like(positions, 2), torch.tensor([1, 0, 3, 0], device=device))
        marker.render(viewer, [1], 2)
        assert viewer.log_instances.call_count == 2
        arrows = viewer.log_instances.call_args_list[0].args
        np.testing.assert_array_equal(arrows[2].numpy()[:, :3], [[2, 0, 0], [3, 0, 0]])
        np.testing.assert_array_equal(arrows[3].numpy(), [[6, 10, 5], [2, 10, 15]])
        np.testing.assert_array_equal(arrows[4].numpy(), [[0, 1, 0], [1, 0, 0]])
        np.testing.assert_array_equal(viewer.log_instances.call_args_list[1].args[3].numpy(), np.zeros((2, 3)))
        positions.add_(10)
        marker.render(viewer, [1], 2)
        np.testing.assert_array_equal(
            viewer.log_instances.call_args_list[-2].args[2].numpy()[:, :3], [[12, 10, 10], [13, 10, 10]]
        )
    assert viewer.log_mesh.call_count == 2
    assert all(call.kwargs["normals"] is None and call.kwargs["uvs"] is None for call in viewer.log_mesh.call_args_list)
    viewer = SimpleNamespace(device=device, model=Mock(), world_offsets=None, log_mesh=Mock(), log_instances=Mock())
    marker.render(viewer, None, 2)
    assert viewer.log_mesh.call_count == 2
    marker.set_visibility(False)
    marker.render(viewer, None, 2)
    assert all(call.kwargs["hidden"] for call in viewer.log_instances.call_args_list[-2:])

    marker.set_visibility(True)
    marker.visualize(positions, None, None, torch.tensor([-1, 99, 2, 3], device=device))
    marker.render(viewer, None, 2)
    np.testing.assert_array_equal(viewer.log_instances.call_args_list[-2].args[3].numpy()[:3], np.zeros((3, 3)))
    np.testing.assert_array_equal(viewer.log_instances.call_args_list[-1].args[3].numpy(), np.zeros((4, 3)))

    # Exercise Rerun's batch-wide appearance contract with shared geometry and an inactive first slot.
    rerun = Mock(spec=newton_markers.ViewerRerun)
    rerun.device, rerun.model, rerun.world_offsets = device, Mock(), None
    marker.visualize(positions, None, None, torch.tensor([1, 0, 3, 0], device=device))
    marker.render(rerun, None, 2)
    assert rerun.log_mesh.call_count == 2
    assert rerun.log_instances.call_count == 3
    for submission, expected_color in zip(rerun.log_instances.call_args_list, ((1, 0, 0), (0, 0, 1), (0, 1, 0))):
        np.testing.assert_array_equal(submission.args[4].numpy(), [expected_color] * 4)
    marker.set_visibility(False)
    marker.render(rerun, None, 2)
    assert all(call.kwargs["hidden"] for call in rerun.log_instances.call_args_list[-3:])


# ---------------------------------------------------------------------------
# Config tests
# ---------------------------------------------------------------------------


def test_newton_visualizer_cfg():
    assert VisualizerCfg(backend=NewtonGLBackendCfg()).backend.visualizer_type == "newton"
    # Public viewer options are accepted as cfg fields.
    VisualizerCfg(backend=NewtonGLBackendCfg(enable_picking=False, show_particles=True, particle_color=(0.1, 0.2, 0.3)))
    cfg = VisualizerCfg(cameras=[SceneCameraCfg(prim_path="/Camera")], backend=NewtonGLBackendCfg())
    validate(cfg)


@pytest.mark.parametrize("color", [(0.1, 0.2, 0.3), None])
def test_newton_gl_background_color(color: tuple[float, float, float] | None) -> None:
    cfg = VisualizerCfg(background_color=color, backend=NewtonGLBackendCfg())
    visualizer = NewtonGLVisualizer(cfg)
    visualizer._viewer = SimpleNamespace(
        renderer=SimpleNamespace(),
    )

    visualizer._configure_viewer()

    assert visualizer._viewer.renderer.draw_sky == (color is None)
    expected_upper = cfg.backend.sky_upper_color if color is None else color
    expected_lower = cfg.backend.sky_lower_color if color is None else color
    assert visualizer._viewer.renderer.sky_upper == expected_upper
    assert visualizer._viewer.renderer.sky_lower == expected_lower


def test_term_summary_reads_the_first_docstring_line_of_a_term_function():
    from isaaclab_visualizers.newton.newton_visualizer import term_summary

    def track_velocity(env):
        """Reward tracking of the commanded velocity.

        More detail that the tooltip leaves out.
        """

    def undocumented(env):
        pass

    class Manager:
        terms = {"track": SimpleNamespace(func=track_velocity), "plain": SimpleNamespace(func=undocumented)}

        def get_term_cfg(self, name):
            return self.terms[name]

    manager = Manager()
    assert term_summary(manager, "track") == "Reward tracking of the commanded velocity."
    assert term_summary(manager, "plain") == ""
    assert term_summary(manager, "missing") == ""
    assert term_summary(object(), "anything") == ""  # Managers without a term accessor.


def test_the_rtx_view_keeps_following_the_tracking_camera_and_returns_to_it():
    from isaaclab.visualizers import PerspectiveCameraCfg

    def view(source, camera=None):
        return SimpleNamespace(camera=camera, cfg=SimpleNamespace(source=source), invalidate=Mock())

    rtx_camera = SimpleNamespace(cfg=SimpleNamespace(prim_path="/World/viewer_camera_0"))
    free, rtx, tracking = (
        view(PerspectiveCameraCfg()),
        view(PerspectiveCameraCfg(), rtx_camera),
        view(TrackingCameraCfg(env_index=0)),
    )
    visualizer = object.__new__(NewtonGLVisualizer)
    visualizer._image_views = [free, rtx, tracking]
    visualizer.cfg = SimpleNamespace(backend=SimpleNamespace(rtx_camera_path="/World/viewer_camera_0"))
    visualizer.current_image_view = tracking
    visualizer._rtx_pose_view = None

    pose_view_when_selecting = []

    def select(index, keep_pose=False):
        pose_view_when_selecting.append(visualizer._rtx_pose_view)
        visualizer.current_image_view = visualizer._image_views[index]
        if index != visualizer.rtx_view_index:
            visualizer._rtx_pose_view = None

    visualizer._select_camera = select
    visualizer._apply_rtx_visible_envs = lambda: None

    visualizer.set_rtx_rendering(True)

    assert visualizer.rtx_rendering and visualizer._pose_source_view() is tracking

    visualizer.set_rtx_rendering(False)

    assert visualizer.current_image_view is tracking and visualizer._rtx_pose_view is None
    # Selecting away saves the outgoing pose first, which must still see the Tracking Camera driving the viewer.
    assert pose_view_when_selecting[-1] is tracking


def test_sensor_labels_name_the_outputs_of_the_sensor():
    label = NewtonGLVisualizer._sensor_label
    assert label("/World/envs/env_[^/]+/Camera", ["rgb", "depth"]) == "Camera (RGB + depth sensor)"
    assert label("/World/envs/env_[^/]+/Camera", ["rgba"]) == "Camera (RGB sensor)"
    assert label("/World/Camera/", ["semantic_segmentation"]) == "Camera (semantic seg sensor)"
    assert label("/World/Camera", ["distance_to_image_plane", "normals"]) == "Camera (depth + normals sensor)"
    assert label("/World/Camera", ["motion_vectors"]) == "Camera (sensor)"
    assert label("/World/Camera") == "Camera (sensor)"


def test_a_scene_sensor_view_is_not_an_opengl_or_rtx_view():
    visualizer = object.__new__(NewtonGLVisualizer)
    free, sensor = (
        SimpleNamespace(camera=None),
        SimpleNamespace(camera=SimpleNamespace(cfg=SimpleNamespace(prim_path="/World/envs/env_0/Camera"))),
    )
    rtx = SimpleNamespace(camera=SimpleNamespace(cfg=SimpleNamespace(prim_path="/World/viewer_camera_0_rtx")))
    visualizer._image_views = [free, sensor, rtx]
    visualizer.cfg = SimpleNamespace(backend=SimpleNamespace(rtx_camera_path="/World/viewer_camera_0_rtx"))
    for view, selected in ((free, False), (sensor, True), (rtx, False)):
        visualizer.current_image_view = view
        assert visualizer.sensor_view_selected is selected


def test_a_mesh_logged_to_the_rtx_view_refreshes_its_cached_image():
    from isaaclab_visualizers.newton.newton_visualizer import NewtonGLVisualizer

    visualizer = NewtonGLVisualizer.__new__(NewtonGLVisualizer)
    camera = Mock()
    camera.cfg = SimpleNamespace(prim_path="/World/viewer_camera_0_rtx", renderer_cfg="ovrtx")
    view = Mock(camera=camera)
    renderer = Mock()
    visualizer._is_initialized, visualizer._viewer = True, object()
    visualizer.cfg = SimpleNamespace(backend=SimpleNamespace(rtx_camera=None))
    visualizer._pending_mesh_submissions = {}
    visualizer._image_views, visualizer._sim = [view], SimpleNamespace(get_or_create_backend=lambda cfg: renderer)
    visualizer.current_image_view = object()

    visualizer.log_mesh("/m", points=None, indices=None)  # OpenGL is shown: publish, but do not render RTX

    renderer.log_mesh.assert_called_once()
    camera._invalidate_buffers.assert_not_called()

    visualizer.current_image_view = view
    visualizer.log_mesh("/m", points=None, indices=None)

    camera._invalidate_buffers.assert_called_once_with()
    view.invalidate.assert_called_once_with()


def test_a_window_with_an_explicit_view_still_gets_the_launch_declared_viewer_camera():
    visualizer = _make_newton_visualizer(_Viewer())
    visualizer.cfg.window.size = (960, 540)
    visualizer.cfg.streaming_gt_types = ("depth",)  # The scene cameras' channels do not apply to the viewer camera.
    sensor = SimpleNamespace(cfg=SimpleNamespace(prim_path="/World/viewer_camera_0_rtx"))
    other = SimpleNamespace(cfg=SimpleNamespace(prim_path="/World/envs/env_0/Camera"))
    provider = SimpleNamespace(get_camera_sensors=lambda: {s.cfg.prim_path: s for s in (other, sensor)})
    created = []

    def get_or_create_backend(cfg, camera=None):
        created.append(cfg)
        return SimpleNamespace(camera=camera, aspect=None)

    sim = SimpleNamespace(get_scene_data_provider=lambda: provider, get_or_create_backend=get_or_create_backend)
    visualizer._image_views = [SimpleNamespace(camera=None)]

    visualizer._add_viewer_camera(sim)

    assert [cfg.source for cfg in created] == ["/World/viewer_camera_0_rtx"]
    assert created[0].channels == ("rgb",)  # Launch declares the viewer camera with RGBA only.
    assert visualizer.rtx_view_index == 1 and visualizer._image_views[1].aspect == pytest.approx(960 / 540)


def test_each_window_binds_the_viewer_camera_launch_declared_for_it():
    visualizer = _make_newton_visualizer(_Viewer())
    visualizer._rtx_camera_path = "/World/viewer_camera_1_rtx"
    first = SimpleNamespace(cfg=SimpleNamespace(prim_path="/World/viewer_camera_0_rtx"))
    second = SimpleNamespace(cfg=SimpleNamespace(prim_path="/World/viewer_camera_1_rtx"))
    provider = SimpleNamespace(get_camera_sensors=lambda: {s.cfg.prim_path: s for s in (first, second)})
    created = []

    def get_or_create_backend(cfg, camera=None):
        created.append(cfg)
        return SimpleNamespace(camera=camera, aspect=None)

    sim = SimpleNamespace(get_scene_data_provider=lambda: provider, get_or_create_backend=get_or_create_backend)
    visualizer._image_views = [SimpleNamespace(camera=first)]  # Another window's camera is not this window's view.

    assert visualizer.rtx_view_index is None
    visualizer._add_viewer_camera(sim)

    assert [cfg.source for cfg in created] == ["/World/viewer_camera_1_rtx"]
    assert visualizer.rtx_view_index == 1


def test_switching_camera_source_refreshes_the_visible_environment():
    visualizer = _make_newton_visualizer(_Viewer())
    visualizer._image_views = [SimpleNamespace(camera=None)]
    visualizer._select_camera = Mock()
    visualizer._sync_tracked_env = Mock()

    visualizer._choose_camera_source(0)

    visualizer._select_camera.assert_called_once_with(0)
    visualizer._sync_tracked_env.assert_called_once_with()


def test_newton_visualizer_shows_only_the_tracking_camera_env():
    viewer = _Viewer()
    viewer.set_visible_worlds = Mock()
    viewer.set_world_offsets = Mock()
    visualizer = _make_newton_visualizer(viewer)
    visualizer._cfg_visible_env_ids, visualizer._visible_env_count, visualizer._num_envs = None, None, 8
    view = object()
    follower = SimpleNamespace(env=5)
    visualizer._followers = {view: follower}
    visualizer._pose_source_view = lambda: view
    visualizer._track_env_only = True

    visualizer._sync_tracked_env()
    assert visualizer.tracking_env_only and visualizer.visible_env_count == 1
    viewer.set_visible_worlds.assert_called_with([5])

    follower.env = 2
    visualizer._sync_tracked_env()
    viewer.set_visible_worlds.assert_called_with([2])

    visualizer._followers = {}  # Tracking Camera deselected: the HUD count applies again
    assert not visualizer.tracking_env_only and visualizer.visible_env_count == 8
