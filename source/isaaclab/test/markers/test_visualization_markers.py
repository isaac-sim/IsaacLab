# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause


import importlib.util
from types import SimpleNamespace
from unittest.mock import patch

import isaaclab_visualizers.newton.newton_visualization_markers as newton_markers
import isaaclab_visualizers.newton.newton_visualizer as newton_visualizer
import numpy as np
import pytest
import torch
import warp as wp
from isaaclab_visualizers.newton.newton_visualizer_cfg import NewtonGLBackendCfg

if importlib.util.find_spec("rerun") is not None:
    import isaaclab_visualizers.rerun.rerun_visualizer as rerun_visualizer
    from isaaclab_visualizers.rerun.rerun_visualizer_cfg import RerunBackendCfg
else:
    rerun_visualizer = None
    RerunBackendCfg = None

if importlib.util.find_spec("viser") is not None:
    import isaaclab_visualizers.viser.viser_visualizer as viser_visualizer
    from isaaclab_visualizers.viser.viser_visualizer_cfg import ViserBackendCfg
else:
    viser_visualizer = None
    ViserBackendCfg = None

import isaaclab.sim as sim_utils
from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg
from isaaclab.markers.config import POSITION_GOAL_MARKER_CFG
from isaaclab.markers.vis_marker_registry import VisMarkerRegistry
from isaaclab.sim import SimulationCfg, SimulationContext
from isaaclab.utils import clone
from isaaclab.visualizers import ImageView, ImageViewCfg, PerspectiveCameraCfg, VisualizerCfg

pytest.importorskip("ovphysx")
from isaaclab_ov.physics import OvPhysxCfg  # noqa: E402

pytestmark = [pytest.mark.integration, pytest.mark.ov]


@pytest.fixture
def sim():
    """Create a blank new stage for each test."""
    # Simulation time-step
    dt = 0.01
    # Open a new stage
    sim_utils.create_new_stage()
    # Load simulation context
    sim_context = SimulationContext(SimulationCfg(dt=dt, physics=OvPhysxCfg()))
    yield sim_context
    # Cleanup
    sim_context._disable_app_control_on_stop_handle = True  # prevent timeout
    sim_context.stop()
    sim_context.clear_instance()
    sim_utils.close_stage()


@pytest.mark.parametrize(
    ("has_gui", "rtx_sensors", "has_offscreen_render", "visualizers", "expected_backends"),
    [
        (True, False, False, [], []),
        (False, True, False, [], []),
        (False, False, True, [], []),
        (False, False, False, [], []),
        (
            False,
            False,
            False,
            [newton_visualizer.NewtonGLVisualizer(VisualizerCfg(backend=NewtonGLBackendCfg()))],
            ["newton"],
        ),
        pytest.param(
            False,
            False,
            False,
            [rerun_visualizer.RerunVisualizer(VisualizerCfg(backend=RerunBackendCfg()))]
            if rerun_visualizer is not None
            else [],
            ["newton"],
            marks=pytest.mark.skipif(rerun_visualizer is None, reason="requires rerun"),
        ),
        pytest.param(
            False,
            False,
            False,
            [viser_visualizer.ViserVisualizer(VisualizerCfg(backend=ViserBackendCfg()))]
            if viser_visualizer is not None
            else [],
            ["newton"],
            marks=pytest.mark.skipif(viser_visualizer is None, reason="requires viser"),
        ),
    ],
)
def test_marker_backend_selection(
    monkeypatch,
    has_gui: bool,
    rtx_sensors: bool,
    has_offscreen_render: bool,
    visualizers: list,
    expected_backends: list[str],
):
    """Marker backend selection follows the active visualizers, not the rendering state."""
    marker = object.__new__(VisualizationMarkers)
    marker._backends = []
    settings = {"/isaaclab/render/rtx_sensors": rtx_sensors}
    fake_sim = type(
        "FakeSim",
        (),
        {
            "has_gui": has_gui,
            "has_offscreen_render": has_offscreen_render,
            "visualizers": visualizers,
            "vis_marker_registry": VisMarkerRegistry(),
            "get_setting": lambda self, key: settings.get(key, False),
        },
    )()

    monkeypatch.setattr(sim_utils.SimulationContext, "instance", staticmethod(lambda: fake_sim))
    monkeypatch.setattr(VisualizationMarkers, "_ensure_newton_backend", lambda self: self._backends.append("newton"))

    marker._ensure_backends_initialized()

    assert marker._backends == expected_backends


def test_newton_marker_backend_registers_and_updates_state_without_frame_capture(sim):
    """Newton marker backend state should be registered and ready for Newton-family viewers."""
    sim._visualizers.append(newton_visualizer.NewtonGLVisualizer(VisualizerCfg(backend=NewtonGLBackendCfg())))
    config = clone(POSITION_GOAL_MARKER_CFG)
    config.prim_path = "/World/Visuals/newton_marker_state"
    test_marker = VisualizationMarkers(config)
    translations = torch.arange(6, dtype=torch.float32, device=sim.device).reshape(2, 3)
    marker_indices = torch.tensor([0, 0], device=sim.device)

    # Host inputs must use the configured simulation device, even on the first update.
    test_marker.visualize(translations=translations.cpu().numpy(), marker_indices=[0, 0])

    newton_backend = test_marker._backends[0]
    assert isinstance(newton_backend, newton_markers.NewtonVisualizationMarkers)
    assert sim.vis_marker_registry.get_groups()[newton_backend.group_id] is newton_backend
    assert torch.equal(newton_backend.translations, translations)
    assert torch.equal(newton_backend.marker_indices, marker_indices.to(dtype=torch.int32))
    assert newton_backend.count == 2
    assert newton_backend.translations.device == translations.device
    test_marker.visualize(scales=torch.ones((2, 3)), marker_indices=[0, 0])
    assert newton_backend.scales.device == newton_backend.marker_indices.device == translations.device
    torch.testing.assert_close(newton_backend.translations, translations)


@pytest.mark.parametrize(
    "module, cfg_type, marker_error",
    [
        (newton_visualizer, NewtonGLBackendCfg, False),
        pytest.param(
            viser_visualizer,
            ViserBackendCfg,
            True,
            marks=pytest.mark.skipif(viser_visualizer is None, reason="requires viser"),
        ),
        pytest.param(
            rerun_visualizer,
            RerunBackendCfg,
            True,
            marks=pytest.mark.skipif(rerun_visualizer is None, reason="requires rerun"),
        ),
    ],
    ids=["newton", "viser", "rerun"],
)
def test_visualizer_step_renders_markers_and_closes_frame(monkeypatch, caplog, module, cfg_type, marker_error):
    """Markers use the current native state; overlay failures still close the frame."""
    calls, marker_calls = [], []
    state = SimpleNamespace(body_q=None)
    backend = SimpleNamespace(
        model=SimpleNamespace(num_envs=4, world_count=4, body_count=0),
        state_0=state,
        geometry_offsets={},
        geometry_change_version=0,
        contacts=None,
    )

    class Viewer:
        show_contacts = False
        show_lidar_hits = False
        _server = SimpleNamespace(get_clients=lambda: {0: object()})

        def is_paused(self):
            return False

        def is_running(self):
            return True

        def begin_frame(self, sim_time):
            calls.append(("begin_frame", sim_time))

        def log_state(self, value):
            calls.append(("log_state", value))

        def log_arrows(self, name, starts, ends, colors):
            pass

        def end_frame(self):
            calls.append(("end_frame",))

    def render_markers(viewer, visible_env_ids, num_envs, sanitize_group_ids=False):
        marker_calls.append((viewer, visible_env_ids, num_envs))
        if marker_error:
            raise RuntimeError("marker overlay failed")

    provider = SimpleNamespace(
        get_transforms=lambda output, **kwargs: False,
        get_contact_sensors=lambda: {},
    )
    monkeypatch.setattr(module, "render_newton_visualization_markers", render_markers)
    cfg = VisualizerCfg(backend=cfg_type())
    visualizer = cfg.backend.class_type(cfg)
    visualizer.backend = backend
    visualizer._is_initialized = True
    visualizer._geometry_change_version = backend.geometry_change_version
    visualizer._viewer = viewer = Viewer()
    visualizer.current_image_view = ImageView(ImageViewCfg(source=PerspectiveCameraCfg()))
    visualizer._sim = SimpleNamespace(
        get_scene_data_provider=lambda: provider,
        get_physics_step_count=lambda: 1,
        backend_manager=SimpleNamespace(backend_name="newton", backend=backend),
    )
    visualizer._backend_manager = visualizer._sim.backend_manager
    visualizer._transform_mapping = None
    visualizer._env_ids = [1, 3]

    with caplog.at_level("WARNING"):
        if module is rerun_visualizer:
            with pytest.raises(RuntimeError, match="marker overlay failed"):
                visualizer.step(0.25)
        else:
            visualizer.step(0.25)

    assert calls == [("begin_frame", pytest.approx(0.25)), ("log_state", state), ("end_frame",)]
    assert marker_calls == [(viewer, [1, 3], 4)]
    if module is viser_visualizer:
        assert "Marker rendering failed; continuing body updates" in caplog.text


def test_newton_marker_mesh_registration_is_per_viewer_model(monkeypatch: pytest.MonkeyPatch):
    """Meshes register once per viewer and again after set_model() discards the previous model's meshes."""
    marker = newton_markers.NewtonVisualizationMarkers(VisualizationMarkersCfg(prim_path="/Visuals/marker", markers={}))

    class _FakeMesh:
        vertices = np.zeros((1, 3), dtype=np.float32)
        indices = np.zeros((3,), dtype=np.int32)
        normals = np.zeros((0, 3), dtype=np.float32)
        uvs = np.zeros((0, 2), dtype=np.float32)

    class _FakeViewer:
        device = "cpu"

        def __init__(self):
            self.model = _FakeNewtonModel()
            self.meshes = []

        def log_mesh(self, name, vertices, indices, **kwargs):
            self.meshes.append((name, vertices, indices, kwargs))

    monkeypatch.setattr(newton_markers, "_create_mesh", lambda cfg: _FakeMesh())

    spec = newton_markers._NewtonMarkerSpec(renderer="mesh", mesh_type="box", mesh_params={"size": (1.0, 1.0, 1.0)})
    viewer_a = _FakeViewer()
    viewer_b = _FakeViewer()

    marker._ensure_mesh_registered(viewer_a, "/Visuals/marker/meshes/arrow", spec)
    marker._ensure_mesh_registered(viewer_a, "/Visuals/marker/meshes/arrow", spec)
    marker._ensure_mesh_registered(viewer_b, "/Visuals/marker/meshes/arrow", spec)

    assert len(viewer_a.meshes) == 1
    assert len(viewer_b.meshes) == 1

    # a hard reset rebinds the viewer to a new model, whose mesh store no longer holds the marker mesh
    viewer_a.model = _FakeNewtonModel()
    marker._ensure_mesh_registered(viewer_a, "/Visuals/marker/meshes/arrow", spec)

    assert len(viewer_a.meshes) == 2


class _FakeNewtonMarkerMesh:
    vertices = np.zeros((1, 3), dtype=np.float32)
    indices = np.zeros((3,), dtype=np.int32)
    normals = np.zeros((0, 3), dtype=np.float32)
    uvs = np.zeros((0, 2), dtype=np.float32)


_NEWTON_MARKER_SPECS = {
    "arrow": newton_markers._NewtonMarkerSpec(
        renderer="mesh",
        mesh_type="box",
        mesh_params={"size": (1.0, 1.0, 1.0)},
        color=(1.0, 1.0, 1.0),
        texture=np.zeros((2, 2, 3), dtype=np.uint8),
    ),
    "sphere": newton_markers._NewtonMarkerSpec(renderer="mesh", mesh_type="sphere", mesh_params={"radius": 1.0}),
    "frame": newton_markers._NewtonMarkerSpec(renderer="frame"),
}


class _FakeNewtonModel:
    """Weak-referenceable stand-in for the model a Newton viewer is bound to."""


class _FakeNewtonMarkerViewer:
    def __init__(self, world_offsets):
        self.model = _FakeNewtonModel()
        self.world_offsets = world_offsets
        self.device = world_offsets.device
        self.meshes = []
        self.instances = []
        self.lines = []

    def log_mesh(self, name, vertices, indices, **kwargs):
        self.meshes.append((name, vertices, indices, kwargs))

    def log_instances(self, batch_name, mesh_name, xforms, scales, colors, materials, hidden=False):
        self.instances.append(
            {
                "batch_name": batch_name,
                "mesh_name": mesh_name,
                "xforms": xforms.numpy() if xforms is not None else None,
                "scales": scales.numpy() if scales is not None else None,
                "colors": colors.numpy() if colors is not None else None,
                "materials": materials.numpy() if materials is not None else None,
                "hidden": hidden,
            }
        )

    def log_lines(self, batch_name, starts, ends, colors, width=None, hidden=False):
        self.lines.append(
            {
                "batch_name": batch_name,
                "starts": starts.numpy() if starts is not None else None,
                "ends": ends.numpy() if ends is not None else None,
                "colors": colors.numpy() if colors is not None else None,
                "width": width,
                "hidden": hidden,
            }
        )


def _make_newton_marker_for_render(
    *,
    marker_names: list[str],
    translations: torch.Tensor,
    marker_indices: torch.Tensor | None = None,
    visible: bool = True,
):
    cfg = VisualizationMarkersCfg(
        prim_path="/Visuals/marker",
        markers={name: SimpleNamespace(visual_material=None) for name in marker_names},
    )
    with patch.object(
        newton_markers, "_infer_newton_marker_cfg", side_effect=[_NEWTON_MARKER_SPECS[name] for name in marker_names]
    ):
        marker = newton_markers.NewtonVisualizationMarkers(cfg, visible=visible)
    marker.visualize(
        translations,
        torch.tensor([[0.0, 0.0, 0.0, 1.0]], dtype=torch.float32).repeat(translations.shape[0], 1),
        torch.ones((translations.shape[0], 3), dtype=torch.float32),
        marker_indices,
    )
    return marker


def _patch_newton_marker_render_deps(
    monkeypatch: pytest.MonkeyPatch, world_offsets: np.ndarray | None = None, world_offsets_device: str = "cpu"
):
    if world_offsets is None:
        world_offsets = np.zeros((4, 3), dtype=np.float32)
    warp_world_offsets = wp.array(world_offsets, dtype=wp.vec3, device=world_offsets_device)

    monkeypatch.setattr(newton_markers, "_create_mesh", lambda cfg: _FakeNewtonMarkerMesh())
    return warp_world_offsets


def test_newton_marker_partial_update_preserves_prototype_indices():
    marker = _make_newton_marker_for_render(
        marker_names=["arrow", "sphere"],
        translations=torch.zeros((4, 3), dtype=torch.float32),
        marker_indices=torch.tensor([0, 1, 0, 1], dtype=torch.int32),
    )
    expected_indices = marker.marker_indices

    marker.visualize(
        translations=torch.ones((4, 3), dtype=torch.float32),
        orientations=None,
        scales=None,
        marker_indices=None,
    )

    assert marker.marker_indices is expected_indices


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA marker state")
def test_newton_marker_render_uses_viewer_device(monkeypatch: pytest.MonkeyPatch):
    world_offsets = wp.zeros(4, dtype=wp.vec3, device="cpu")
    monkeypatch.setattr(newton_markers, "_create_mesh", lambda cfg: _FakeNewtonMarkerMesh())
    marker = _make_newton_marker_for_render(
        marker_names=["arrow"],
        translations=torch.zeros((4, 3), device="cuda:0"),
        marker_indices=torch.zeros(4, dtype=torch.int32, device="cuda:0"),
    )
    marker.orientations = marker.orientations.to("cuda:0")
    marker.scales = marker.scales.to("cuda:0")
    viewer = _FakeNewtonMarkerViewer(world_offsets)
    captured = []
    viewer.log_instances = lambda *args, **kwargs: captured.append(args)

    marker.render(viewer, visible_env_ids=None, num_envs=4)

    assert all(value.device == viewer.device for value in captured[0][2:6])
    assert all(viewer.meshes[0][index].device == viewer.device for index in (1, 2))


@pytest.mark.parametrize(
    ("visible_env_ids", "expected"),
    [
        ([1, 3], [12.0, 13.0, 36.0, 37.0]),
        (None, [0.0, 1.0, 12.0, 13.0, 24.0, 25.0, 36.0, 37.0]),
    ],
)
def test_newton_marker_render_applies_world_offsets(
    monkeypatch: pytest.MonkeyPatch, visible_env_ids: list[int] | None, expected: list[float]
):
    world_offsets_device = "cuda:0" if wp.is_cuda_available() else "cpu"
    world_offsets = _patch_newton_marker_render_deps(
        monkeypatch,
        np.array(
            [[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [20.0, 0.0, 0.0], [30.0, 0.0, 0.0]],
            dtype=np.float32,
        ),
        world_offsets_device=world_offsets_device,
    )
    translations = torch.arange(8, dtype=torch.float32).unsqueeze(1).repeat(1, 3)
    marker = _make_newton_marker_for_render(
        marker_names=["arrow"],
        translations=translations,
        marker_indices=torch.zeros(8, dtype=torch.int32),
    )
    viewer = _FakeNewtonMarkerViewer(world_offsets)

    marker.render(viewer, visible_env_ids=visible_env_ids, num_envs=4)

    assert len(viewer.instances) == 1
    assert viewer.instances[0]["hidden"] is False
    assert viewer.instances[0]["xforms"][:, 0].tolist() == expected


def test_newton_marker_render_preserves_reordered_env_state(monkeypatch: pytest.MonkeyPatch):
    offsets = np.array(
        [
            [0.0, 0.0, 0.0],
            [100.0, 200.0, 300.0],
            [200.0, 400.0, 600.0],
            [300.0, 600.0, 900.0],
        ],
        dtype=np.float32,
    )
    world_offsets = _patch_newton_marker_render_deps(monkeypatch, offsets)
    translations = torch.arange(24, dtype=torch.float32).reshape(3, 8).T
    orientations = torch.arange(32, dtype=torch.float32).reshape(4, 8).T
    scales = torch.arange(1, 25, dtype=torch.float32).reshape(3, 8).T
    marker = _make_newton_marker_for_render(
        marker_names=["arrow"],
        translations=translations,
        marker_indices=torch.zeros(8, dtype=torch.int32),
    )
    marker.orientations = orientations
    marker.scales = scales
    source_state = (
        marker.translations,
        marker.orientations,
        marker.scales,
        marker.marker_indices,
    )
    source_values = tuple(value.clone() for value in source_state)
    viewer = _FakeNewtonMarkerViewer(world_offsets)

    selections = (
        ([3, 1], torch.tensor([6, 7, 2, 3])),
        ([1, 3], torch.tensor([2, 3, 6, 7])),
    )

    monkeypatch.setattr(
        newton_markers.torch,
        "arange",
        lambda *args, **kwargs: pytest.fail("render should not construct environment index tensors"),
    )

    for visible_env_ids, expected_indices in selections:
        selected_offsets = torch.from_numpy(offsets[np.repeat(visible_env_ids, 2)])
        expected_positions = translations[expected_indices] + selected_offsets
        expected_xforms = torch.cat((expected_positions, orientations[expected_indices]), dim=1)
        expected_scales = scales[expected_indices]
        marker.render(viewer, visible_env_ids=visible_env_ids, num_envs=4)
        call = viewer.instances[-1]
        assert call["hidden"] is False
        np.testing.assert_allclose(call["xforms"], expected_xforms.numpy(), rtol=0.0, atol=0.0)
        np.testing.assert_allclose(call["scales"], expected_scales.numpy(), rtol=0.0, atol=0.0)

    current_state = (
        marker.translations,
        marker.orientations,
        marker.scales,
        marker.marker_indices,
    )
    for current, source, expected in zip(current_state, source_state, source_values):
        assert current is source
        assert torch.equal(current, expected)
    assert len(viewer.instances) == 2


def test_newton_marker_render_hides_empty_env_selection(monkeypatch: pytest.MonkeyPatch):
    world_offsets = _patch_newton_marker_render_deps(monkeypatch)
    marker = _make_newton_marker_for_render(
        marker_names=["arrow"],
        translations=torch.zeros((8, 3), dtype=torch.float32),
    )
    viewer = _FakeNewtonMarkerViewer(world_offsets)

    marker.render(viewer, visible_env_ids=[], num_envs=4)

    assert len(viewer.instances) == 1
    assert viewer.instances[0]["hidden"] is True


def test_newton_marker_render_defaults_to_first_prototype(monkeypatch: pytest.MonkeyPatch):
    world_offsets = _patch_newton_marker_render_deps(monkeypatch)
    marker = _make_newton_marker_for_render(
        marker_names=["arrow", "sphere"],
        translations=torch.zeros((4, 3), dtype=torch.float32),
    )
    marker.orientations = None
    marker.scales = None
    viewer = _FakeNewtonMarkerViewer(world_offsets)

    marker.render(viewer, visible_env_ids=None, num_envs=4)

    assert [call["batch_name"] for call in viewer.instances] == [
        f"{marker.group_id}/arrow",
        f"{marker.group_id}/sphere",
    ]
    assert [call["hidden"] for call in viewer.instances] == [False, False]
    for call in viewer.instances:
        assert call["xforms"][:, 3:].tolist() == [[0.0, 0.0, 0.0, 1.0]] * 4
    assert viewer.instances[0]["scales"].tolist() == [[1.0, 1.0, 1.0]] * 4
    assert viewer.instances[1]["scales"].tolist() == [[0.0, 0.0, 0.0]] * 4


def test_newton_marker_render_keeps_global_batch_unmodified(monkeypatch: pytest.MonkeyPatch):
    world_offsets = _patch_newton_marker_render_deps(
        monkeypatch,
        np.array(
            [[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [20.0, 0.0, 0.0], [30.0, 0.0, 0.0]],
            dtype=np.float32,
        ),
    )
    translations = torch.arange(3, dtype=torch.float32).unsqueeze(1).repeat(1, 3)
    marker = _make_newton_marker_for_render(
        marker_names=["arrow"],
        translations=translations,
        marker_indices=torch.zeros(3, dtype=torch.int32),
    )
    viewer = _FakeNewtonMarkerViewer(world_offsets)

    marker.render(viewer, visible_env_ids=[1, 3], num_envs=4)

    assert viewer.instances[0]["xforms"][:, 0].tolist() == [0.0, 1.0, 2.0]


def test_newton_marker_render_routes_instances_by_prototype(monkeypatch: pytest.MonkeyPatch):
    """Every prototype batch logs all markers and zero-scales the ones it does not show, so counts never change."""
    world_offsets = _patch_newton_marker_render_deps(monkeypatch)
    translations = torch.arange(4, dtype=torch.float32).unsqueeze(1).repeat(1, 3)
    marker = _make_newton_marker_for_render(
        marker_names=["arrow", "sphere"],
        translations=translations,
        marker_indices=torch.tensor([0, 1, 0, 1], dtype=torch.int32),
    )
    viewer = _FakeNewtonMarkerViewer(world_offsets)

    marker.render(viewer, visible_env_ids=None, num_envs=4)
    marker.marker_indices = torch.tensor([1, 1, 1, 0], dtype=torch.int32)
    marker.render(viewer, visible_env_ids=None, num_envs=4)

    assert [call["batch_name"].rsplit("/", 1)[-1] for call in viewer.instances] == ["arrow", "sphere"] * 2
    assert not any(call["hidden"] for call in viewer.instances)
    for call in viewer.instances:
        assert call["xforms"][:, 0].tolist() == [0.0, 1.0, 2.0, 3.0]
    assert [(call["scales"][:, 0] > 0).tolist() for call in viewer.instances] == [
        [True, False, True, False],
        [False, True, False, True],
        [False, False, False, True],
        [True, True, True, False],
    ]
    assert viewer.instances[0]["materials"][:, 3].tolist() == [1.0] * 4
    assert viewer.instances[1]["materials"][:, 3].tolist() == [0.0] * 4


def test_newton_marker_render_zero_scales_unselected_prototypes(monkeypatch: pytest.MonkeyPatch):
    world_offsets = _patch_newton_marker_render_deps(monkeypatch)
    marker = _make_newton_marker_for_render(
        marker_names=["arrow", "sphere", "frame"],
        translations=torch.zeros((3, 3), dtype=torch.float32),
        marker_indices=torch.zeros(3, dtype=torch.int32),
    )
    viewer = _FakeNewtonMarkerViewer(world_offsets)

    marker.render(viewer, visible_env_ids=None, num_envs=3)

    sphere = viewer.instances[1]
    assert (sphere["batch_name"], sphere["hidden"]) == (f"{marker.group_id}/sphere", False)
    assert sphere["scales"].tolist() == [[0.0, 0.0, 0.0]] * 3
    [frame] = viewer.lines
    assert (frame["batch_name"], frame["hidden"]) == (f"{marker.group_id}/frame", False)
    assert frame["starts"].shape[0] == 9
    np.testing.assert_array_equal(frame["starts"], frame["ends"])
