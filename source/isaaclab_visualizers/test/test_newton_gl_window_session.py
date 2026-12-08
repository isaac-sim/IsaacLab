# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Native GL windows survive program switches and release scene resources."""

import sys
import time
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import isaaclab_visualizers.newton.newton_visualizer as newton_visualizer
import newton
import numpy as np
import pytest
import warp as wp
from isaaclab_visualizers.newton import NewtonGLBackendCfg, NewtonGLVisualizer

from isaaclab.app.loading_screen import report_activity
from isaaclab.visualizers import ImageView, ImageViewCfg, PerspectiveCameraCfg, VisualizerCfg, WindowCfg

pytestmark = [pytest.mark.integration, pytest.mark.rendering]


@pytest.mark.skipif(sys.platform != "linux", reason="EGL presentation test requires Linux.")
@pytest.mark.parametrize("failure", [False, True])
def test_window_session_reuses_native_context_and_releases_scene(monkeypatch, failure):
    """Switching releases the old scene and panels, preserving GL resources until normal or failed exit."""
    from newton._src.viewer.viewer_gl import RendererGL

    # Keep real GL resources and UI callbacks while avoiding a desktop dependency.
    monkeypatch.setenv("PYOPENGL_PLATFORM", "egl")
    monkeypatch.setenv("DISPLAY", ":unused")
    monkeypatch.setattr(newton_visualizer, "write_desktop_entry", lambda *_args: None)
    initialize_gl = RendererGL.__init__

    def initialize_egl(renderer, *args, **kwargs):
        kwargs["headless"] = True
        initialize_gl(renderer, *args, **kwargs)

    monkeypatch.setattr(RendererGL, "__init__", initialize_egl)
    cfg = VisualizerCfg(window=WindowCfg(size=(480, 320)), backend=NewtonGLBackendCfg())
    provider = SimpleNamespace(num_envs=1, get_interactive_scene=lambda: None)
    sim = SimpleNamespace(
        get_scene_data_provider=lambda: provider,
        get_physics_step_count=lambda: 2,
        get_physics_dt=lambda: 0.1,
        device="cpu",
        backend_manager=SimpleNamespace(backend_name="newton"),
        cfg=SimpleNamespace(gravity=(0.0, 0.0, -9.81)),
        vis_marker_registry=SimpleNamespace(get_groups=lambda: {}),
    )
    expected_exit = pytest.raises(RuntimeError, match="Next program failed") if failure else nullcontext()
    with expected_exit, wp.ScopedDevice("cpu"):
        with NewtonGLVisualizer.window_session() as session:
            first = NewtonGLVisualizer(cfg)
            # Initialize presentation only: physics owns an independent lifetime.
            newton_visualizer.NewtonVisualizerBase.initialize(first, sim, cameras=[])
            viewer = first._viewer
            first_keys = first.key_event_source
            assert first_keys is not None and not first_keys.closed
            window, context = viewer.renderer.window, viewer.renderer.window.context
            builder = newton.ModelBuilder()
            builder.add_particle(pos=(0.0, 0.0, 1.0), vel=(0.0, 0.0, 0.0), mass=1.0)
            model = builder.finalize(device="cpu")
            viewer.set_model(model)
            branding_callbacks = tuple(viewer.gui._ui_callbacks.get("free", []))
            assert viewer._render_training_controls in viewer.gui._ui_callbacks["side"]
            assert viewer._workspace_enabled
            assert viewer._render_branding in branding_callbacks
            viewer.log_points("program/particles", points=model.particle_q, radii=0.1)
            program_panel = Mock()
            first.register_ui_callback(program_panel, position="panel")
            assert viewer.objects
            viewer.gui.workspace.bind()
            old_history = viewer.gui.workspace.history
            assert old_history is not None
            assert not old_history.recording
            old_history.set_recording(True)
            state = model.state()
            with wp.ScopedDevice("cpu"):
                viewer.begin_frame(0.1)
                viewer.log_state(state)
                viewer.end_frame()
            assert len(old_history.frames) == 1
            if not failure:
                state.particle_q.fill_(wp.vec3(0.0, 0.0, 2.0))
                viewer.begin_frame(0.2)
                viewer.log_state(state)
                viewer.end_frame()
                old_history.select(0)

                viewer.begin_frame(0.2)
                viewer.log_state(state)
                viewer.end_frame()

                assert viewer.is_training_paused()
                assert viewer._last_state.particle_q.numpy()[0, 2] == pytest.approx(1.0)
                assert state.particle_q.numpy()[0, 2] == pytest.approx(2.0)

            first.close()

            assert first._viewer is first._sim is None
            assert first.key_event_source is None and first_keys.closed
            assert viewer.model is None
            assert viewer.gui.workspace.history is None
            assert not viewer.objects
            assert program_panel not in viewer.gui._ui_callbacks["panel"]
            assert viewer._view_controls is None
            assert window.context is context

            second = NewtonGLVisualizer(cfg.replace(backend=cfg.backend.replace(record_history=False)))
            try:
                claimed = False
                if hasattr(viewer.gui, "show_loading_splash"):
                    loading_exit = (
                        pytest.raises(RuntimeError, match="Next program failed") if failure else nullcontext()
                    )
                    with loading_exit, session.loading("Loading next example"):
                        assert viewer.gui._loading_splash_active
                        first_frame = viewer.get_frame(render_ui=True).numpy().copy()
                        frame_count = viewer.gui.ui.imgui.get_frame_count()
                        time.sleep(0.31)
                        report_activity("Building next scene")
                        assert viewer.gui.ui.imgui.get_frame_count() > frame_count
                        frame = viewer.get_frame(render_ui=True).numpy()
                        # The upper center contains the animated robot, away from the elapsed clock.
                        height, width = first_frame.shape[:2]
                        logo = np.s_[height // 8 : height // 2, width // 3 : 2 * width // 3]
                        assert np.count_nonzero(frame[logo] != first_frame[logo]) > 10
                        report_activity(None)
                        if failure:
                            raise RuntimeError("Next program failed")
                        newton_visualizer.NewtonVisualizerBase.initialize(second, sim, cameras=[])
                        claimed = True
                        assert not viewer.gui._loading_splash_active
                    assert not viewer.gui._loading_splash_active
                if not claimed:
                    newton_visualizer.NewtonVisualizerBase.initialize(second, sim, cameras=[])
                assert second._viewer is viewer
                assert second.key_event_source is not None
                assert second.key_event_source is not first_keys
                assert not second.key_event_source.closed
                assert second._viewer.renderer.window is window
                assert window.context is context
                assert viewer._view_controls == second._draw_streaming_view_controls
                assert first._draw_streaming_view_controls not in viewer.gui._ui_callbacks["side"]
                # Exercise real model rebinding: window controls survive exactly once.
                provider.create_mapping = lambda _labels: None
                sim.get_or_create_backend = lambda _cfg: SimpleNamespace(
                    model=model,
                    geometry_change_version=0,
                    solver=None,
                    control=model.control(),
                    collision_pipeline=None,
                )
                second.newton_cfg = object()
                second._is_initialized = True
                second.reset()
                second.reset()
                assert viewer.gui._ui_callbacks["side"].count(viewer._render_training_controls) == 1
                assert viewer.gui._ui_callbacks["side"].count(second._draw_streaming_view_controls) == 1
                assert viewer._view_controls == second._draw_streaming_view_controls
                assert tuple(viewer.gui._ui_callbacks.get("free", [])) == branding_callbacks
                viewer.gui.workspace.bind()
                assert viewer.gui.workspace.history is not old_history
                assert viewer.gui.workspace.bindings.control is second.backend.control
                assert not viewer.gui.workspace.can_edit_control()
                if not failure:
                    history = viewer.gui.workspace.history
                    assert history.recording  # The detached window retained the previous program's preference.
                    second.current_image_view = ImageView(ImageViewCfg(source=PerspectiveCameraCfg()))
                    viewer.set_rendering_paused(True)
                    second._render_frame()
                    assert not history.recording
                    history.set_recording(True)
                    second._render_frame()
                    assert history.recording  # The user's current-program toggle persists after first bind.
            finally:
                second.close()
            if failure:
                raise RuntimeError("Next program failed")

    assert window.context is None
