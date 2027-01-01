# Copyright (c) 2022-2027, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Newton GL and RTX visualization of the authored scene and camera images."""

from __future__ import annotations

import contextlib
import inspect
import logging
import math
import os
import sys
import time
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import torch
import warp as wp

from isaaclab.visualizers import ImageViewCfg, VisualizerCfg

# Pyglet must choose EGL before Newton imports its window class.
if sys.platform not in ("win32", "darwin") and not os.environ.get("DISPLAY"):
    import pyglet

    pyglet.options["headless"] = True
elif sys.platform not in ("win32", "darwin"):
    # Monitor-free X servers use XlibScreen, which pyglet assumes has is_primary.
    with contextlib.suppress(ImportError, AttributeError):
        from pyglet.display import xlib as _pyglet_xlib

        if not hasattr(_pyglet_xlib.XlibScreen, "is_primary"):
            _pyglet_xlib.XlibScreen.is_primary = False
        del _pyglet_xlib

import newton
from isaaclab_newton.physics import NewtonBackendCfg
from newton.viewer import ViewerGL
from pyglet.math import Vec3 as PygletVec3

from isaaclab.scene_data import SceneDataFormat
from isaaclab.sensors.camera import Camera
from isaaclab.sim import SimulationContext
from isaaclab.utils.images import display_channels, sensor_key_for_gt_type
from isaaclab.utils.math import quat_apply, quat_from_matrix, quat_mul
from isaaclab.visualizers.base_visualizer import _VISUALIZER_MAX_TILES as MAX_TILED_ENVS
from isaaclab.visualizers.base_visualizer import BaseVisualizer
from isaaclab.visualizers.camera_follower import CameraFollower
from isaaclab.visualizers.visualizer_cfg import PerspectiveCameraCfg, TrackingCameraCfg, WindowCfg

from isaaclab_visualizers.desktop_entry import write_desktop_entry
from isaaclab_visualizers.lidar_points import scene_has_lidar, sync_lidar_hits
from isaaclab_visualizers.newton.newton_overlay_meshes import OverlayMeshPublisher
from isaaclab_visualizers.newton.newton_visualization_markers import render_newton_visualization_markers

from .newton_key_event_source import NewtonKeyEventSource
from .newton_recording_card import NewtonRecordingCard
from .newton_rtx_appearance import SKY_TEXTURES, RtxAppearance

logger = logging.getLogger(__name__)


CONTACT_ARROW_PATH = "/contacts"
"""Viewer path used for native and synthesized contact arrows."""

CONTACT_ARROW_COLOR = (0.0, 1.0, 0.0)
"""Color used by Newton's native contact visualization."""

CONTACT_ARROW_LENGTH = 0.1
"""Length of synthesized contact arrows in meters."""


_NEWTON_ICON_DIR = Path(newton.__file__).parent / "_src" / "viewer" / "gl"


_MARKER_TIPS = {
    "velocity_goal": "Commanded base velocity",
    "velocity_current": "Current base velocity",
    "goal_pose": "Commanded goal pose",
    "pose_goal": "Commanded goal pose",
    "body_pose": "Current pose of the commanded body",
    "current_pose": "Current pose of the commanded body",
    "goal_marker": "Goal the task asks the object to reach",
    "Goal": "Goal position",
    "ee_goal": "Goal pose of the end effector",
    "ee_current": "Current pose of the end effector",
    "SuccessMarkers": "Marks environments that succeeded",
    "Policy_Heightmap": "Height scan the policy observes",
    "TerrainOrigin": "Origin of each terrain tile",
    "DeformableTarget": "Target of the deformable object",
    "RayCaster": "Points hit by the ray-caster sensor",
    "ContactSensor": "Contact points reported by a contact sensor",
    "FrameTransformer": "Frames tracked by a frame transformer sensor",
    "EndEffectorFrameTransformer": "End-effector frame tracked by a frame transformer sensor",
    "CabinetFrameTransformer": "Cabinet frames tracked by a frame transformer sensor",
    "HandJointMarkers": "Hand joint positions from the hand tracker",
}
"""What each marker group shows, by the last component of its prim path."""


def hud_note(imgui: Any, text: str) -> None:
    """Draw a short muted-blue note that the user should know about the control above or below it."""
    imgui.push_style_color(imgui.Col_.text, imgui.ImVec4(0.55, 0.7, 0.95, 0.85))
    imgui.text_wrapped(text)
    imgui.pop_style_color()


def hud_warning(imgui: Any, text: str) -> None:
    """Draw a prominent warning line, for something the user is waiting on."""
    imgui.push_style_color(imgui.Col_.text, imgui.ImVec4(1.0, 0.78, 0.25, 1.0))
    imgui.text_wrapped(text)
    imgui.pop_style_color()


_VIEW_SECTION_TIPS = {
    "Viewport": "Choose the camera this window looks through, and how the window draws the scene",
}

_BUTTON_TINTS = {
    "pause": (0.26, 0.41, 0.6),
    "resume": (0.77, 0.49, 0.31),
    "reset": (0.77, 0.49, 0.31),
}
"""Soft tints for the workspace playback buttons: blue pause, and one warm orange for resume and reset."""

_PLOT_SECTION_TITLES = {
    "episode": "Episode",
    "reward_manager": "Rewards",
    "termination_manager": "Terminations",
    "observation_manager": "Observations",
    "action_manager": "Actions",
    "command_manager": "Commands",
    "curriculum_manager": "Curriculum",
}
"""Live-plot section titles by manager name, in display order."""

_PLOT_Y_LABELS = {
    "reward_manager": "Reward",
    "termination_manager": "Done (0/1)",
    "episode/mean_reward": "Reward",
    "episode/episode_length": "Steps",
}
"""Y-axis labels by manager or plotted name; anything else is labelled ``Value``."""

_PLOT_COMBINED = ("reward_manager", "termination_manager")
"""Managers whose terms share a unit, so they also get one combined graph."""

_PLOT_HEIGHT = 240
"""Height of one live plot in points (before DPI scaling), axis ticks included."""

_NARROW_WINDOW = 740
"""Window width in points (before DPI scaling) up to which Newton's workspace leaves out its right pane."""

_PLOT_X_AXIS_NOTE = "X axis: samples, newest on the right. One sample per live-plot update."


def hover_tooltip(imgui: Any, text: str) -> None:
    """Show ``text`` while the last item is hovered, including when it is disabled."""
    if imgui.is_item_hovered(imgui.HoveredFlags_.allow_when_disabled):
        imgui.set_tooltip(text)


def _edit_color(imgui: Any, label: str, color: tuple) -> tuple[bool, tuple[float, float, float]]:
    """Draw a color field; returns whether it changed and the color as a plain tuple."""
    changed, updated = imgui.color_edit3(label, list(color))
    return changed, tuple(float(c) for c in updated)[:3]


def marker_tooltip(prim_path: str) -> str:
    """Return a short description of the marker group at ``prim_path``, or a generic line when unknown."""
    return _MARKER_TIPS.get(prim_path.rsplit("/", 1)[-1], "Show or hide this marker group")


def term_summary(manager, term: str) -> str:
    """Return the first docstring line of a manager term's function, or an empty string when it has none.

    Args:
        manager: Environment manager that owns the term.
        term: Name of the term within the manager.
    """
    for getter in ("get_term_cfg", "get_term"):
        try:
            found = getattr(manager, getter)(term)
        except Exception:  # Not every manager has the accessor, and some take a group as well.
            continue
        target = getattr(found, "func", found)
        doc = inspect.getdoc(target) or ""
        line = next((line.strip() for line in doc.splitlines() if line.strip()), "")
        if line and not line.startswith(("Initialize self", "Initialise self")):
            return line if len(line) <= 120 else line[:117] + "..."
    return ""


DEFAULT_TILED_ENVS = 16
"""Environments a multi-environment scene camera tiles when it is first shown."""

_BACKEND_DISPLAY_NAMES = {"ovphysx": "OVPhysX", "newton": "Newton MJWarp"}


def _imgui_optional_checkbox(imgui, label: str, value: bool, available: bool, tip: str, hint: str = "") -> bool:
    """Render a checkbox greyed out with the reason as tooltip when *available* is False, else with *hint*."""
    if not available:
        imgui.begin_disabled()
    _, new_val = imgui.checkbox(label, value)
    if not available:
        imgui.end_disabled()
        hover_tooltip(imgui, tip)
        return value
    if hint:
        hover_tooltip(imgui, hint)
    return new_val


# ---------------------------------------------------------------------------
# Newton GL window with Isaac Lab controls
# ---------------------------------------------------------------------------


class NewtonViewerGL(ViewerGL):
    """Newton GL window with Isaac Lab controls and device-image presentation."""

    _contacts_available = True
    _lidar_available = False
    show_lidar_hits = False
    """Whether lidar hits are copied onto the host and drawn in the OpenGL view."""
    CAMERA_SPEED_BOOST_MULTIPLIER = 2.0
    camera_keys_suspended = False
    """Set while keyboard camera movement is disabled (see :meth:`NewtonVisualizerBase.set_camera_keys_enabled`)."""
    keyboard_frame_hook: Callable[[], object] | None = None
    """Called after every frame while a :class:`NewtonKeyEventSource` listens, to track ImGui keyboard ownership."""
    _owner = None
    _show_stats = False
    """Whether the performance and model statistics overlay in the top-right corner is open."""
    image_matches_camera = False
    """Whether the fullscreen image is rendered from :attr:`camera`, so picking rays and window fill are valid."""
    _overlay_capture = None
    """Publisher that also receives the line and arrow overlays, while the OVRTX view draws them."""
    _view_controls = None
    _pending_env_count: int | None = None
    """Visible-environment count dragged on the slider and not yet applied."""
    _view_sections: tuple = ()
    """``(title, draw)`` pairs the owner supplies for the workspace: the renderer and the camera controls."""

    PICKING_ARROW_SCALE = 4.0
    """Screen-space size of the arrow drawn while dragging a body in the OpenGL view, relative to a contact arrow."""
    PICKING_ARROW_WIDTH = 0.025
    """Width of the same arrow in the OVRTX view, where it is a mesh [m]. OpenGL sizes it with the scale instead."""

    def log_lines(self, name, starts, ends, colors, width=0.01, hidden=False):
        """Draw line segments, and hand them to the overlay publisher when one is capturing.

        Newton draws the drag from the picked point to the cursor target as a thin line; it is drawn as an arrow here.
        """
        if name == "picking_line":
            self.log_arrows("picking_arrow", starts, ends, colors, width=self.PICKING_ARROW_WIDTH, hidden=hidden)
            return
        if self._overlay_capture is not None:
            self._overlay_capture.record(name, starts, ends, colors, width, hidden, arrow=False)
        super().log_lines(name, starts, ends, colors, width=width, hidden=hidden)

    def _enlarge_picking_arrow(self) -> None:
        """Draw the picking arrow in a second pass at :attr:`PICKING_ARROW_SCALE`, leaving the contact arrows alone."""
        renderer = self.renderer
        draw_arrows = getattr(renderer, "_render_arrows", None)
        if draw_arrows is None:
            return

        def render_arrows(arrows):
            picking = {key: arrow for key, arrow in arrows.items() if key.endswith("picking_arrow")}
            draw_arrows({key: arrow for key, arrow in arrows.items() if key not in picking})
            if picking:
                scale = renderer.arrow_scale
                renderer.arrow_scale = max(scale, self.PICKING_ARROW_SCALE)
                try:
                    draw_arrows(picking)
                finally:
                    renderer.arrow_scale = scale

        renderer._render_arrows = render_arrows

    def log_arrows(self, name, starts, ends, colors, width=0.01, hidden=False):
        """Draw arrows, and hand them to the overlay publisher when one is capturing."""
        if self._overlay_capture is not None:
            self._overlay_capture.record(name, starts, ends, colors, width, hidden, arrow=True)
        super().log_arrows(name, starts, ends, colors, width=width, hidden=hidden)

    def __init__(self, *args, window_cfg: WindowCfg, metadata: dict | None = None, **kwargs):
        super().__init__(*args, **kwargs)
        if hasattr(self.renderer, "set_title"):
            self.renderer.set_title("Newton Visualizer")  # Newton's default caption is "Newton Viewer".
        self._enlarge_picking_arrow()
        self._paused_training = False
        self._reset_requested = False
        self._metadata = metadata or {}
        self.window_cfg = window_cfg
        self._live_plots_callback = None
        self._live_plot_tooltip_fn = None
        self.marker_groups = ()
        self._close_requested = False
        backend = self._metadata.get("physics_backend", "Unknown")
        self._backend_display = _BACKEND_DISPLAY_NAMES.get(backend, backend)
        self.particle_color: tuple[float, float, float] | None = None
        self._particle_color_buffer: wp.array | None = None
        self._particle_color_buffer_value: tuple[float, float, float] | None = None
        self._mpm_particle_flags_cache_key: tuple[int, int, int] | None = None
        self._mpm_particles_all_active = False
        self._fullscreen_image_active = False
        draw_texture = getattr(self.renderer, "render_texture", None)

        def render_texture(texture_id, texture_width=0, texture_height=0, **kwargs):
            # The image is drawn into the scene area: the docked viewport in the workspace, not the whole window.
            renderer = self.renderer
            x, y, width, height = renderer._get_scene_viewport()
            cover = max(width / texture_width, height / texture_height) if texture_width and texture_height else 0
            cropped = cover * max(texture_width / width, texture_height / height) - 1 if cover else 0
            if not self.image_matches_camera or not cover or cropped >= 0.25:
                # A bigger mismatch is fitted inside the area with margins, so the view keeps most of the image.
                draw_texture(texture_id, texture_width, texture_height, **kwargs)
                return
            # Fill the area without black bars by drawing past its edges, which the panels or the window cut off.
            draw_width, draw_height = round(texture_width * cover), round(texture_height * cover)
            rect = getattr(renderer, "_workspace_rect", None)
            renderer._workspace_rect = (
                x - (draw_width - width) // 2,
                y - (draw_height - height) // 2,
                draw_width,
                draw_height,
            )
            try:
                draw_texture(texture_id, **kwargs)
            finally:
                renderer._workspace_rect = rect

        if draw_texture is not None:
            self.renderer.render_texture = render_texture
        self._implot = self._implot_ctx = None
        if self.gui is not None:
            from imgui_bundle import implot

            # Keep camera keys active while ImGui captures mouse input for its controls.
            self.gui.is_capturing = self.gui.should_ignore_keyboard_input
            self._implot = implot
            self._implot_ctx = implot.create_context()
            implot.set_imgui_context(self.gui.ui.imgui.get_current_context())
            if self.gui.workspace_enabled:
                # The docked workspace draws "panel" callbacks in its Controls tab and keeps them across model switches.
                self.register_ui_callback(self._draw_workspace_controls, position="panel")
                self._install_layout_before_first_draw(self.gui)
            else:
                self._patch_viewer_panel()
                # Live plots are drawn in the sidebar, not Newton's floating window.
                self.gui._render_scalar_plots = lambda: None
                self.register_ui_callback(self._render_training_controls, position="side")

    @property
    def camera_speed(self) -> float:
        """Keyboard camera translation speed [m/s], doubled while Shift is held."""
        from pyglet.window import key

        boosted = self.is_key_down(key.LSHIFT) or self.is_key_down(key.RSHIFT)
        return self._camera_speed * (self.CAMERA_SPEED_BOOST_MULTIPLIER if boosted else 1.0)

    @camera_speed.setter
    def camera_speed(self, value: float) -> None:
        value = float(value)
        if not math.isfinite(value) or value < 0.0:
            raise ValueError("camera_speed must be finite and nonnegative")
        self._camera_speed = value

    def is_reset_requested(self) -> bool:
        """Return whether an episode reset was requested without clearing the flag."""
        return self._reset_requested

    def consume_reset_request(self) -> bool:
        """Return whether an episode reset was requested and clear the flag."""
        requested = self._reset_requested
        self._reset_requested = False
        return requested

    def _patch_viewer_panel(self) -> None:
        """Replace Newton's left panel with an IsaacLab-oriented layout.

        Section order:

        1. **Simulation** (open) — physics backend, model info, playback and environment controls.
        2. **Live Plots** (closed) — injected when :meth:`~NewtonGLVisualizer.add_live_plots`
           is called.
        3. **Model Overlays** and **Visualization Markers** (closed) — debug visibility controls.
        4. **Rendering Options** (open) — VSync, the renderer and camera source, and renderer-specific options.
        5. **Controls** (closed) — camera keyboard reference.
        6. **Selection API** (closed) — Newton's selection panel.

        The top-level Newton ``Pause / Step`` row is suppressed; pause/resume is
        handled by the IsaacLab controls inside **Simulation**.
        """
        import newton as nt

        gui = self.gui

        def _render_left_panel(_g=gui):
            if not _g.is_available:
                return

            viewer = _g._viewer
            imgui = _g.ui.imgui
            io = _g.ui.io
            s = _g.ui.dpi_scale
            nav_highlight_color = _g.ui.get_theme_color(imgui.Col_.nav_cursor, (1.0, 1.0, 1.0, 1.0))

            imgui.set_next_window_pos(imgui.ImVec2(10 * s, 10 * s), imgui.Cond_.first_use_ever)
            imgui.set_next_window_size(
                imgui.ImVec2(363 * s, io.display_size[1] - 20 * s),
                imgui.Cond_.first_use_ever,
            )
            panel_h = io.display_size[1] - 20 * s
            imgui.set_next_window_size_constraints(
                imgui.ImVec2(160 * s, panel_h),
                imgui.ImVec2(io.display_size[0], panel_h),
            )

            if not imgui.begin(f"Newton Viewer v{nt.__version__}"):
                imgui.end()
                return

            imgui.separator()

            # Layers panel callback (ViewerGL built-in, only shown with >1 layer).
            for callback in _g._ui_callbacks.get("panel", []):
                callback(imgui)

            # --- Simulation -------------------------------------------------
            imgui.set_next_item_open(True, imgui.Cond_.appearing)
            if imgui.collapsing_header("Simulation"):
                imgui.separator()
                imgui.text(f"Physics: {viewer._backend_display}")
                if viewer.model is not None:
                    axis_names = ["X", "Y", "Z"]
                    imgui.text(f"Up Axis: {axis_names[viewer.model.up_axis]}")
                    gravity = viewer._metadata["gravity"]
                    imgui.text(f"Gravity: ({gravity[0]:.2f}, {gravity[1]:.2f}, {gravity[2]:.2f})")
                imgui.separator()
                for callback in _g._ui_callbacks.get("side", []):
                    callback(imgui)
                if viewer._has_environment_controls():
                    viewer._render_environment_controls(imgui)

            # --- Live Plots -------------------------------------------------
            live_plots_cb = viewer._live_plots_callback
            if live_plots_cb is not None:
                live_plots_cb(imgui)

            # --- Model overlays ---------------------------------------------
            if viewer.model is not None:
                imgui.set_next_item_open(False, imgui.Cond_.appearing)
                if imgui.collapsing_header("Model Overlays"):
                    imgui.separator()
                    if viewer._fullscreen_image_active and not viewer.image_matches_camera:
                        imgui.text_disabled("OpenGL only")
                        hover_tooltip(
                            imgui, "Switch the Renderer to OpenGL to draw joints, contacts, and other overlays"
                        )
                    elif viewer.image_matches_camera:
                        viewer._draw_model_overlays(imgui, rtx=True)
                        imgui.text_disabled("Collision, visual, edges, and wireframes: OpenGL only")
                        hud_note(imgui, "Note: with RTX on, this also affects RTX sensor cameras.")
                    else:
                        viewer._draw_model_overlays(imgui)
            if viewer.marker_groups:
                imgui.set_next_item_open(False, imgui.Cond_.appearing)
                if imgui.collapsing_header("Visualization Markers"):
                    viewer._draw_marker_controls(imgui)

            # --- Rendering Options ------------------------------------------
            imgui.set_next_item_open(True, imgui.Cond_.appearing)
            if imgui.collapsing_header("Rendering Options"):
                imgui.separator()
                _c, viewer.vsync = imgui.checkbox("VSync", viewer.vsync)
                if viewer._view_controls is not None:
                    # these controls draw the rendering callbacks in their Lighting group
                    viewer._view_controls(imgui)
                else:
                    for callback in _g._ui_callbacks.get("rendering", []):
                        callback(imgui)

            # --- Controls ---------------------------------------------------
            imgui.set_next_item_open(False, imgui.Cond_.appearing)
            if imgui.collapsing_header("Controls"):
                imgui.separator()
                sections = viewer._shortcut_sections()
                for title, lines in sections:
                    if not lines:
                        continue
                    imgui.push_style_color(imgui.Col_.text, imgui.ImVec4(*nav_highlight_color))
                    imgui.text(title)
                    imgui.pop_style_color()
                    for line in lines:
                        imgui.text(line)
                    imgui.spacing()

            # --- Selection API ----------------------------------------------
            _g._render_selection_panel()

            imgui.end()

        gui._render_left_panel = _render_left_panel

    def _has_environment_controls(self) -> bool:
        """Return whether more than one environment can be shown, so the Environments section is useful."""
        owner = self._owner
        return owner is not None and owner.visible_env_limit > 1

    def _render_environment_controls(self, imgui) -> None:
        """Render the visible-environment count slider."""
        owner = self._owner
        imgui.text("Visible Envs")
        following = owner.tracking_env_only
        if following:
            imgui.begin_disabled()
        # Every change rebuilds the viewer's shape batches, so a drag applies the count once, when the slider is
        # released, and shows the dragged value until then.
        shown = self._pending_env_count if self._pending_env_count is not None else owner.visible_env_count
        changed, new_count = imgui.slider_int("##VisibleEnvs", shown, 1, owner.visible_env_limit)
        if following:
            imgui.end_disabled()
            imgui.text_disabled("Showing only the tracking camera's env")
            self._pending_env_count = None
            return
        if changed:
            self._pending_env_count = new_count
        if imgui.is_item_deactivated_after_edit() and self._pending_env_count is not None:
            if self._pending_env_count != owner.visible_env_count:
                owner.set_visible_env_count(self._pending_env_count)
            self._pending_env_count = None
        if imgui.is_item_hovered():
            imgui.set_tooltip("Number of environments drawn in the viewer; simulation is unaffected")
        if getattr(owner, "rtx_rendering", False):
            hud_note(imgui, "Note: visible envs also affects RTX sensor cameras.")

    def _draw_marker_controls(self, imgui) -> None:
        """Draw one toggle per visualization marker group the task registers."""
        groups = list(self.marker_groups)
        if (
            getattr(self._owner, "rtx_view_index", None) is not None
        ):  # OVRTX draws the markers as prims of the shared scene
            hud_note(imgui, "Note: with RTX on, markers also show in RTX sensor cameras.")
        if not groups:
            imgui.text_disabled("This task registers no visualization markers")
            hover_tooltip(
                imgui, "Markers such as velocity-command arrows appear when a task enables debug visualization"
            )
            return
        for marker in groups:
            name = marker.cfg.prim_path.rsplit("/", 1)[-1].replace("_", " ")
            changed, visible = imgui.checkbox(f"Show {name}##{id(marker)}", marker.is_visible())
            hover_tooltip(imgui, marker_tooltip(marker.cfg.prim_path))
            if changed:
                marker.set_visibility(visible)
        if len(groups) > 1:
            if imgui.button("Show All##markers"):
                for marker in groups:
                    marker.set_visibility(True)
            hover_tooltip(imgui, "Show every marker group")
            imgui.same_line()
            if imgui.button("Hide All##markers"):
                for marker in groups:
                    marker.set_visibility(False)
            hover_tooltip(imgui, "Hide every marker group")

    def _draw_model_overlays(self, imgui, rtx: bool = False) -> None:
        """Draw Newton's per-overlay toggles; the OVRTX view draws only the line and arrow overlays."""
        renderer = self.renderer

        def tip(text: str) -> None:
            hover_tooltip(imgui, text)

        _c, self.show_joints = imgui.checkbox("Show Joints", self.show_joints)
        tip("Draw the model's joints")
        if self.show_joints:
            _, renderer.joint_scale = imgui.slider_float("Joint Scale", renderer.joint_scale, 0.25, 5.0)
            tip("Size of the joint drawings")
        _contacts_available = self._contacts_available
        self.show_contacts = _imgui_optional_checkbox(
            imgui,
            "Show Contacts",
            self.show_contacts,
            _contacts_available,
            "No contact sensors in this environment",
            "Draw contacts as arrows",
        )
        if self.show_contacts and _contacts_available:
            _, renderer.arrow_length_scale = imgui.slider_float(
                "Contact Length", renderer.arrow_length_scale, 0.25, 5.0
            )
            tip("Length of the contact arrows")
            _, renderer.arrow_scale = imgui.slider_float("Contact Width", renderer.arrow_scale, 0.25, 5.0)
            tip("Width of the contact arrows")
        _lidar_available = (not rtx) and self._lidar_available
        self.show_lidar_hits = _imgui_optional_checkbox(
            imgui,
            "Show Lidar Hits",
            self.show_lidar_hits,
            _lidar_available,
            "OpenGL only" if rtx else "No lidar sensors in this environment",
            "Copy and draw lidar hits",
        )
        _model = self.model
        _has_particles = _model.particle_count > 0
        _has_springs = _model.spring_count > 0
        if rtx:
            self.show_springs = _imgui_optional_checkbox(
                imgui,
                "Show Springs",
                self.show_springs,
                _has_springs,
                "No spring constraints in this environment",
                "Draw spring constraints",
            )
            _c, self.show_com = imgui.checkbox("Show Center of Mass", self.show_com)
            tip("Draw each body's center of mass")
            _c, self.show_inertia_boxes = imgui.checkbox("Show Inertia Boxes", self.show_inertia_boxes)
            tip("Draw each body's inertia as a box")
            return
        _has_cloth = _model.tri_count > 0
        self.show_particles = _imgui_optional_checkbox(
            imgui,
            "Show Particles",
            self.show_particles,
            _has_particles,
            "No particle bodies in this environment",
            "Draw simulation particles",
        )
        self.show_springs = _imgui_optional_checkbox(
            imgui,
            "Show Springs",
            self.show_springs,
            _has_springs,
            "No spring constraints in this environment",
            "Draw spring constraints",
        )
        _c, self.show_com = imgui.checkbox("Show Center of Mass", self.show_com)
        tip("Draw each body's center of mass")
        if self.show_com:
            _, renderer.com_scale = imgui.slider_float("COM Scale", renderer.com_scale, 0.25, 5.0)
            tip("Size of the center-of-mass markers")
        self.show_triangles = _imgui_optional_checkbox(
            imgui,
            "Show Cloth",
            self.show_triangles,
            _has_cloth,
            "No cloth/triangle meshes in this environment",
            "Draw cloth and triangle meshes",
        )
        _c, self.show_collision = imgui.checkbox("Show Collision", self.show_collision)
        tip("Draw collision shapes")
        _c, renderer.draw_edges = imgui.checkbox("Show Edges", renderer.draw_edges)
        tip("Draw mesh edges")
        _sdf_labels = ["Off", "Margin", "Margin + Gap"]
        _, new_sdf_idx = imgui.combo("Gap + Margin", int(self.sdf_margin_mode), _sdf_labels)
        tip("Draw the collision margin, and optionally the gap, around shapes")
        self.sdf_margin_mode = self.SDFMarginMode(new_sdf_idx)
        if self.sdf_margin_mode != self.SDFMarginMode.OFF:
            _, renderer.wireframe_line_width = imgui.slider_float(
                "Wireframe Width (px)", renderer.wireframe_line_width, 0.5, 5.0
            )
            tip("Line width of the margin and gap drawings")
        _c, self.show_visual = imgui.checkbox("Show Visual", self.show_visual)
        tip("Draw the visual meshes")
        _c, self.show_inertia_boxes = imgui.checkbox("Show Inertia Boxes", self.show_inertia_boxes)
        tip("Draw each body's inertia as a box")

    def _shortcut_sections(self) -> list[tuple[str, list[str]]]:
        """Return the keyboard and mouse reference as ``(title, lines)`` sections; empty ones are skipped by callers."""
        picking = self.picking_enabled and (not self._fullscreen_image_active or self.image_matches_camera)
        sections = [
            (
                "Camera",
                [
                    "WASD - Move",
                    "Shift + WASD - Move 2x faster",
                    "QE - Up / down",
                    "Left Click - Look around",
                    "Middle Click - Orbit",
                    "Shift + Middle Click - Pan",
                    "Ctrl + Middle Click - Dolly",
                    "Scroll - Dolly",
                    "Ctrl + Scroll - FOV zoom",
                    "F - Frame the model",
                ],
            ),
            (
                "Objects",
                ["Right Click - Pick and drag"] if picking else [],
            ),
            (
                "Playback",
                [
                    "Space - Pause / resume rendering",
                    ". - Step a frame (rendering paused)",
                ],
            ),
            ("Window", ["H - Show / hide the UI"]),
        ]
        return sections

    @property
    def uses_workspace(self) -> bool:
        """Whether Newton's docked workspace (not the legacy sidebar) is the active GUI."""
        return self.gui is not None and self.gui.workspace_enabled

    def _install_layout_before_first_draw(self, gui) -> None:
        """Create Newton's workspace, which it otherwise creates while drawing, so the first frame has our layout.

        A narrow window never draws the right pane, so the layout cannot wait for a callback in that pane.
        """
        render_ui = gui._render_ui

        def render_with_layout():
            if gui.workspace is None and gui.is_available:
                from newton._src.viewer.gui.workspace import ViewerWorkspace  # noqa: PLC0415

                gui.workspace = ViewerWorkspace(gui)
                self._install_workspace_layout(gui.workspace)
            render_ui()

        gui._render_ui = render_with_layout

    def _install_workspace_layout(self, ws) -> None:
        """Put the whole workspace in one right-hand panel with three tabs.

        **Controls** (selected first) holds the Isaac Lab cards, **Scene** the scene tree with Properties and Newton's
        Environment group (up axis, gravity, and wind) below it, and **Live Plots** the plots. The left pane is hidden,
        which gives the viewport its width. Newton's Solver tab is not shown. Selecting an object in the viewport
        switches to **Scene** so its Properties show. Newton draws the right pane with its ``_inspector``, so this
        replaces that with a panel built from Newton's own panel methods. It also keeps the docked Plots window closed.

        Newton leaves the right pane out of a narrow window, so the panel moves to the left pane there. Its timeline bar
        is hidden: playback and single steps need a loop that asks the viewer when to step, which Isaac Lab's does not.
        """
        if getattr(ws, "_isaaclab_layout", False):
            return
        ws._isaaclab_layout = True
        needed = (
            "_explorer", "_inspector", "_custom_callbacks", "_custom_tab_shown", "_properties", "_environment",
            "_set_history", "_window", "draw", "dockspace", "widgets",
        )  # fmt: skip
        missing = [name for name in needed if not hasattr(ws, name)]
        if missing or not hasattr(ws.dockspace, "plots_name"):
            # Newton renamed part of the workspace; keep its own layout rather than fail while drawing.
            logger.warning(
                "[NewtonViewerGL] Workspace layout not installed; Newton has no %s.", missing or "plots_name"
            )
            return
        dockspace, widgets, plot_logger = ws.dockspace, ws.widgets, ws.viewer._plot_logger
        explorer, dock_draw = ws._explorer, dockspace.draw

        def draw_scene():
            imgui = ws.gui.ui.imgui
            height = imgui.get_content_region_avail().y
            if imgui.begin_child("##panel_scene", imgui.ImVec2(0, height * 0.55)):
                explorer()
            imgui.end_child()
            if imgui.begin_child("##panel_properties", imgui.ImVec2(0, 0)):
                imgui.separator_text("Properties")
                ws._properties()
                ws._environment()
            imgui.end_child()

        def draw_panel():
            imgui = ws.gui.ui.imgui
            if not imgui.begin_tab_bar("##panel_tabs"):
                return
            callbacks = ws._custom_callbacks()
            focus = bool(callbacks) and not ws._custom_tab_shown
            ws._custom_tab_shown |= focus
            if (
                callbacks
                and widgets.tab_item("Controls", accent=True, flags=imgui.TabItemFlags_.set_selected if focus else 0)[0]
            ):
                for callback in callbacks:
                    callback(imgui)
                imgui.end_tab_item()
            # A pick in the viewport (or a jump from elsewhere) raises this flag; show the object's Properties.
            show_scene = imgui.TabItemFlags_.set_selected if getattr(ws, "_focus_properties", False) else 0
            if widgets.tab_item("Scene", flags=show_scene)[0]:
                ws._focus_properties = False
                draw_scene()
                imgui.end_tab_item()
            if (plot_logger._scalar_buffers or plot_logger._array_buffers) and widgets.tab_item("Live Plots")[0]:
                ws.gui.ui.draw_section("Plots", lambda: self._draw_workspace_plots(imgui))
                imgui.end_tab_item()
            imgui.end_tab_bar()

        def draw_dockspace(rect):
            dockspace._open[dockspace.plots_name] = False
            return dock_draw(rect)

        def draw_left_pane():
            if narrow:
                draw_panel()
            else:
                explorer()

        def draw_workspace():
            nonlocal narrow
            was_narrow, narrow = narrow, ws.gui.ui.imgui.get_io().display_size[0] <= _NARROW_WINDOW * ws.widgets.scale
            if narrow != was_narrow:
                ws.show_left = narrow
            height, TimelineView.compact_height = TimelineView.compact_height, 0  # no space for the hidden bar
            try:
                draw()
            finally:
                TimelineView.compact_height = height

        def draw_window(name, *args, **kwargs):
            return window(name, *args, **kwargs) and name != "##workspace_timeline"

        from newton._src.viewer.gui.timeline import TimelineView  # noqa: PLC0415

        narrow, draw, window = False, ws.draw, ws._window
        ws._set_history(None)
        ws._set_history = lambda history: None  # without a history, Newton binds no timeline and records no frames
        ws._inspector, ws._explorer = draw_panel, draw_left_pane
        ws.draw, ws._window = draw_workspace, draw_window
        ws.show_left = False
        dockspace.draw = draw_dockspace

    def _plot_signals(self, imgui, plot_id: str, title: str, signals: list[tuple[str, str]], y_label: str) -> None:
        """Draw one graph with a line per ``(legend label, logged name)`` and a closed-by-default legend."""
        plots, implot = self._plot_logger, self._implot
        scale = self.gui.ui.dpi_scale
        size = imgui.ImVec2(-1, _PLOT_HEIGHT * scale)
        if not implot.begin_plot(f"##{plot_id}", size, implot.Flags_.no_legend.value):
            return
        auto = implot.AxisFlags_.auto_fit.value
        implot.setup_axes("", y_label, auto, auto)
        implot.setup_finish()
        colors = []
        for label, name in signals:
            array = plots._scalar_arrays.get(name)
            if array is None:
                history = plots._scalar_buffers[name]
                array = np.full(plots._plot_history_size, np.nan, dtype=np.float32)
                array[len(array) - len(history) :] = history
                plots._scalar_arrays[name] = array
            implot.plot_line(label, array)
            colors.append(implot.get_last_item_color())
        implot.end_plot()
        # A lone line is named by its section header; several lines get a legend that stays closed until
        # asked for, since one row per line would eat the vertical space the graph needs.
        if len(signals) > 1 and imgui.tree_node(f"{title} Legend###legend/{plot_id}"):
            swatch, gap = 10 * scale, 14 * scale
            used = 0.0
            for i, ((label, _), color) in enumerate(zip(signals, colors)):
                width = swatch + 4 * scale + imgui.calc_text_size(label).x + gap
                if i and used + width <= imgui.get_content_region_avail().x:
                    imgui.same_line()
                else:
                    used = 0.0
                imgui.color_button(
                    f"##swatch/{plot_id}/{i}",
                    color,
                    imgui.ColorEditFlags_.no_tooltip.value | imgui.ColorEditFlags_.no_drag_drop.value,
                    imgui.ImVec2(swatch, swatch),
                )
                imgui.same_line(0, 4 * scale)
                imgui.text(label)
                used += width
            imgui.tree_pop()

    def _draw_workspace_plots(self, imgui) -> None:
        """Draw the Live Plots tab: a sub-panel per manager, vector components sharing one graph.

        Reward and termination terms share a unit, so those panels start with one combined graph.
        """
        plots = self._plot_logger
        if self._implot is None:
            plots.draw_content(self.gui.ui)
            return
        sections: dict[str, dict[str, list[str]]] = {}
        for name in plots._scalar_buffers:
            base, bracket, component = name.rpartition("[")
            if not bracket or not component.endswith("]") or not component[:-1].isdigit():
                base = name
            sections.setdefault(base.partition("/")[0], {}).setdefault(base, []).append(name)
        order = list(_PLOT_SECTION_TITLES)
        for manager in sorted(sections, key=lambda m: order.index(m) if m in order else len(order)):
            terms = sections[manager]
            title = _PLOT_SECTION_TITLES.get(manager, manager.replace("_", " ").title())
            imgui.set_next_item_open(False, imgui.Cond_.appearing)
            shown = imgui.collapsing_header(f"{title} ({len(terms)})###plots/{manager}")
            hover_tooltip(imgui, _PLOT_X_AXIS_NOTE)
            if not shown:
                continue
            combined = manager in _PLOT_COMBINED and len(terms) > 1
            if combined:
                signals = [(name[len(manager) + 1 :], name) for names in terms.values() for name in names]
                self._plot_signals(imgui, f"{manager}/all", title, signals, _PLOT_Y_LABELS[manager])
            per_term = not combined or imgui.tree_node(f"Per Term Plots###plots/{manager}/terms")
            if not per_term:
                continue
            for base, names in terms.items():
                label = base.rsplit("/", 1)[-1]
                imgui.set_next_item_open(False, imgui.Cond_.appearing)
                shown = imgui.collapsing_header(f"{label}###plots/{base}")
                if self._live_plot_tooltip_fn is not None:
                    hover_tooltip(imgui, f"{self._live_plot_tooltip_fn(base)}\n{_PLOT_X_AXIS_NOTE}")
                if shown:
                    y_label = _PLOT_Y_LABELS.get(base, _PLOT_Y_LABELS.get(manager, "Value"))
                    self._plot_signals(
                        imgui, base, label, [(name[len(base) :] or label, name) for name in names], y_label
                    )
            if combined:
                imgui.tree_pop()
        width = imgui.get_content_region_avail().x
        for name, array in plots._array_buffers.items():
            if imgui.collapsing_header(name):
                plots._render_array_heatmap(imgui, name, array, width - 20, dpi_scale=self.gui.ui.dpi_scale)

    def draw_sky_and_shadow_toggles(self, imgui) -> None:
        """Draw the sky and shadow toggles, which the workspace otherwise has only in the viewport's display menu."""
        for name, label in (("draw_sky", "Sky"), ("draw_shadows", "Shadows")):
            self._edit_display_option(self.renderer, name, imgui.checkbox, label)
            imgui.same_line()
        imgui.new_line()

    def _ui_populate_rendering_panel(self, imgui) -> None:
        """Draw Newton's color options, naming the lower sky color for what it changes."""
        if self.gui is None or not self.gui.workspace_enabled:
            super()._ui_populate_rendering_panel(imgui)
            return
        for name, label, tip in (
            ("_light_color", "Light Color", "Color of the light on the scene"),
            ("sky_upper", "Sky Color", "Color of the upper sky"),
            ("sky_lower", "Horizon Color", "Color of the lower sky, and of the fog that hides distant objects"),
        ):
            self._edit_display_option(self.renderer, name, lambda text, color: _edit_color(imgui, text, color), label)
            hover_tooltip(imgui, tip)

    def _draw_overlay_toggles(self, imgui) -> None:
        """Draw the model overlay toggles (joints, contacts, COM and so on), as the old sidebar did.

        Newton's own copies live in the viewport's Guides menu, which is easy to miss.
        """
        if self._fullscreen_image_active and not self.image_matches_camera:
            imgui.text_disabled("OpenGL only")
            hover_tooltip(imgui, "Switch the Renderer to OpenGL to draw joints, contacts, and other overlays")
        elif self.image_matches_camera:
            self._draw_model_overlays(imgui, rtx=True)
            imgui.text_disabled("Collision, visual, edges, and wireframes: OpenGL only")
            hud_note(imgui, "Note: with RTX on, this also affects RTX sensor cameras.")
        else:
            self._draw_model_overlays(imgui)

    def _draw_workspace_controls(self, imgui) -> None:
        """Draw the Isaac Lab sections in the Controls tab of Newton's docked workspace."""
        widgets = self.gui.workspace.widgets
        with widgets.group("Simulation") as opened:
            hover_tooltip(imgui, "Pause, resume, or reset the simulation")
            if opened:
                imgui.text_disabled(f"Physics: {self._backend_display}")
                imgui.push_item_width(-1)
                self._render_training_controls(imgui, full_width=True)
                if self._has_environment_controls():
                    self._render_environment_controls(imgui)
                imgui.pop_item_width()
        for title, draw in self._view_sections:
            with widgets.group(title) as opened:
                hover_tooltip(imgui, _VIEW_SECTION_TIPS.get(title, ""))
                if opened:
                    imgui.push_item_width(-110 * widgets.scale)  # leave room for the label after each field
                    draw(imgui)
                    imgui.pop_item_width()
        if self.model is not None or self.marker_groups:
            with widgets.group("Debug Visuals", default_open=False) as opened:
                hover_tooltip(imgui, "Task markers, and physics overlays such as joints, contacts and centers of mass")
                if opened:
                    if self.marker_groups:
                        imgui.separator_text("Task Markers")
                        self._draw_marker_controls(imgui)
                    if self.model is not None:
                        imgui.separator_text("Physics Overlays")
                        self._draw_overlay_toggles(imgui)
        owner = self._owner
        if owner is not None:
            with widgets.group("Recording", default_open=False) as opened:
                hover_tooltip(imgui, "Record a video or take a screenshot of the window, with or without the HUD")
                if opened:
                    if owner._recording_card is None:
                        owner._recording_card = NewtonRecordingCard(owner)
                    owner._recording_card.draw(imgui)
        # Newton's articulation Selection API; the legacy sidebar drew it, and the workspace has no copy.
        # The panel draws its own plain header, so the card replaces it while the body draws.
        with widgets.group("Selection API", default_open=False) as opened:
            hover_tooltip(imgui, "Select articulations by name pattern and inspect their joints, links, and attributes")
            if opened:
                draw_header, set_next_open = imgui.collapsing_header, imgui.set_next_item_open
                skipped = set()

                def outer_header_open(*args, **kwargs):
                    if "header" not in skipped:  # only the panel's own header is forced open
                        skipped.add("header")
                        return True
                    return draw_header(*args, **kwargs)

                def outer_header_stay(*args, **kwargs):
                    if "open" not in skipped:
                        skipped.add("open")
                        return None
                    return set_next_open(*args, **kwargs)

                imgui.collapsing_header, imgui.set_next_item_open = outer_header_open, outer_header_stay
                try:
                    self.gui._render_selection_panel()
                finally:
                    imgui.collapsing_header, imgui.set_next_item_open = draw_header, set_next_open
        with widgets.group("Key Bindings", default_open=False) as opened:
            hover_tooltip(imgui, "What each camera, keyboard, and mouse control does")
            if opened:
                for title, lines in self._shortcut_sections():
                    if not lines:
                        continue
                    imgui.push_style_color(imgui.Col_.text, imgui.ImVec4(*widgets.accent))
                    imgui.text(title)
                    imgui.pop_style_color()
                    for line in lines:
                        imgui.text_disabled(line)

    @staticmethod
    def _tinted_button(imgui, label: str, size: tuple, rgb: tuple[float, float, float] | None) -> bool:
        """Draw a button, tinted with ``rgb`` (lighter on hover and press) when one is given."""
        if rgb is None:
            return imgui.button(label, *size)
        for color, lift in (
            (imgui.Col_.button, 0.0),
            (imgui.Col_.button_hovered, 0.08),
            (imgui.Col_.button_active, 0.16),
        ):
            imgui.push_style_color(color, imgui.ImVec4(*(min(1.0, c + lift) for c in rgb), 1.0))
        try:
            return imgui.button(label, *size)
        finally:
            imgui.pop_style_color(3)

    def _render_training_controls(self, imgui, full_width: bool = False):
        """Render the Isaac Lab playback controls inside the Simulation section.

        ``full_width`` is the docked workspace's styling: full-width buttons tinted by what they do.
        """
        size = (imgui.ImVec2(-1, 0),) if full_width else ()
        running, paused = _BUTTON_TINTS["pause"], _BUTTON_TINTS["resume"]

        pause_label = "Resume Simulation" if self._paused_training else "Pause Simulation"
        tint = (paused if self._paused_training else running) if full_width else None
        if self._tinted_button(imgui, pause_label, size, tint):
            self._paused_training = not self._paused_training
        hover_tooltip(
            imgui,
            "Stop or resume stepping the simulation. The window keeps updating",
        )

        rendering_label = "Resume Rendering" if self._paused else "Pause Rendering"
        tint = (paused if self._paused else running) if full_width else None
        if self._tinted_button(imgui, rendering_label, size, tint):
            self._paused = not self._paused
        hover_tooltip(imgui, "Freeze or resume the window image (Space). The simulation keeps running")

        if self._tinted_button(imgui, "Reset Episode", size, _BUTTON_TINTS["reset"] if full_width else None):
            self._reset_requested = True
        hover_tooltip(imgui, "Reset every environment on the next step")

    def is_training_paused(self) -> bool:
        """Return whether simulation is paused by viewer controls."""
        return self._paused_training

    def is_rendering_paused(self) -> bool:
        """Return whether rendering is paused by viewer controls.

        Mirrors ``self._paused`` directly since the Newton viewer's Space key handler toggles it
        in-place, outside the Isaac Lab "Pause Rendering" button.
        """
        return self._paused

    def request_close(self) -> None:
        """Close the window once the current frame ends."""
        self._close_requested = True

    def begin_frame(self, time: float) -> None:
        """Update mesh VAOs in their owning context because VAOs are not shared between viewers."""
        self.renderer.window.switch_to()
        super().begin_frame(time)

    def is_running(self) -> bool:
        """Track this window, independently of another window closing Pyglet's shared event loop."""
        return self.renderer.window.context is not None and (
            not self._headless or self.num_frames is None or self._frame_count < self.num_frames
        )

    def get_frame(self, target_image: wp.array | None = None, render_ui: bool = False) -> wp.array:
        """Reuse device capture storage while the native framebuffer size remains unchanged."""
        shape = (self.renderer._screen_height, self.renderer._screen_width, 3)
        if target_image is not None and target_image.shape != shape:
            target_image = None
        return super().get_frame(output=target_image, render_ui=render_ui)

    def end_frame(self) -> None:
        """Finish the frame, then close the window if :meth:`request_close` was called."""
        try:
            super().end_frame()
        finally:
            self._fullscreen_image_active = False
        if self.keyboard_frame_hook is not None:
            self.keyboard_frame_hook()
        if self._close_requested:
            self.close()

    def close(self) -> None:
        """Release context-local GL resources before closing their owning window."""
        self.renderer.window.switch_to()
        super().close()

    def log_image(self, name: str, image: wp.array | np.ndarray, *, fullscreen: bool = False) -> None:
        """Track whether the current frame replaces the perspective scene with an image."""
        super().log_image(name, image, fullscreen=fullscreen)
        if fullscreen:
            self._fullscreen_image_active = True

    def on_mouse_press(self, x, y, button, modifiers):
        """Image coordinates must not pick objects in the hidden perspective scene, unless it is the image's camera."""
        if self._fullscreen_image_active and not self.image_matches_camera:
            return
        if self._fullscreen_image_active and self.picking_enabled and self._owner is not None:
            self._last_state = (
                self._owner._update_state()
            )  # An image frame does not log state; cast against fresh poses.
        super().on_mouse_press(x, y, button, modifiers)

    def _update_camera(self, dt: float):
        """Move the camera from held keys, unless keyboard camera movement is disabled."""
        if self.camera_keys_suspended:
            return
        super()._update_camera(dt)

    def log_points(self, name, points, radii=None, colors=None, hidden=False):
        """Apply configured model-particle appearance while preserving Newton's point logging.

        The configured particle color only applies to Newton's canonical
        ``/model/particles`` point batch. User-defined point clouds retain the
        colors provided by their own ``log_points`` calls.
        """
        if name != "/model/particles" or points is None or self.particle_color is None:
            return super().log_points(name, points, radii, colors, hidden)

        color = tuple(self.particle_color)
        obj = self.objects.get(name)
        capacity = obj.num_instances if obj is not None else 0
        colors = None
        if obj is None or len(points) > capacity or self._particle_color_buffer_value != color:
            count = max(len(points), capacity)
            if (
                self._particle_color_buffer is None
                or len(self._particle_color_buffer) != count
                or self._particle_color_buffer_value != color
            ):
                self._particle_color_buffer = wp.full(count, wp.vec3(*color), dtype=wp.vec3, device=self.device)
                self._particle_color_buffer_value = color
            colors = self._particle_color_buffer
        return super().log_points(name, points, radii, colors, hidden)

    def _all_mpm_particles_active(self) -> bool:
        """Return whether an MPM model's static particle flags are all active."""
        model = self.model
        if model is None or getattr(model, "mpm", None) is None or not model.particle_count:
            return False
        if model.particle_flags is None:
            return False

        cache_key = (id(model), id(model.particle_flags), int(model.particle_count))
        if self._mpm_particle_flags_cache_key != cache_key:
            import newton as nt

            flags = model.particle_flags.numpy()[: model.particle_count]
            self._mpm_particles_all_active = bool(((flags & int(nt.ParticleFlags.ACTIVE)) != 0).all())
            self._mpm_particle_flags_cache_key = cache_key
        return self._mpm_particles_all_active

    def _log_particles(self, state):
        """Log MPM particles without per-frame active-flag compaction when all particles are active.

        Newton's base implementation stream-compacts active particles every
        frame, which costs two device-to-host reads per render. MPM particle
        flags are static, so when they are all active the compaction is skipped
        and ``state.particle_q`` is logged directly.
        """
        if not self.show_particles or not self._all_mpm_particles_active():
            super()._log_particles(state)
            return

        colors = None
        if self.model_changed and self.particle_color is None:
            colors = wp.full(shape=len(state.particle_q), value=wp.vec3(0.7, 0.6, 0.4), device=self.device)

        self.log_points(
            name="/model/particles",
            points=state.particle_q,
            radii=self.model.particle_radius,
            colors=colors,
            hidden=not self.show_particles,
        )


def _is_ovrtx(renderer_cfg) -> bool:
    """Whether a camera's renderer config selects the OVRTX renderer."""
    return getattr(renderer_cfg, "renderer_type", None) == "ovrtx"


class NewtonVisualizerBase(BaseVisualizer):
    """Own Newton resource bindings, frame cadence, and camera selection for both renderers."""

    _overlay_publisher: OverlayMeshPublisher | None = None
    _rtx_camera_path: str | None = None
    """Prim path of the viewer camera launch declared for this window; None accepts any viewer camera."""
    _rtx_arrows_pending = False
    _rtx_overlay_flags: tuple | None = None
    _rtx_visibility_limited = False
    _rtx_switch: str | None = None
    """``"requested"`` once the HUD asked for RTX and showed the wait message, ``"loading"`` until its first frame."""
    _borrowing_view = False
    """Whether an off-screen capture has swapped the displayed view, so the window controls must not act on it."""
    _hidden_warned: frozenset = frozenset()
    """Tracking views already reported as framing an environment the window does not draw."""
    _recording_card: NewtonRecordingCard | None = None
    """Recording card of the docked workspace; created when its section is first drawn."""
    _rtx_appearance: RtxAppearance | None = None

    # The OpenGL window overrides these; the standalone RTX window has no OpenGL view to switch to.
    rtx_view_index: int | None = None
    rtx_rendering: bool = False
    sensor_view_selected: bool = False
    _sensor_ui_callbacks: tuple[Callable[[Any, Camera], None], ...] = ()
    """Callbacks that draw a scene sensor's own controls in the Viewport card; see
    :meth:`register_sensor_ui_callback`."""

    _track_env_only = False
    """Whether only the selected Tracking Camera's environment is drawn."""

    def __init__(self, cfg):
        super().__init__(cfg)
        self._viewer = None
        self.backend = None
        self._runtime_headless = cfg.headless
        self._last_present_time = -math.inf
        self._last_render_step = -1
        self._last_render_generation = -1
        self._presented_capture_count = -1
        self._borrowing_view = False
        self._pending_mesh_submissions: dict[str, dict[str, Any]] = {}
        self._camera_keys_enabled = True
        self._overlay_publisher = None
        self._pose_started = False
        self._marker_revision = -1
        self._followers: dict[object, CameraFollower] = {}
        """Followers of the tracking cameras, by image view."""
        self._rtx_pose_view = None
        """Tracking Camera view that moves the OVRTX camera, or None when the free camera drives it."""
        self._tracking_defaults: dict[object, dict] = {}
        """What the task declared for each tracking camera, for Reset to Task Default."""
        self._tracking_error = ""
        self._perspective_pose: tuple | None = None
        """Last pose and focal length of the Perspective view, kept while another source is shown."""
        self._sensor_tiles: dict[object, int] = {}
        """Number of environments each multi-environment scene camera offers, by image view."""
        self._rtx_appearance: RtxAppearance | None = None
        self._rtx_appearance_failed = False
        self._sky_custom = ""
        self._sky_custom_open = False

    def initialize(self, sim: SimulationContext, *, cameras: list[PerspectiveCameraCfg | Camera]) -> None:
        """Bind camera sources and the display mode shared by both windows."""
        super().initialize(sim, cameras=cameras)
        # each perspective view renders itself, so a recorder can capture one the window does not show
        scene = self._sim.get_scene_data_provider().get_interactive_scene()
        for view in self._image_views:
            if view.camera is not None:
                continue
            if view.render is not None:
                raise ValueError("A perspective image view must have exactly one rendering owner.")
            view.render = partial(self._capture_view, view)
            source = view.cfg.source
            if self._is_tracking_view(view):
                if scene is None:
                    raise ValueError("A tracking camera needs an interactive scene to follow.")
                # fail at initialization, not on a frame: a bad env_index or track_path raises here
                self._followers[view] = follower = CameraFollower(source, scene, self._env_ids)
                self._remember_tracking_defaults(view, follower)
                if self._env_ids is not None and follower.env not in self._env_ids:
                    logger.warning(
                        "[NewtonVisualizer] A tracking camera frames environment %d, which is not among the visible "
                        "environments %s, so it will show an empty scene.",
                        follower.env,
                        list(self._env_ids),
                    )
        self._runtime_headless = self.cfg.headless or (
            sys.platform not in ("win32", "darwin") and not os.environ.get("DISPLAY")
        )
        if not self._runtime_headless:
            # pyglet sets WM_CLASS from the window caption, which ViewerGL defaults to "Newton".
            write_desktop_entry("isaaclab-newton-gl-viewer", "Newton", "Newton", _NEWTON_ICON_DIR / "icon_64.png")
        with wp.ScopedDevice(sim.device):
            self._viewer = NewtonViewerGL(
                width=self.cfg.window.size[0], height=self.cfg.window.size[1], headless=self._runtime_headless,
                metadata={
                    "num_envs": sim.get_scene_data_provider().num_envs,
                    "physics_backend": self.physics_backend,
                    "gravity": sim.cfg.gravity,
                },
                window_cfg=self.cfg.window,
                legacy_gui=False,  # Newton's docked workspace hosts the Isaac Lab controls in its Controls tab.
            )  # fmt: skip
        self._viewer.marker_groups = sim.vis_marker_registry.get_groups().values()
        self._viewer._view_controls = self._draw_streaming_view_controls
        self._viewer._view_sections = (("Viewport", self._draw_streaming_view_controls),)
        self._viewer.camera_keys_suspended = not self._camera_keys_enabled
        if not self._runtime_headless:
            # keyboard input is optional: a failure here must not stop the visualizer from starting
            try:
                self._key_event_source = NewtonKeyEventSource(self._viewer)
            except Exception:
                logger.exception("[%s] Keyboard input is unavailable", type(self).__name__)

    def log_mesh(
        self,
        name: str,
        points: wp.array[wp.vec3],
        indices: wp.array[wp.int32] | wp.array[wp.uint32],
        normals: wp.array[wp.vec3] | None = None,
        uvs: wp.array[wp.vec2] | None = None,
        texture: np.ndarray | str | None = None,
        hidden: bool = False,
        backface_culling: bool = True,
        color: tuple[float, float, float] | None = None,
        roughness: float | None = None,
        metallic: float | None = None,
        dynamic: bool = False,
        opacity: float | None = None,
    ) -> None:
        """Stage a mesh registration or update for the next Newton viewer frame.

        Newton viewers require geometry updates between ``begin_frame()`` and
        ``end_frame()``. Staging here keeps that lifecycle internal to the
        visualizer and lets callers submit meshes before :meth:`step`.

        Args:
            name: Unique viewer path for the mesh.
            points: Vertex positions [m].
            indices: Flattened triangle vertex indices.
            normals: Optional per-vertex normals.
            uvs: Optional per-vertex texture coordinates.
            texture: Optional texture path or image.
            hidden: Whether to hide the mesh.
            backface_culling: Whether to cull back-facing triangles.
            color: Optional RGB base color in ``[0, 1]``.
            roughness: Optional surface roughness in ``[0, 1]``.
            metallic: Optional surface metallic value in ``[0, 1]``.
            dynamic: Whether the mesh topology may change between updates.
            opacity: Optional surface opacity in ``[0, 1]``.

        Raises:
            RuntimeError: If the Newton viewer has not been initialized.
        """
        if not self._is_initialized or self._viewer is None:
            raise RuntimeError("Newton visualizer must be initialized before logging meshes.")
        self._pending_mesh_submissions[name] = dict(
            points=points, indices=indices, normals=normals, uvs=uvs, texture=texture,
            hidden=hidden, backface_culling=backface_culling, color=color,
            roughness=roughness, metallic=metallic, dynamic=dynamic, opacity=opacity,
        )  # fmt: skip
        renderers = self._rtx_renderers
        for renderer in renderers:
            # The OVRTX viewer camera draws its own scene, so the mesh is published there as well.
            renderer.log_mesh(
                f"Viewer_{id(self)}/{name.lstrip('/')}", points, indices, normals, uvs, texture, hidden,
                backface_culling, color, roughness, metallic, dynamic, opacity,
            )  # fmt: skip
        view = self.current_image_view
        camera = getattr(view, "camera", None)
        if renderers and camera is not None and (self.rtx_rendering or _is_ovrtx(camera.cfg.renderer_cfg)):
            # The cached RTX image predates the mesh, which matters while paused or between renders.
            view.camera._invalidate_buffers()
            view.invalidate()

    @property
    def _rtx_renderers(self) -> tuple:
        """OVRTX renderers of the viewer camera and of the scene camera the window displays; empty when neither is."""
        if self._sim is None:
            return ()
        index = getattr(self, "rtx_view_index", None)
        views = [] if index is None else [self._image_views[index]]
        current = getattr(self, "current_image_view", None)
        if current is not None and all(current is not view for view in views):
            views.append(current)
        renderers = {}
        for view in views:
            camera = getattr(view, "camera", None)
            cfg = None if camera is None else camera.cfg.renderer_cfg
            if cfg is not None and (index is not None and view is self._image_views[index] or _is_ovrtx(cfg)):
                renderer = self._sim.get_or_create_backend(cfg)
                renderers[id(renderer)] = renderer
        return tuple(renderers.values())

    @staticmethod
    def _is_tracking_view(view) -> bool:
        """Whether *view* is a tracking camera."""
        return isinstance(view.cfg.source, TrackingCameraCfg)

    def _draw_renderer_choice(self, imgui, opengl: bool, rtx: bool, tips: tuple[str, str]) -> tuple[bool, bool]:
        """Draw the Renderer row, labeled on the right like the fields around it; returns which choice was clicked."""
        label_x = imgui.get_cursor_pos_x() + imgui.calc_item_width() + imgui.get_style().item_inner_spacing.x
        clicked_opengl = imgui.radio_button("OpenGL", opengl)
        hover_tooltip(imgui, tips[0])
        imgui.same_line()
        clicked_rtx = imgui.radio_button("RTX", rtx)
        hover_tooltip(imgui, tips[1])
        imgui.same_line(label_x)
        imgui.text("Renderer")
        hover_tooltip(imgui, "How this window draws the scene. Sensors keep the renderer their own config sets")
        return clicked_opengl, clicked_rtx

    def _draw_rtx_unavailable(self, imgui) -> None:
        """Show the Renderer choice greyed out, since without the OVRTX viewer camera it cannot be made at runtime."""
        tip = "RTX adds an OVRTX camera, which costs some startup time and a little speed, so it is opt-in"
        imgui.begin_disabled()
        self._draw_renderer_choice(imgui, True, False, (tip, tip))
        imgui.end_disabled()
        hud_note(imgui, "Launch with --viz newton_rtx for RTX.")

    def _draw_streaming_view_controls(self, imgui) -> None:
        """Draw the Viewport card: the camera and its settings, then the renderer and its lighting."""
        if self._borrowing_view:  # an off-screen capture swapped the view; the window controls must not act on it
            return
        self._draw_camera_source(imgui)
        self._draw_camera_settings(imgui)
        imgui.separator()
        self._draw_renderer_controls(imgui)

    def _draw_renderer_controls(self, imgui) -> None:
        """Choose the renderer and its lighting; greyed out for a scene sensor, which neither applies to."""
        sensor = self.sensor_view_selected
        if sensor:
            imgui.begin_disabled()
        if getattr(self, "rtx_view_index", None) is not None:
            rtx_on = self.rtx_rendering
            tips = (
                "Fast rasterizer with visual overlays and markers",
                "OVRTX path-traced rendering of the scene; slower than OpenGL",
            )
            if sensor:
                tips = ("A scene sensor is drawn by its own renderer. This applies to the other cameras",) * 2
            opengl, rtx = self._draw_renderer_choice(imgui, not rtx_on and not sensor, rtx_on, tips)
            if opengl and rtx_on:
                self.set_rtx_rendering(False)
            elif rtx and not rtx_on and self._rtx_switch is None:
                # The first RTX frame blocks the window, so show the message for a frame before switching.
                self._rtx_switch = "requested"
            if self._rtx_switch is not None:
                hud_warning(imgui, "Switching to RTX. The first frame can take a while and the window may not respond.")
        elif isinstance(self, NewtonGLVisualizer):
            self._draw_rtx_unavailable(imgui)
        self._draw_lighting(imgui)
        if sensor:
            imgui.end_disabled()

    def _draw_camera_source(self, imgui) -> None:
        """Choose which declared source the window displays."""
        rtx_index = getattr(self, "rtx_view_index", None)
        # The OVRTX camera is chosen with the Renderer toggle, so the list holds only the other sources.
        indices = sorted(
            (i for i in range(len(self._image_views)) if i != rtx_index),
            key=lambda i: self._source_rank(self._image_views[i]),
        )
        labels = self._view_labels(indices)
        current = self._image_views.index(self.current_image_view)
        if current == rtx_index:  # RTX renders the free perspective source or follows a Tracking Camera.
            pose_view = self._rtx_pose_view
            current = (
                self._image_views.index(pose_view)
                if pose_view is not None
                else next(
                    (
                        i
                        for i in indices
                        if self._image_views[i].camera is None and not self._is_tracking_view(self._image_views[i])
                    ),
                    indices[0],  # No free perspective view: show the first source
                )
            )
        position = indices.index(current)
        changed, chosen = imgui.combo("Camera", position, labels)
        if changed:
            self._choose_camera_source(indices[chosen])
        hover_tooltip(imgui, "\n".join([labels[position], *self._camera_pose_lines()]))

    def _draw_camera_settings(self, imgui) -> None:
        """Show the lens and speed, then the tracking camera or sensor controls."""
        self._draw_focal_length(imgui)
        self._draw_camera_speed(imgui)
        follower = self._followers.get(self._pose_source_view())
        if follower is None and self._track_env_only:
            self._track_env_only = False  # Only a Tracking Camera can restrict the visible environments.
            self._apply_visible_worlds()
        if follower is not None:
            self._draw_tracking_camera_controls(imgui, follower)
        elif self.sensor_view_selected:
            self._draw_sensor_controls(imgui, self.current_image_view)

    def _camera_pose_lines(self) -> list[str]:
        """Describe where the window's camera is; empty for a sensor, which draws its own image."""
        camera = getattr(self._viewer, "camera", None)
        if camera is None or self.sensor_view_selected:
            return []
        pos = camera.pos
        return [
            f"Position: ({pos[0]:.2f}, {pos[1]:.2f}, {pos[2]:.2f}) m",
            f"Rotation: pitch {camera.pitch:.1f}, yaw {camera.yaw:.1f} deg",
            f"Vertical FOV: {camera.fov:.1f} deg",
        ]

    def _rtx_appearance_controller(self) -> RtxAppearance | None:
        """Create the OVRTX appearance controller on first use.

        Returns:
            The controller. None until the viewer camera has a rendered frame, or if the controller cannot be created.
        """
        if self._rtx_appearance is None and not self._rtx_appearance_failed:
            view = self._rtx_view()
            try:
                camera = view.camera
                renderer = self._sim.get_or_create_backend(camera.cfg.renderer_cfg)
                paths = renderer.ready_render_product_paths(camera._render_data)
                if not paths:
                    # The viewer camera shares the OVRTX engine. Until a frame renders, a failed frame can move it to a
                    # new render product, and the controller would keep writing to the old one without an error.
                    return None
                # The viewer camera has one view, so it has one render product. The unpacking fails if it has more,
                # because the controls would change only the first one.
                (product_path,) = paths
                self._rtx_appearance = RtxAppearance(
                    self._sim.stage,
                    renderer,
                    product_path,
                    camera.cfg.background_color,
                )
            except Exception:
                logger.exception("[NewtonVisualizer] The OVRTX appearance controls are unavailable.")
                self._rtx_appearance_failed = True
        return self._rtx_appearance

    def _draw_lighting(self, imgui) -> None:
        """Draw the Lighting group of the active renderer. Both share one id, so it stays open across a switch."""
        if self.rtx_rendering:
            if imgui.tree_node("RTX Lighting###lighting"):
                hud_note(imgui, "Note: this also affects RTX sensor cameras.")
                self._draw_rtx_lighting(imgui)
                imgui.tree_pop()
            return
        gui = self._viewer.gui
        callbacks = gui._ui_callbacks.get("rendering") if gui is not None else None
        if callbacks and imgui.tree_node("OpenGL Lighting###lighting"):
            opengl = isinstance(self, NewtonGLVisualizer)
            if opengl and gui.workspace_enabled:  # the sidebar's callback has its own
                self._viewer.draw_sky_and_shadow_toggles(imgui)
            for callback in callbacks:
                callback(imgui)
            if opengl:
                if imgui.button("Reset##opengl_lighting"):
                    self._reset_lighting()
                hover_tooltip(imgui, "Return to the lighting and sky this visualizer was configured with")
            imgui.tree_pop()

    def _draw_rtx_lighting(self, imgui) -> None:
        """Draw the lights the OVRTX view supports, one group per type."""
        appearance = self._rtx_appearance_controller()
        if appearance is None or not appearance.available:
            imgui.text_disabled("Not available for this renderer")
            return
        edited = appearance.poll()

        def tip(text: str) -> None:
            hover_tooltip(imgui, text)

        def light_changed(changed: bool) -> bool:
            return appearance.apply_lights() if changed else False

        def intensity(label: str, value: float, high: float) -> tuple[bool, float]:
            return imgui.slider_float(label, value, 0.0, high, "%.0f", imgui.SliderFlags_.logarithmic)

        if appearance.lights:
            changed, appearance.scene_enabled = imgui.checkbox("Scene Lights", appearance.scene_enabled)
            tip("The lights the scene authored")
            edited |= light_changed(changed)
            if appearance.scene_enabled:
                imgui.indent()
                changed, appearance.scene_scale = imgui.slider_float(
                    "Intensity##scene", appearance.scene_scale, 0.0, 3.0, "%.2fx"
                )
                tip("Intensity relative to what the scene authored")
                edited |= light_changed(changed)
                changed, tint = imgui.color_edit3("Color##scene", list(appearance.scene_tint))
                tip("Tints the scene's lights; white keeps the colors the scene authored")
                if changed:
                    appearance.scene_tint = tuple(float(c) for c in tint)
                edited |= light_changed(changed)
                imgui.unindent()
        else:
            imgui.text_disabled("This scene has no lights of its own")

        changed, appearance.dome_enabled = imgui.checkbox("Dome Light", appearance.dome_enabled)
        tip("Soft light from a sky all around the scene, and the sky behind it. Off by default")
        edited |= light_changed(changed)
        if appearance.dome_enabled:
            imgui.indent()
            changed, appearance.dome_intensity = intensity("Intensity##dome", appearance.dome_intensity, 10000.0)
            tip("Brightness of the dome light")
            edited |= light_changed(changed)
            changed, color = imgui.color_edit3("Color##dome", list(appearance.dome_color))
            tip("Color of the dome light; with a sky texture it tints the texture")
            if changed:
                appearance.dome_color = tuple(float(c) for c in color)
            edited |= light_changed(changed)
            edited |= self._draw_sky_texture(imgui, appearance)
            imgui.unindent()

        changed, appearance.sun_enabled = imgui.checkbox("Distant Light", appearance.sun_enabled)
        tip("Parallel light from one direction, like the sun, casting sharp shadows. Off by default")
        edited |= light_changed(changed)
        if appearance.sun_enabled:
            imgui.indent()
            changed, appearance.sun_intensity = intensity("Intensity##sun", appearance.sun_intensity, 20000.0)
            tip("Brightness of the distant light")
            edited |= light_changed(changed)
            changed, color = imgui.color_edit3("Color##sun", list(appearance.sun_color))
            tip("Color of the distant light")
            if changed:
                appearance.sun_color = tuple(float(c) for c in color)
            edited |= light_changed(changed)
            changed, appearance.sun_angle = imgui.slider_float("Angle", appearance.sun_angle, 0.0, 10.0, "%.1f deg")
            tip("Apparent size of the light; larger values give softer shadow edges")
            edited |= light_changed(changed)
            changed, appearance.sun_elevation = imgui.slider_float(
                "Elevation", appearance.sun_elevation, 5.0, 90.0, "%.0f deg"
            )
            tip("Height of the light above the horizon; 90 is straight down")
            edited |= light_changed(changed)
            changed, appearance.sun_azimuth = imgui.slider_float(
                "Azimuth", appearance.sun_azimuth, 0.0, 360.0, "%.0f deg"
            )
            tip("Direction the light comes from, around the vertical axis")
            edited |= light_changed(changed)
            imgui.unindent()

        if imgui.button("Reset##rtx_appearance"):
            edited |= appearance.reset()
        tip("Return to the scene's own lights and background")
        if appearance.error:
            failed = appearance.error.startswith("Could")
            imgui.push_style_color(
                imgui.Col_.text, imgui.ImVec4(1.0, 0.35, 0.35, 1.0) if failed else imgui.ImVec4(0.8, 0.8, 0.8, 1.0)
            )
            imgui.text_wrapped(appearance.error)
            imgui.pop_style_color()
        if edited:
            self._rtx_view().invalidate()
            self._last_render_step = -1

    def _draw_sky_texture(self, imgui, appearance: RtxAppearance) -> bool:
        """Choose the dome light's sky texture from the ones tasks use, or a file; returns whether it changed."""
        names = list(SKY_TEXTURES)
        current = appearance.dome_texture
        custom = len(names) + 1
        if self._sky_custom_open:  # Stays selected until a listed sky is chosen, since the file is set only on Load.
            index = custom
        elif not current:
            index = 0
        elif current in SKY_TEXTURES.values():
            index = names.index(next(n for n in names if SKY_TEXTURES[n] == current)) + 1
        else:
            index = custom
        changed, chosen = imgui.combo("Sky", index, ["None", *names, "Custom File..."])
        hover_tooltip(imgui, "Wrap a panoramic HDR image around the scene as its sky")
        edited = False
        if changed:
            self._sky_custom_open = chosen == custom
        if changed and chosen <= len(names):
            appearance.use_sky(SKY_TEXTURES[names[chosen - 1]] if chosen else "")
            edited = True
        if chosen == custom:
            _c, self._sky_custom = imgui.input_text("File##sky", self._sky_custom)
            hover_tooltip(imgui, "Path or URL of a panoramic .hdr or .exr image")
            if imgui.button("Load##sky") and self._sky_custom:
                appearance.use_sky(self._sky_custom)
        status = appearance.texture_status
        if status:  # Yellow while the sky downloads, red when it could not be loaded.
            failed = status.startswith("Could")
            imgui.text_colored(
                imgui.ImVec4(1.0, 0.35, 0.35, 1.0) if failed else imgui.ImVec4(1.0, 0.8, 0.2, 1.0), status
            )
        return edited

    def _source_rank(self, view) -> int:
        """Order the Camera list: the free Perspective, then Tracking Cameras, then scene sensors."""
        if view.camera is not None:
            return 2
        return 1 if self._is_tracking_view(view) else 0

    def register_sensor_ui_callback(self, callback: Callable[[Any, Camera], None]) -> None:
        """Draw a scene sensor's own controls in the Viewport card, below the Camera selector.

        While a scene sensor is the selected camera, ``callback`` is invoked every UI frame with the ``imgui`` module
        and that sensor, after the section's channel and environment controls. It draws only for the sensors it handles.
        """
        self._sensor_ui_callbacks = (*self._sensor_ui_callbacks, callback)

    def _draw_sensor_controls(self, imgui, view) -> None:
        """Choose which channel of a sensor is shown and which environments, then draw the sensor's own controls."""
        self._draw_sensor_channels(imgui, view)
        self._draw_sensor_envs(imgui, view)
        for callback in self._sensor_ui_callbacks:
            callback(imgui, view.camera)

    def _draw_sensor_envs(self, imgui, view) -> None:
        """Choose which environment of a sensor is shown, or tile several environments."""
        camera = view.camera
        offered = self._sensor_tiles.get(view)
        if offered is None:  # A single-instance sensor has no environment to choose.
            return
        shown = len(view.cfg.envs)
        limit = min(offered, MAX_TILED_ENVS)
        changed, count = imgui.input_int("Tiled Envs", shown)
        hover_tooltip(
            imgui, f"How many environments are shown side by side, from environment 0 (up to {limit}). 1 shows one."
        )
        if changed:
            count = max(1, min(count, limit))
            view.cfg.envs = tuple(range(count)) if count > 1 else (view.cfg.envs[0] if shown == 1 else 0,)
            self._invalidate_sensor_view(view)
        if len(view.cfg.envs) > 1:
            imgui.begin_disabled()
        env = view.cfg.envs[0] if view.cfg.envs else 0
        changed, new_env = imgui.input_int("Environment", env)
        hover_tooltip(imgui, "Environment whose camera is shown when Tiled Envs is 1")
        if len(view.cfg.envs) > 1:
            imgui.end_disabled()
        if changed and len(view.cfg.envs) == 1 and 0 <= new_env < camera.num_instances:
            view.cfg.envs = (new_env,)
            self._invalidate_sensor_view(view)

    _CHANNEL_LABELS = {"rgb": "RGB", "depth": "Depth", "normals": "Normals", "segmentation": "Segmentation"}

    def _draw_sensor_channels(self, imgui, view) -> None:
        """Choose which output of the sensor is shown, with a color scale range for depth."""
        available = display_channels(view.camera.cfg.data_types)
        if not available:
            return
        keys = frozenset(view.camera.cfg.data_types)
        options = []
        for channel in available:
            key = sensor_key_for_gt_type(channel, keys)
            # A color image that is not the plain render, such as albedo, is named by its output.
            options.append(
                (key if channel == "rgb" and key not in ("rgb", "rgba") else self._CHANNEL_LABELS[channel], (channel,))
            )
        if len(available) > 1:
            options.append(("All", available))
        current = tuple(view.cfg.channels)
        index = next((i for i, (_, channels) in enumerate(options) if channels == current), -1)
        if index < 0:
            options.append(("Custom", current))
            index = len(options) - 1
        single = len(options) == 1  # Still shown, so the output on screen is named.
        if single:
            imgui.begin_disabled()
        changed, chosen = imgui.combo("Channel", index, [label for label, _ in options])
        if single:
            imgui.end_disabled()
        hover_tooltip(
            imgui,
            "The only output this sensor provides"
            if single
            else "Which output of the sensor is shown: its color image, depth, normals, or segmentation",
        )
        if changed:
            self.set_sensor_channels(view, options[chosen][1])
        if "depth" in view.cfg.channels:
            near, far = view.cfg.depth_range
            changed, (new_near, new_far) = imgui.input_float2("Depth Range (m)", [near, far])
            hover_tooltip(imgui, "Distances mapped to the ends of the depth color scale")
            if changed and 0.0 <= new_near < new_far:
                view.cfg.depth_range = (float(new_near), float(new_far))
                self._invalidate_sensor_view(view)

    def set_sensor_channels(self, view, channels: tuple[str, ...]) -> None:
        """Show ``channels`` of a sensor view, which the sensor must provide.

        Args:
            view: Image view of a scene camera.
            channels: Display channels, such as ``("depth",)``, shown side by side.
        """
        view.cfg.channels = tuple(channels)
        self._invalidate_sensor_view(view)

    def _invalidate_sensor_view(self, view) -> None:
        view.invalidate()
        self._last_render_step = -1

    def _draw_focal_length(self, imgui) -> None:
        """Draw the focal length of the free camera or the Tracking Camera; sensors have fixed intrinsics."""
        view = self._pose_source_view()
        rtx_index = getattr(self, "rtx_view_index", None)
        rtx_view = self._image_views[rtx_index] if rtx_index is not None else None
        if view.camera is not None and view is not rtx_view:
            return
        follower = self._followers.get(view)
        source = follower.cfg if follower is not None else self.cfg  # a Tracking Camera edits the follower's copy
        changed, focal = imgui.slider_float("Focal Length", float(source.focal_length), 5.0, 64.0, "%.0f mm")
        hover_tooltip(imgui, "Lens focal length of the camera; smaller values see a wider area")
        if changed:
            source.focal_length = focal
            self._viewer.camera.fov = self._focal_length_to_vertical_fov_degrees(focal)
            view.invalidate()
            self._last_render_step = -1

    def _draw_camera_speed(self, imgui) -> None:
        """Draw the keyboard speed of the free camera; tracking cameras and sensors do not move with the keys."""
        view = self._pose_source_view()
        rtx_index = getattr(self, "rtx_view_index", None)
        rtx_view = self._image_views[rtx_index] if rtx_index is not None else None
        # The OVRTX view draws the free camera, so the keys move it although it has a camera of its own.
        if (view.camera is not None and view is not rtx_view) or self._is_tracking_view(view):
            return
        speed = float(self._viewer._camera_speed)
        changed, speed = imgui.slider_float(
            "Camera Speed", speed, 0.1, 50.0, "%.1f m/s", imgui.SliderFlags_.logarithmic
        )
        hover_tooltip(imgui, "How fast the WASD keys move the camera")
        if changed:
            self._viewer.camera_speed = speed

    def _draw_tracking_camera_controls(self, imgui, follower: CameraFollower) -> None:
        """Edit the selected Tracking Camera: what it follows, where it sits, and where it looks."""
        cfg = follower.cfg
        edited = False

        def tip(text: str) -> None:
            hover_tooltip(imgui, text)

        changed, env = imgui.input_int("Environment", follower.env)
        tip("Environment the camera follows")
        if changed and 0 <= env < self._sim.get_scene_data_provider().num_envs:
            follower.set_env(env)
            self._sync_tracked_env()
            edited = True
        asset_name, _, body_name = (cfg.track_path or "").partition("/")
        assets = ["None (fixed in environment)", *follower.asset_names()]
        changed, index = imgui.combo("Asset", assets.index(asset_name) if asset_name in assets else 0, assets)
        tip("Scene asset the camera follows. None keeps it fixed relative to the environment")
        if changed:
            edited |= self._set_tracking_path(follower, assets[index] if index else None)
        if asset_name:
            bodies = ["Root", *follower.body_names(asset_name)]
            changed, index = imgui.combo("Body", bodies.index(body_name) if body_name in bodies else 0, bodies)
            tip("Body of the asset the camera follows. Root follows the asset itself")
            if changed:
                edited |= self._set_tracking_path(follower, f"{asset_name}/{bodies[index]}" if index else asset_name)
        changed, only = imgui.checkbox("Show Only This Env", self._track_env_only)
        tip("Draw only the camera's environment, following it when the environment changes")
        if self.rtx_rendering:
            hud_note(imgui, "Note: with RTX on, this also affects RTX sensor cameras.")
        if changed:
            self._track_env_only = only
            self._apply_visible_worlds()
            edited = True
        changed, eye = imgui.input_float3("Eye (m)", list(cfg.eye))
        tip("Camera position, as an offset from the followed asset or the environment origin")
        if changed:
            cfg.eye, edited = tuple(float(v) for v in eye), True
        changed, lookat = imgui.input_float3("Look At (m)", list(cfg.lookat))
        tip("Point the camera looks at, as an offset from the followed asset or the environment origin")
        if changed:
            cfg.lookat, edited = tuple(float(v) for v in lookat), True
        if asset_name:
            changed, cfg.follow_heading = imgui.checkbox("Follow Heading", cfg.follow_heading)
            tip("Turn with the asset's heading, so the camera stays behind it and level")
            edited |= changed
            if cfg.follow_heading:
                changed, smoothing = imgui.slider_float(
                    "Smoothing", cfg.heading_smoothing_time_constant, 0.0, 2.0, "%.2f s"
                )
                tip("Heading filter time constant; larger values damp turns more but lag")
                if changed:
                    cfg.heading_smoothing_time_constant, edited = smoothing, True
        if imgui.button("Reset to Task Default"):
            edited |= self._reset_tracking_camera(follower)
        tip("Restore what the task declared for this camera")
        if self._tracking_error:
            imgui.push_style_color(imgui.Col_.text, imgui.ImVec4(1.0, 0.35, 0.35, 1.0))
            imgui.text_wrapped(self._tracking_error)
            imgui.pop_style_color()
        if edited:
            self._apply_view_pose(self._pose_source_view())  # a paused window does not move the camera by itself
            self.current_image_view.invalidate()
            self._last_render_step = -1

    def _set_tracking_path(self, follower: CameraFollower, track_path: str | None) -> bool:
        """Follow ``track_path``, reporting an unknown asset or ambiguous body instead of raising."""
        try:
            follower.set_track_path(track_path)
        except ValueError as exc:
            self._tracking_error = str(exc)
            return False
        self._tracking_error = ""
        return True

    def _reset_tracking_camera(self, follower: CameraFollower) -> bool:
        """Restore the camera's declared pose, optics, and target; returns whether anything changed."""
        defaults = self._tracking_defaults.get(self._pose_source_view())  # In RTX the Tracking view is not current.
        if defaults is None:
            return False
        cfg = follower.cfg
        cfg.eye, cfg.lookat, cfg.focal_length = defaults["eye"], defaults["lookat"], defaults["focal_length"]
        cfg.follow_heading = defaults["follow_heading"]
        cfg.heading_smoothing_time_constant = defaults["heading_smoothing_time_constant"]
        follower.set_env(defaults["env"])
        self._sync_tracked_env()
        return self._set_tracking_path(follower, defaults["track_path"]) or True

    @property
    def tracking_env_only(self) -> bool:
        """Whether only the selected Tracking Camera's environment is drawn."""
        return self._track_env_only and self._followers.get(self._pose_source_view()) is not None

    def _select_visible_env_ids(self) -> list[int] | None:
        """Return the environments to draw; the base keeps the ones it has."""
        return getattr(self, "_env_ids", None)

    def _sync_tracked_env(self) -> None:
        """Redraw the visible environments when the Tracking Camera or its environment changed what they are."""
        if self._viewer is not None and self._select_visible_env_ids() != getattr(self, "_env_ids", None):
            self._apply_visible_worlds()

    def _view_labels(self, indices: list[int] | None = None) -> list[str]:
        """Name the listed image views: a tracking view is the Tracking Camera, a free view is the Perspective."""
        views = self._image_views if indices is None else [self._image_views[i] for i in indices]
        tracking = [v for v in views if self._is_tracking_view(v)]
        labels = []
        for view in views:
            if view.camera is not None:
                labels.append(self._sensor_label(view.cfg.source, view.camera.cfg.data_types))
            elif self._is_tracking_view(view):
                labels.append(
                    "Tracking Camera" if len(tracking) == 1 else f"Tracking Camera {tracking.index(view) + 1}"
                )
            else:
                labels.append("Perspective")
        return labels

    _OUTPUT_NAMES = {
        "rgb": "RGB",
        "rgba": "RGB",
        "depth": "depth",
        "distance_to_image_plane": "depth",
        "distance_to_camera": "distance",
        "normals": "normals",
        "semantic_segmentation": "semantic seg",
        "instance_segmentation": "instance seg",
        "instance_id_segmentation_fast": "instance seg",
        "albedo": "albedo",
        "simple_shading_constant_diffuse": "shaded",
        "simple_shading_diffuse_mdl": "shaded",
        "simple_shading_full_mdl": "shaded",
    }
    """Short names of the outputs a scene camera lists in the Camera dropdown."""

    @staticmethod
    def _sensor_label(prim_path: str, data_types=()) -> str:
        """Name a scene camera by its own prim name, without the per-environment path pattern.

        The outputs follow in parentheses, such as ``Camera (depth sensor)`` or ``Camera (RGB + depth sensor)``.
        """
        names = NewtonVisualizerBase._OUTPUT_NAMES
        outputs = list(dict.fromkeys(names[key] for key in data_types if key in names))
        kind = " + ".join(outputs[:3]) + " " if outputs else ""
        return f"{prim_path.rstrip('/').rsplit('/', 1)[-1]} ({kind}sensor)"

    def _pose_source_view(self):
        """Return the view whose camera settings are shown: the one driving the OVRTX camera, or the current view."""
        if getattr(self, "rtx_rendering", False) and self._rtx_pose_view is not None:
            return self._rtx_pose_view
        return self.current_image_view

    def _choose_camera_source(self, index: int) -> None:
        """Switch the camera source; a free or Tracking Camera source keeps the OVRTX renderer when it is on."""
        view = self._image_views[index]
        if self.rtx_rendering and view.camera is None:
            followed_tracking = self._rtx_pose_view is not None
            if followed_tracking or self._is_tracking_view(view):
                self._remember_perspective_pose()
                self._rtx_pose_view = view if self._is_tracking_view(view) else None
                if self._rtx_pose_view is not None:
                    self._apply_view_pose(view)
                elif not self._restore_perspective_pose():  # back to a Perspective that was never left
                    self._apply_declared_pose(view.cfg.source)
                self.current_image_view.invalidate()
                self._sync_tracked_env()
            return  # otherwise the OVRTX camera already follows the Perspective
        self._select_camera(index)
        self._sync_tracked_env()

    def _remember_perspective_pose(self) -> None:
        """Save the Perspective's pose before another source takes over the viewer camera."""
        current = self.current_image_view
        if current is None or self._viewer is None:
            return
        # The viewer camera holds the Perspective's pose while it is shown, and while the OVRTX camera follows it
        # rather than a Tracking Camera.
        shown = current.camera is None and not self._is_tracking_view(current)
        following = self.rtx_rendering and self._rtx_pose_view is None
        if shown or (following and any(v.camera is None and not self._is_tracking_view(v) for v in self._image_views)):
            camera = self._viewer.camera
            pos = camera.pos
            self._perspective_pose = (
                (float(pos[0]), float(pos[1]), float(pos[2])),
                camera.pitch,
                camera.yaw,
                self.cfg.focal_length,
            )

    def _restore_perspective_pose(self) -> bool:
        """Put the viewer camera back where the Perspective was left; False when it was never left."""
        if self._perspective_pose is None:
            return False
        pos, pitch, yaw, focal = self._perspective_pose
        self._viewer.set_camera(PygletVec3(*pos), pitch, yaw)
        self.cfg.focal_length = focal
        self._viewer.camera.fov = self._focal_length_to_vertical_fov_degrees(focal)
        return True

    def _remember_tracking_defaults(self, view, follower: CameraFollower) -> None:
        """Keep what the task declared for a tracking *view*, which its reset control restores."""
        source = view.cfg.source
        self._tracking_defaults[view] = {
            "eye": source.eye,
            "lookat": source.lookat,
            "focal_length": source.focal_length,
            "track_path": source.track_path,
            "follow_heading": source.follow_heading,
            "heading_smoothing_time_constant": source.heading_smoothing_time_constant,
            "env": follower.env,
        }

    def _apply_view_pose(self, view) -> bool:
        """Point the viewer camera where a tracking camera looks, leaving the configured poses untouched.

        Returns:
            Whether the view had a pose yet; a view that follows an asset has none until the asset is ready.
        """
        follower = self._followers.get(view)
        if follower is None:
            return False
        try:
            pose = follower.pose(self._sim.get_physics_step_count() * self._sim.get_physics_dt())
        except ValueError as exc:  # a body that only turned out to be ambiguous once the asset was initialized
            asset_name = (follower.cfg.track_path or "").partition("/")[0]
            self._set_tracking_path(follower, asset_name or None)
            self._tracking_error = f"{exc} Following the asset's root instead."
            logger.warning("[NewtonVisualizer] %s", self._tracking_error)
            return False
        if pose is None:
            return False
        eye, target = pose
        offsets = self._viewer.world_offsets
        if offsets is not None and not getattr(self, "rtx_rendering", False):  # only OpenGL draws at the offsets
            shift = wp.to_torch(offsets)[follower.env].tolist()
            eye = tuple(a + b for a, b in zip(eye, shift))
            target = tuple(a + b for a, b in zip(target, shift))
        camera = self._viewer.camera
        camera.pos = PygletVec3(*eye)
        camera.look_at(target)
        self._viewer.set_camera(camera.pos, camera.pitch, camera.yaw)
        camera.fov = self._focal_length_to_vertical_fov_degrees(follower.cfg.focal_length)
        return True

    def _apply_declared_pose(self, source: PerspectiveCameraCfg) -> None:
        """Move the viewer camera to the pose and focal length a free Perspective source declares."""
        self.set_camera_view(source.eye, source.lookat)
        self.cfg.focal_length = source.focal_length
        self._viewer.camera.fov = self._focal_length_to_vertical_fov_degrees()

    def _release_rtx_scene(self) -> None:
        """Give the scene cameras that share the OVRTX renderer back the overlays and lights the viewer added."""
        if self._overlay_publisher is not None:
            self._overlay_publisher.hide_all(self._rtx_renderers)
        if self._rtx_appearance is not None and self._rtx_appearance.available:
            self._rtx_appearance.suspend()

    def _select_camera(self, index: int, *, keep_pose: bool = False) -> None:
        """Bind the selected source; all scene cameras retain their normal lazy-data lifecycle.

        Args:
            index: Image view to display.
            keep_pose: Continue from the viewer's current camera instead of the source's configured pose.
        """
        if getattr(self, "_pose_started", True):  # the viewer camera holds no pose of its own before the first source
            self._remember_perspective_pose()
        leaving_rtx = self.rtx_rendering and index != self.rtx_view_index
        if leaving_rtx:
            self._release_rtx_scene()
        self.current_image_view = self._image_views[index]
        if leaving_rtx:
            self._apply_rtx_visible_envs()  # restore every environment to the sensors that share the renderer
        if index != getattr(self, "rtx_view_index", None):
            self._rtx_pose_view = None
        camera = self.current_image_view.cfg.source
        self.current_image_view.invalidate()
        if isinstance(camera, PerspectiveCameraCfg):
            if isinstance(camera, TrackingCameraCfg):
                self._apply_view_pose(self.current_image_view)
            elif not keep_pose and not self._restore_perspective_pose():
                self._apply_declared_pose(camera)
        elif keep_pose:
            self._place_scene_camera_at_viewer(self.current_image_view.camera)
        else:
            sensor = self.current_image_view.camera
            intrinsics = sensor._data.intrinsic_matrices.torch[0]
            self._viewer.camera.fov = math.degrees(2 * math.atan(sensor.cfg.height / (2 * float(intrinsics[1, 1]))))
        # None makes the first navigation step copy the viewer's field of view to a scene camera.
        self._navigation_fov = (
            None if keep_pose and not isinstance(camera, PerspectiveCameraCfg) else self._viewer.camera.fov
        )
        if self._viewer.picking is not None:
            # Release an existing drag without replacing any graph-captured picking buffers.
            self._viewer.picking.release()

        self._navigation_view = self._viewer.camera.get_view_matrix().reshape(4, 4).T.copy()
        self._pose_started = True

    def _place_scene_camera_at_viewer(self, camera: Camera) -> None:
        """Move a scene camera to the viewer camera's current world pose."""
        world_from_camera = np.linalg.inv(self._viewer.camera.get_view_matrix().reshape(4, 4).T)
        positions, orientations = camera.get_world_poses(convention="opengl")
        position = torch.as_tensor(world_from_camera[:3, 3], dtype=positions.dtype, device=positions.device)
        rotation = quat_from_matrix(
            torch.as_tensor(world_from_camera[:3, :3], dtype=positions.dtype, device=positions.device)
        )
        camera.set_world_poses(position.expand_as(positions), rotation.expand_as(orientations), convention="opengl")

    def _navigate_scene_camera(self) -> None:
        camera, viewer = self.current_image_view.camera, self._viewer
        if viewer.is_paused():
            return
        if viewer.camera.fov != self._navigation_fov:
            height, width = camera.image_shape
            focal = height / (2 * math.tan(math.radians(viewer.camera.fov) / 2))
            intrinsics = torch.tensor(
                [[focal, 0, width / 2], [0, focal, height / 2], [0, 0, 1]], device=camera.device
            ).expand(camera.num_instances, -1, -1)
            camera.set_intrinsic_matrices(intrinsics)
            self._navigation_fov = viewer.camera.fov
            self.current_image_view.invalidate()
        current = viewer.camera.get_view_matrix().reshape(4, 4).T
        previous, self._navigation_view = self._navigation_view, current.copy()
        if np.array_equal(previous, current):
            return
        delta = previous @ np.linalg.inv(current)
        positions, orientations = camera.get_world_poses(convention="opengl")
        delta = torch.as_tensor(delta, dtype=positions.dtype, device=positions.device)
        translation = quat_apply(orientations, delta[:3, 3].expand_as(positions))
        rotation = quat_from_matrix(delta[:3, :3]).expand_as(orientations)
        camera.set_world_poses(positions + translation, quat_mul(orientations, rotation), convention="opengl")
        self.current_image_view.invalidate()

    def _warn_if_hidden(self, view) -> None:
        """Warn once when a recorded Tracking Camera frames an environment the window does not draw."""
        follower = self._followers.get(view)
        if follower is None or view in self._hidden_warned:
            return
        visible = getattr(self, "_env_ids", None)
        if visible is not None and follower.env not in visible:
            self._hidden_warned = self._hidden_warned | {view}
            logger.warning(
                "[NewtonVisualizer] The recorded Tracking Camera frames environment %d, which the window does not "
                "draw (visible environments %s or 'Show Only This Env'), so the clip shows an empty scene.",
                follower.env,
                list(visible),
            )

    def _capture_view(self, view, output: wp.array | None) -> wp.array:
        """Capture a perspective *view*, borrowing the viewer camera when the window shows another one."""
        current = self.current_image_view
        # a free view records what an RTX window shows, and so does the tracking camera the RTX view follows
        if view is current or (
            self.rtx_rendering and (not self._is_tracking_view(view) or view is self._rtx_pose_view)
        ):
            return self._capture_frame(output)
        camera = self._viewer.camera
        saved = (PygletVec3(camera.pos.x, camera.pos.y, camera.pos.z), camera.pitch, camera.yaw, camera.fov)
        try:
            self._borrowing_view = True
            self.current_image_view = view
            if self._is_tracking_view(view):  # rendering may be paused, which leaves the camera where it was
                self._warn_if_hidden(view)
                self._apply_view_pose(view)
            else:  # a free view renders from its declared pose and optics
                source = view.cfg.source
                camera.pos = PygletVec3(*source.eye)
                camera.look_at(source.lookat)
                self._viewer.set_camera(camera.pos, camera.pitch, camera.yaw)
                camera.fov = self._focal_length_to_vertical_fov_degrees(source.focal_length)
            self._last_render_step = -1
            return self._capture_frame(output)
        finally:
            self._borrowing_view = False
            self.current_image_view = current
            camera.fov = saved[3]
            self._viewer.set_camera(*saved[:3])
            self._last_render_step = -1

    def set_camera_view(
        self, eye: tuple[float, float, float] | list[float], target: tuple[float, float, float] | list[float]
    ) -> None:
        """Set the configured and active camera eye and target positions [m]."""
        self.cfg.eye, self.cfg.lookat = tuple(float(v) for v in eye), tuple(float(v) for v in target)
        self._last_render_step = -1
        if self.current_image_view is not None:
            self.current_image_view.invalidate()
            camera = self.current_image_view.camera
            if camera is not None:
                eyes = torch.tensor([self.cfg.eye], device=camera.device).expand(camera.num_instances, -1)
                targets = torch.tensor([self.cfg.lookat], device=camera.device).expand(camera.num_instances, -1)
                camera.set_world_poses_from_view(eyes, targets)
        if self._viewer is not None:
            self._viewer.camera.pos = PygletVec3(*self.cfg.eye)
            self._viewer.camera.look_at(self.cfg.lookat)
            camera = self._viewer.camera
            self._viewer.set_camera(camera.pos, camera.pitch, camera.yaw)
            self._navigation_view = camera.get_view_matrix().reshape(4, 4).T.copy()

    def step(self, dt: float) -> None:
        """Advance the display at the configured cadence; headless consumers capture on demand."""
        if not self._is_initialized or self._is_closed:
            return
        self._sim_time += dt
        if self._runtime_headless:
            if not (self.rtx_rendering and self.is_training_paused()):
                self.current_image_view.invalidate()
                self._last_render_step = -1
            return
        now = time.monotonic()
        if now - self._last_present_time < 1.0 / self.cfg.window.fps:
            return
        self._last_present_time = now
        self._render_frame()
        if self._recording_card is not None:
            self._recording_card.capture()

    def reset(self, soft: bool = False) -> None:
        """Invalidate the displayed frame after a simulation reset."""
        super().reset(soft)
        self._last_render_step = -1
        for follower in self._followers.values():
            follower.reset()  # the heading filter must not carry the previous episode over

    def close(self) -> None:
        """Detach perspective producers before releasing the visualizer's borrowed views."""
        if self._recording_card is not None:
            self._recording_card.close()
        self._pending_mesh_submissions.clear()
        self._followers.clear()
        self._tracking_defaults.clear()
        self._hidden_warned = frozenset()
        self._perspective_pose = None
        self._sensor_tiles.clear()
        if self._rtx_appearance is not None:
            if self._rtx_appearance.available:
                self._rtx_appearance.suspend()
            self._rtx_appearance.close()
            self._rtx_appearance = None
        for view in self._image_views:
            owned = isinstance(view.render, partial) and view.render.func == self._capture_view
            if owned:
                view.render = None
                view.invalidate()
        super().close()

    def set_camera_keys_enabled(self, enabled: bool) -> None:
        """Enable or disable the window's WASD/QE and arrow-key camera movement.

        Mouse camera control and the viewer's other hotkeys keep working. The setting also applies to a
        window opened later by :meth:`initialize`.
        """
        self._camera_keys_enabled = enabled
        if self._viewer is not None:
            self._viewer.camera_keys_suspended = not enabled

    def supports_markers(self) -> bool:
        """Return whether visualization markers are enabled for this viewer."""
        return self.cfg.enable_markers

    def is_running(self) -> bool:
        """Return whether the viewer is open."""
        return self._viewer is not None and self._viewer.is_running()

    def is_training_paused(self) -> bool:
        """Return whether the window requested a simulation pause."""
        return self._viewer is not None and self._viewer.is_training_paused()

    def is_rendering_paused(self) -> bool:
        """Return whether the window paused scene updates."""
        return self._viewer is not None and self._viewer.is_rendering_paused()

    def is_reset_requested(self) -> bool:
        """Return whether an episode reset is pending."""
        return self._viewer is not None and self._viewer.is_reset_requested()

    def consume_reset_request(self) -> bool:
        """Consume an episode reset request from the window."""
        return self._viewer is not None and self._viewer.consume_reset_request()

    def is_key_down(self, key: str) -> bool:
        """Return whether a window key is held."""
        return self._viewer is not None and self._viewer.is_key_down(key)

    def _log_streaming_image(self) -> None:
        """Present sensor pixels directly; paused rendering retains the last displayed image."""
        view = self.current_image_view
        composite = view.frame.data
        if composite is None or not self._viewer.is_paused():
            generation = self._sim.render_generation
            if view.camera is not None and generation != self._last_render_generation:
                # A render without a physics step, as in a render-only loop, can still bring new sensor data.
                view.invalidate()
            self._last_render_generation = generation
            composite = view.read(self._sim.get_physics_step_count())
            if view.camera is not None:
                self._presented_capture_count = view.camera._capture_count
        if composite is not None:
            self._viewer.log_image("Streaming View", composite, fullscreen=True)

    def _capture_frame(self, output: wp.array | None) -> wp.array:
        """Read the frame already displayed, or render once when capture is the only consumer."""
        if self._last_render_step != self._sim.get_physics_step_count() or (
            self.current_image_view.camera is not None and self.current_image_view.frame.timestamp < 0
        ):
            if not self._sim.needs_visualization_step:
                self._sim.forward()
                if self.supports_markers():
                    self._sim.vis_marker_registry.dispatch_callbacks()
            self._render_frame()
        if self.current_image_view.camera is None:
            return self._viewer.get_frame(output)
        return self.current_image_view.frame.data

    def render_rgb_array(self) -> np.ndarray:
        """Download the selected shared view for legacy capture callers."""
        if self.current_image_view is None:
            raise RuntimeError("The visualizer must be initialized before capturing an image.")
        if self.current_image_view.camera is not None:
            self._capture_frame(None)
        frame = self.current_image_view.frame
        frame_id = (
            frame.timestamp
            if self._viewer.is_paused() and frame.data is not None
            else self._sim.get_physics_step_count()
        )
        return self.current_image_view.read_rgb(frame_id)

    @property
    def has_tracking_view(self) -> bool:
        """Whether a tracking camera is declared."""
        return any(self._is_tracking_view(view) for view in self._image_views)

    def render_tracking_rgb_array(self) -> np.ndarray:
        """Download the first tracking camera view, whatever the window shows."""
        view = next((v for v in self._image_views if self._is_tracking_view(v)), None)
        if view is None:
            raise RuntimeError("The visualizer declares no tracking camera. Add a TrackingCameraCfg to its cameras.")
        frame = view.frame
        # while rendering is paused the tracking view keeps its last frame, instead of picking up the window's view
        frame_id = (
            frame.timestamp
            if self._viewer is not None and self._viewer.is_paused() and frame.data is not None
            else self._sim.get_physics_step_count()
        )
        return view.read_rgb(frame_id)


class NewtonGLVisualizer(NewtonVisualizerBase):
    """Newton model rendering, picking, and contact overlays used by the GL visualizer."""

    @property
    def visual_material_writer(self):
        """Return the shared Newton model color-writer factory."""
        return self.backend.create_visual_material_writer

    class _ViewerPickingBinding:
        """Stable Newton-manager callback for viewer picking.

        CUDA graphs record picking arrays by address, so closing the window
        neutralizes and retains them until the captured graph is gone.
        """

        def __init__(self) -> None:
            self._viewer: NewtonViewerGL | None = None
            self._retained_picking = None

        def bind(self, viewer: NewtonViewerGL) -> None:
            """Bind picking to the current viewer model."""
            self._viewer = viewer
            self._retained_picking = None

        def apply(self, state: newton.State) -> None:
            """Apply picking while the viewer is active."""
            if self._viewer is None:
                # Host callbacks do not run during graph replay, so reaching
                # this branch means captured inputs are no longer needed.
                self._retained_picking = None
                return
            self._viewer.apply_forces(state)

        def deactivate(self) -> None:
            """Make captured picking inert while preserving its inputs."""
            viewer = self._viewer
            if viewer is None:
                return

            picking = viewer.picking
            if picking is not None:
                viewer.picking_enabled = False
                picking.release()

            self._retained_picking = picking
            self._viewer = None

    def __init__(self, cfg: VisualizerCfg):
        """Initialize the GL scene renderer and window.

        Args:
            cfg: Newton visualizer configuration.
        """
        super().__init__(cfg)
        self._viewer_picking_binding = self._ViewerPickingBinding()
        self._picking_enabled = False
        self._cfg_visible_env_ids: list[int] | None = None
        self._visible_env_count: int | None = None
        self._num_envs = 0
        self._logged_lidar_names: list[str] = []

    # ------------------------------------------------------------------
    # GL lifecycle
    # ------------------------------------------------------------------

    def initialize(self, sim: SimulationContext, *, cameras: list[PerspectiveCameraCfg | Camera]) -> None:
        """Initialize viewer resources and bind scene data provider.

        Args:
            sim: Simulation owner used to resolve scene data and native resources.
            cameras: Resolved perspective settings and borrowed scene sensors, in display order.
        """

        if self._is_initialized:
            logger.debug("[%s] initialize() called while already initialized.", type(self).__name__)
            return

        self._rtx_camera_path = getattr(self.cfg.backend, "rtx_camera_path", None)
        super().initialize(sim, cameras=cameras)
        if self.rtx_view_index is None:
            self._add_viewer_camera(sim)
        self.newton_cfg = NewtonBackendCfg(physics_cfg=sim.cfg.physics, device=sim.device)
        self.backend = sim.get_or_create_backend(self.newton_cfg)
        self._transform_mapping = sim.get_scene_data_provider().create_mapping(list(self.backend.model.body_label))
        scene_data_provider = self._sim.get_scene_data_provider()
        newton_backend_active = self.physics_backend == "newton"
        physics_backend = sim.backend_manager.backend if newton_backend_active else None
        picking_supported = (
            physics_backend is not None
            and physics_backend.solver_ops is not None
            and physics_backend.solver_ops.applies_body_forces()
        )
        num_envs = scene_data_provider.num_envs
        if self._runtime_headless and not self.cfg.headless:
            logger.warning(
                "[NewtonVisualizer] No display found (DISPLAY is unset); the Newton viewer runs"
                " headless via EGL and no window will open. Run from a session with a display (or set"
                " DISPLAY, e.g. 'export DISPLAY=:0') to see the viewer."
            )

        self._picking_enabled = self.cfg.backend.enable_picking and picking_supported and not self._runtime_headless
        self._viewer.set_model(self.backend.model)
        self._geometry_change_version = self.backend.geometry_change_version
        if self._picking_enabled:
            # Keep Newton's public force path scoped to picking for this integration.
            self._viewer.wind = None
        self._cfg_visible_env_ids = self._env_ids
        self._num_envs = num_envs
        self._viewer._owner = self
        self._apply_visible_worlds()
        self._viewer._paused = False
        self._viewer.picking_enabled = self._picking_enabled
        self._configure_viewer()

        for view in self._image_views:
            camera = view.camera
            if camera is not None and camera.num_instances > 1 and view is not self._rtx_view():
                # Tile the first environments unless the view chose its own; the HUD changes how many.
                self._sensor_tiles[view] = camera.num_instances
                if self.cfg.view is None and not isinstance(self.cfg.streaming_envs, list) and view.cfg.envs == (0,):
                    view.cfg.envs = tuple(range(min(DEFAULT_TILED_ENVS, camera.num_instances)))
        self._select_camera(0)
        if self.cfg.enable_markers and self.rtx_view_index is not None:
            # OVRTX draws markers as stage prims; the viewer camera's renderer shares the registry's groups.
            renderer_cfg = self._image_views[self.rtx_view_index].camera.cfg.renderer_cfg
            sim.get_or_create_backend(renderer_cfg).marker_groups = sim.vis_marker_registry.get_groups().values()
        if self.rtx_view_index is not None:
            self._overlay_publisher = OverlayMeshPublisher(f"Viewer_{id(self)}")
        if self.cfg.backend.initial_renderer == "rtx":
            if self.rtx_view_index is None:
                raise RuntimeError(
                    "NewtonGLBackendCfg.initial_renderer='rtx' needs the OVRTX viewer camera. Launch declares it for"
                    " a run with an InteractiveSceneCfg (see NewtonGLBackendCfg.rtx_camera); a script that builds its"
                    " scene itself must add an OVRTX Camera whose prim_path starts with '/World/viewer_camera_'."
                )
            self.set_rtx_rendering(True)

        num_visualized_envs = len(self._env_ids) if self._env_ids is not None else num_envs
        self._log_initialization_table(
            logger=logger,
            title=f"{type(self).__name__} Configuration",
            rows=[
                ("eye", self.cfg.eye),
                ("lookat", self.cfg.lookat),
                ("focal_length", self.cfg.focal_length),
                ("background_color", self.cfg.background_color),
                ("streaming_view", self.cfg.streaming_view),
                ("streaming_gt_types", list(self.cfg.streaming_gt_types)),
                ("num_visualized_envs", num_visualized_envs),
                ("headless", self.cfg.headless),
                ("show_particles", self.cfg.backend.show_particles),
                ("enable_picking", self._picking_enabled),
            ],
        )
        if self._picking_enabled:
            self._viewer_picking_binding.bind(self._viewer)
            sim.backend_manager.register_state_force_callback(self._viewer_picking_binding.apply)
        if self.cfg.backend.enable_picking and not picking_supported:
            logger.info(
                "[NewtonVisualizer] Object dragging is disabled because the active physics solver does not support"
                " rigid-body force input."
            )
        self._is_initialized = True
        # Inform the viewer whether contact data is available so the UI can grey
        # out "Show Contacts" when neither native Newton contacts nor a ContactSensor
        # exists in the scene.
        self._viewer._contacts_available = newton_backend_active or bool(scene_data_provider.get_contact_sensors())
        self._viewer._lidar_available = scene_has_lidar(sim)

    def _log_lidar_hits(self, viewer: Any) -> None:
        """Log every visualized environment's lidar hits into the Newton GL scene."""
        self._logged_lidar_names = sync_lidar_hits(
            self._sim, self._env_ids, viewer, viewer.show_lidar_hits, self._logged_lidar_names
        )

    def _render_frame(self) -> None:
        """Render one GL frame for the window or an on-demand capture."""
        viewer = self._viewer
        appearance = self._rtx_appearance
        # the previous window frame showed the message; a capture borrowing the view must not start the switch
        if self._rtx_switch == "requested" and not self._borrowing_view:
            self._rtx_switch = "loading"
            try:
                self.set_rtx_rendering(True)
            except BaseException:
                self._rtx_switch = None
                raise
        try:
            if appearance is not None and self.rtx_rendering and appearance.available and appearance.poll():
                self.current_image_view.invalidate()  # a sky finished downloading, whether or not its panel is open
            viewer.begin_frame(self._sim_time)
        except BaseException:
            if self._rtx_switch == "loading":  # the switch failed before the first RTX frame
                self._rtx_switch = None
            raise
        try:
            viewer.image_matches_camera = self.rtx_rendering
            pose_view = self._pose_source_view()
            # a paused scene is frozen, and so is its camera
            if self._is_tracking_view(pose_view) and not viewer.is_paused():
                self._apply_view_pose(pose_view)
            if self.current_image_view.camera is not None:
                self._navigate_scene_camera()
                self._refresh_rtx_markers()
                self._refresh_live_rtx_view()
                self._refresh_paused_rtx_view(self._log_rtx_overlays())
                self._log_streaming_image()
            elif not viewer.is_paused():
                state = self._update_state()
                if state.body_q is None or len(state.body_q):
                    if self._geometry_change_version != self.backend.geometry_change_version:
                        viewer.notify_model_changed(newton.ModelFlags.SHAPE_TYPE_AND_SOURCE)
                        self._geometry_change_version = self.backend.geometry_change_version
                    viewer.log_state(state)
                    contacts = self.backend.contacts if self.physics_backend == "newton" else None
                    if contacts is not None:
                        viewer.log_contacts(contacts, state)
                    else:
                        self._log_scene_contact_sensor_arrows()
                    if self.cfg.enable_markers:
                        render_newton_visualization_markers(viewer, self._env_ids, num_envs=self.backend.model.num_envs)
                self._log_lidar_hits(viewer)
            for name, arguments in self._pending_mesh_submissions.items():
                viewer.log_mesh(name, **arguments)
            self._pending_mesh_submissions.clear()
            if not viewer.is_paused() and not self._borrowing_view:  # a capture must not add plot samples
                self._render_live_plots()
        finally:
            viewer.end_frame()
            if self._rtx_switch == "loading":  # the first RTX frame arrived, or the switch failed
                self._rtx_switch = None
            if not viewer.is_running():
                self._viewer_picking_binding.deactivate()
        self._last_render_step = self._sim.get_physics_step_count()
        if self.current_image_view.camera is None:
            self.current_image_view.invalidate()

    def _log_rtx_overlays(self) -> bool:
        """Draw the line and arrow overlays the HUD enables, and the drag arrow, as meshes in OVRTX.

        Returns:
            Whether the drag arrow is being drawn, which an OVRTX view that is not stepping must render again.
        """
        publisher, viewer = self._overlay_publisher, self._viewer
        if publisher is None or not self.rtx_rendering:
            return False
        renderers = self._rtx_renderers
        overlays = any(
            getattr(viewer, flag)
            for flag in ("show_joints", "show_contacts", "show_springs", "show_com", "show_inertia_boxes")
        )
        dragging = viewer.picking_enabled and viewer.picking is not None and viewer.picking.is_picking()
        flags = tuple(
            getattr(viewer, flag)
            for flag in ("show_joints", "show_contacts", "show_springs", "show_com", "show_inertia_boxes")
        )
        changed = flags != self._rtx_overlay_flags  # a paused view must render again to show the change
        self._rtx_overlay_flags = flags
        if not overlays and not dragging:
            publisher.hide_all(renderers)
            return changed
        if viewer.is_paused():
            return False
        state = self._update_state()
        if state.body_q is not None and not len(state.body_q):
            return False
        viewer._overlay_capture = publisher
        # Contact disks are instanced meshes that only the OpenGL view draws, and they dominate the contact cost.
        disks = viewer.show_contact_disks
        viewer.show_contact_disks = False
        try:
            if overlays:
                # Only the overlays are needed, not the per-shape instances that log_state also updates for OpenGL.
                getattr(viewer, "_log_non_shape_state", viewer.log_state)(state)
                contacts = self.backend.contacts if self.physics_backend == "newton" else None
                if contacts is not None:
                    viewer.log_contacts(contacts, state)
                else:
                    self._log_scene_contact_sensor_arrows()
            else:
                viewer._render_picking_line(state)
        finally:
            viewer._overlay_capture = None
            viewer.show_contact_disks = disks
        publisher.publish(renderers)
        return bool(dragging) or changed

    def _refresh_rtx_markers(self) -> None:
        """Render the OVRTX cameras again when a marker group is shown, hidden, or moved, which OVRTX draws as prims."""
        if not self.cfg.enable_markers:
            return
        revision = self._sim.vis_marker_registry.revision
        if self._marker_revision == revision:
            return
        self._marker_revision = revision
        for view in self._image_views:
            if view.camera is not None:
                view.camera._invalidate_buffers()
                view.invalidate()

    def _refresh_live_rtx_view(self) -> None:
        """Render this window's OVRTX viewer camera for each presented frame; the scene owns every other sensor."""
        if not self.rtx_rendering or self._viewer.is_paused() or self.is_training_paused():
            return
        view = self.current_image_view
        if view.camera._capture_count == self._presented_capture_count:  # the scene did not capture it since
            view.camera._invalidate_buffers()
        view.invalidate()

    def _refresh_paused_rtx_view(self, arrows_changed: bool) -> None:
        """Render the OVRTX camera again while the simulation is paused, which does not render it by itself.

        Args:
            arrows_changed: Whether the drag arrow is being drawn, so the image changes every frame.
        """
        view = self.current_image_view
        if not self.rtx_rendering or not self.is_training_paused():
            self._rtx_arrows_pending = False
            return
        if not (arrows_changed or self._rtx_arrows_pending or view.frame.timestamp < 0):
            return
        view.camera._invalidate_buffers()  # also marks the data dirty, which a zero-step update needs to render
        view.camera.update(0.0, force_recompute=True)
        view.invalidate()
        self._rtx_arrows_pending = arrows_changed  # One more render shows the arrows gone.

    def _update_state(self):
        """Publish current scene state while the GL frame is active."""
        state = self.backend.state_0
        provider = self._sim.get_scene_data_provider()
        poses = SceneDataFormat.Transform()
        if provider.get_transforms(poses, mapping=self._transform_mapping, count=self.backend.model.body_count):
            state.body_q = poses.transforms
        if self.backend.geometry_offsets:
            provider.get_geometry_points(output=state.particle_q, offsets=self.backend.geometry_offsets)
        return state

    def _rtx_view(self):
        """The OVRTX viewer camera's image view, or None when the scene has none."""
        index = self.rtx_view_index
        return None if index is None else self._image_views[index]

    @property
    def rtx_view_index(self) -> int | None:
        """Index of this window's OVRTX viewer camera among the image views, or None when the scene has none."""
        for index, view in enumerate(self._image_views):
            if view.camera is not None and self._is_viewer_camera(getattr(view.camera.cfg, "prim_path", "")):
                return index
        return None

    def _is_viewer_camera(self, prim_path: str) -> bool:
        """Whether *prim_path* is the viewer camera launch declared for this window, or any viewer camera if none."""
        if getattr(self.cfg.backend, "rtx_camera", None) is False:  # this window opted out, so it takes no camera
            return False
        declared = self._rtx_camera_path
        return prim_path == declared if declared else prim_path.startswith("/World/viewer_camera_")

    @property
    def sensor_view_selected(self) -> bool:
        """Whether the main view shows a scene sensor, which is rendered by its own renderer."""
        view = self.current_image_view
        return view is not None and view.camera is not None and not self.rtx_rendering

    @property
    def rtx_rendering(self) -> bool:
        """Whether the main view is currently rendered by OVRTX."""
        index = self.rtx_view_index
        return index is not None and self.current_image_view is self._image_views[index]

    def set_rtx_rendering(self, enabled: bool) -> None:
        """Render the main camera with OVRTX or with the Newton OpenGL rasterizer, keeping the camera pose.

        Args:
            enabled: ``True`` for the OVRTX viewer camera, ``False`` for the Newton GL perspective view.
        """
        rtx_index = self.rtx_view_index
        if rtx_index is None:
            raise RuntimeError("The scene has no OVRTX viewer camera; see NewtonGLBackendCfg.rtx_camera.")
        free = [
            i for i, view in enumerate(self._image_views) if view.camera is None and not self._is_tracking_view(view)
        ]
        # While the RTX view is shown its camera joins the scene's shared render, so reading it does not submit every
        # camera product a second time; otherwise it renders only on demand.
        self._image_views[rtx_index].camera.cfg.render_on_demand = not enabled
        if enabled:
            # A Tracking Camera keeps moving the OVRTX camera, which has no pose of its own.
            current = self.current_image_view
            self._rtx_pose_view = current if self._is_tracking_view(current) else None
            self._select_camera(rtx_index, keep_pose=True)
            self._apply_rtx_visible_envs()
            if self._rtx_appearance is not None and self._rtx_appearance.available:
                self._rtx_appearance.apply_lights()
        else:
            back = self._rtx_pose_view  # _select_camera clears it after the outgoing pose is saved
            fallback = free[0] if free else next(i for i in range(len(self._image_views)) if i != rtx_index)
            target = self._image_views.index(back) if back is not None else fallback
            # Only a perspective view continues from the viewer's pose; a scene sensor keeps the task's own placement.
            self._select_camera(target, keep_pose=self._image_views[target].camera is None)

    @property
    def visible_env_limit(self) -> int:
        """Largest value of the visible-environment count: the environments the cfg allows, else all."""
        return len(self._cfg_visible_env_ids) if self._cfg_visible_env_ids is not None else self._num_envs

    @property
    def visible_env_count(self) -> int:
        """Number of environments currently shown."""
        if self.tracking_env_only:
            return 1
        if self._visible_env_count is not None:
            return min(self._visible_env_count, self.visible_env_limit)
        return self.visible_env_limit

    def set_visible_env_count(self, count: int) -> None:
        """Show only the first ``count`` environments; a Tracking Camera's environment takes the last place if missing.

        Args:
            count: Number of environments to show, clamped to ``[1, visible_env_limit]``.
        """
        self._visible_env_count = max(1, min(int(count), self.visible_env_limit))
        self._apply_visible_worlds()

    def _select_visible_env_ids(self) -> list[int] | None:
        """Resolve the environments to show from the cfg, the HUD count, and the Tracking Camera."""
        if self.tracking_env_only:
            return [self._followers[self._pose_source_view()].env]
        if self._visible_env_count is None:
            return self._cfg_visible_env_ids
        allowed = list(self._cfg_visible_env_ids if self._cfg_visible_env_ids is not None else range(self._num_envs))
        ids = allowed[: self._visible_env_count]
        follower = self._followers.get(self._pose_source_view())
        if follower is not None and follower.env in allowed and follower.env not in ids:
            # the Tracking Camera's own environment is always drawn: it takes the place of the last one counted
            ids = sorted([*ids[:-1], follower.env])
        return ids

    def _drop_shape_instancers(self) -> None:
        """Free the GL shape instancers so they are re-allocated for the new visible worlds.

        Newton keeps an instancer per shape batch by name and reuses it with its original capacity, so showing
        more worlds than were visible when it was allocated fails every frame with a capacity error.
        """
        objects = getattr(self._viewer, "objects", None)
        if objects is None or not hasattr(self._viewer, "_qualify"):
            return
        prefix = self._viewer._qualify("/model/shapes/")
        for key in [k for k in objects if k.startswith(prefix) and hasattr(objects[k], "num_instances")]:
            del objects[key]

    def _add_viewer_camera(self, sim: SimulationContext) -> None:
        """Add the OVRTX viewer camera launch declared for this window when its explicit view or cameras omit it."""
        sensors = sim.get_scene_data_provider().get_camera_sensors()
        camera = next((sensor for sensor in sensors.values() if self._is_viewer_camera(sensor.cfg.prim_path)), None)
        if camera is None:
            return
        # Launch declares this camera with RGBA only, whatever channels the window's scene cameras show.
        view_cfg = ImageViewCfg(source=camera.cfg.prim_path, envs=(0,), channels=("rgb",))
        view = sim.get_or_create_backend(view_cfg, camera=camera)
        view.aspect = self.cfg.window.size[0] / self.cfg.window.size[1]
        self._image_views.append(view)

    def _apply_visible_worlds(self) -> None:
        """Apply the visible environments."""
        if self._viewer is None:
            return
        self._env_ids = self._select_visible_env_ids()
        self._drop_shape_instancers()
        self._viewer.set_visible_worlds(self._env_ids)
        self._viewer.set_world_offsets(self.cfg.backend.world_spacing)
        self._apply_rtx_visible_envs()

    def _apply_rtx_visible_envs(self) -> None:
        """Hide the environments outside the visible set in the OVRTX viewer camera's scene."""
        index = self.rtx_view_index
        if index is None or not self._num_envs:
            return
        # Scene cameras share the renderer. Leaving RTX restores their visibility once.
        limited = self._env_ids is not None and self.rtx_rendering
        if not limited and not self._rtx_visibility_limited:
            return
        visible = np.full(self._num_envs, not limited, dtype=bool)
        if limited:
            visible[self._env_ids] = True
        view = self._image_views[index]
        renderer = self._sim.get_or_create_backend(view.camera.cfg.renderer_cfg)
        renderer.set_environment_visibility(visible)
        self._rtx_visibility_limited = limited
        view.invalidate()

    def reset(self, soft: bool = False) -> None:
        """Restore GL overlays and picking after the shared model binding changes."""
        super().reset(soft)
        if soft or not self._is_initialized or self._is_closed:
            return
        backend = self._sim.get_or_create_backend(self.newton_cfg)
        if backend is self.backend:
            return
        self.backend = backend
        self._transform_mapping = self._sim.get_scene_data_provider().create_mapping(list(backend.model.body_label))
        self._viewer.set_model(self.backend.model)
        self._geometry_change_version = self.backend.geometry_change_version
        if not self._viewer.uses_workspace:
            self._viewer.register_ui_callback(self._viewer._render_training_controls, position="side")
        self._viewer._view_controls = self._draw_streaming_view_controls
        self._viewer._view_sections = (("Viewport", self._draw_streaming_view_controls),)
        if self._picking_enabled:
            self._viewer.wind = None
        self._apply_visible_worlds()
        self._configure_viewer()
        self._viewer.picking_enabled = self._picking_enabled
        if self._picking_enabled:
            self._viewer_picking_binding.bind(self._viewer)
            self._sim.backend_manager.register_state_force_callback(self._viewer_picking_binding.apply)

    def close(self) -> None:
        """Release picking and scene references."""
        if self._is_closed:
            return
        self._close_key_event_source()
        try:
            if self._rtx_visibility_limited:  # the shared renderer must not keep hiding environments from sensors
                try:
                    self._env_ids = None
                    self._apply_rtx_visible_envs()
                except Exception:
                    logger.debug("[NewtonVisualizer] The environment visibility could not be restored.", exc_info=True)
            if self._overlay_publisher is not None:
                try:
                    self._overlay_publisher.hide_all(self._rtx_renderers)
                except Exception:
                    logger.debug("[NewtonVisualizer] The overlay meshes could not be hidden.", exc_info=True)
            if self._picking_enabled:
                # Captured graphs retain neutral picking inputs until their last replay.
                self._viewer_picking_binding.deactivate()
            if sys.platform == "win32" and self._viewer is not None and not self._runtime_headless:
                window = self._viewer.renderer.window
                if window.context is not None:
                    # Release focus while pyglet's weak event handlers still have live targets.
                    window.set_visible(False)
        finally:
            self._viewer = self.backend = self._transform_mapping = None
            super().close()

    # ------------------------------------------------------------------
    # Shared internals
    # ------------------------------------------------------------------

    def _log_scene_contact_sensor_arrows(self) -> None:
        """Draw filtered contact points, or body origins when only net forces are available."""
        starts, ends = [], []
        env_ids = slice(None) if self._env_ids is None else self._env_ids
        if self._viewer.show_contacts:
            for sensor in self._sim.get_scene_data_provider().get_contact_sensors().values():
                data = sensor.data
                forces = data.net_normal_forces_w.torch
                if data.contact_pos_w is not None and data.normal_force_matrix_w is not None:
                    positions = data.contact_pos_w.torch[env_ids]
                    contact_forces = data.normal_force_matrix_w.torch[env_ids]
                    active = torch.linalg.norm(contact_forces, dim=-1) > sensor.cfg.force_threshold
                    active &= torch.isfinite(positions).all(dim=-1)
                    if torch.any(active):
                        positions = positions[active]
                        directions = torch.nn.functional.normalize(contact_forces[active], dim=-1)
                        starts.append(positions)
                        ends.append(positions + directions * CONTACT_ARROW_LENGTH)
                        continue

                if data.pos_w is None:
                    continue
                positions = data.pos_w.torch
                forces, positions = forces[env_ids], positions[env_ids]
                active = torch.linalg.norm(forces, dim=-1) > sensor.cfg.force_threshold
                positions = positions[active]
                if len(positions):
                    starts.append(positions)
                    directions = torch.nn.functional.normalize(forces[active], dim=-1)
                    ends.append(positions + directions * CONTACT_ARROW_LENGTH)

        if starts:
            starts = torch.cat(starts).to(dtype=torch.float32, device=str(self._viewer.device))
            ends = torch.cat(ends).to(dtype=torch.float32, device=str(self._viewer.device))
            self._viewer.log_arrows(
                CONTACT_ARROW_PATH,
                wp.from_torch(starts, dtype=wp.vec3),
                wp.from_torch(ends, dtype=wp.vec3),
                CONTACT_ARROW_COLOR,
            )
        else:
            self._viewer.log_arrows(CONTACT_ARROW_PATH, None, None, None)

    def register_ui_callback(self, callback: Callable[[Any], None], position: str = "side") -> None:
        """Add a panel to the viewer's ImGui interface.

        Args:
            callback: Callable invoked with the ``imgui`` module every UI frame.
            position: Newton viewer UI slot, such as ``"side"`` or ``"panel"``.
        """
        if self._viewer is not None:
            self._viewer.register_ui_callback(callback, position=position)

    def request_close(self) -> None:
        """Close the viewer window once the current frame ends.

        Safe to call from a UI callback, where closing immediately would destroy the GL context
        mid-frame.
        """
        if self._viewer is not None:
            self._viewer.request_close()

    def supports_live_plots(self) -> bool:
        """Newton GL supports live scalar/array plots via the ImGui sidebar."""
        return True

    def add_live_plots(
        self,
        managers: dict,
        scalars: dict | None = None,
        term_names: dict[str, list[str]] | None = None,
        env_idx: int = 0,
    ) -> None:
        """Register manager terms and scalars for the live-plot sidebar.

        Calls the base implementation to populate :attr:`_live_plot_sources`, then registers
        the Live Plots collapsing section in the Newton viewer sidebar.

        Args:
            managers: Mapping of manager name to manager instance.
            scalars: Optional mapping of group name to a dict of ``{term_name: callable}``.
            term_names: Optional per-manager allowlists of term names to include.
            env_idx: Environment index to sample each step.  Defaults to ``0``.
        """
        super().add_live_plots(managers, scalars=scalars, term_names=term_names, env_idx=env_idx)
        if not self._live_plot_sources or self._viewer is None:
            return
        self._viewer._live_plots_callback = self._live_plots_panel_imgui
        self._viewer._live_plot_tooltip_fn = self._live_plot_tooltip

    def _live_plots_panel_imgui(self, imgui) -> None:
        """Render logged scalars and arrays in the Newton GL sidebar."""
        viewer = self._viewer
        plots, implot = viewer._plot_logger, viewer._implot
        if not plots._scalar_buffers and not plots._array_buffers:
            return
        imgui.set_next_item_open(False, imgui.Cond_.appearing)
        expanded = imgui.collapsing_header("Live Plots")
        hover_tooltip(imgui, "Plot task values such as rewards and observations while it runs")
        if not expanded:
            return
        imgui.separator()
        scale = viewer.gui.ui.dpi_scale

        groups: dict[str, list[str]] = {}
        for name in plots._scalar_buffers:
            base, bracket, component = name.rpartition("[")
            if not bracket or not component.endswith("]") or not component[:-1].isdigit():
                base = name
            groups.setdefault(base, []).append(name)

        for base_name in sorted(groups, key=lambda name: not name.startswith("episode/")):
            term_label = base_name.rsplit("/", 1)[-1]
            shown = imgui.collapsing_header(term_label)
            hover_tooltip(imgui, self._live_plot_tooltip(base_name))
            if not shown:
                continue
            if implot.begin_plot(f"##{base_name}", imgui.ImVec2(-1, 180 * scale)):
                auto = implot.AxisFlags_.auto_fit.value
                implot.setup_axes("", "", auto, auto)
                implot.setup_finish()
                for name in groups[base_name]:
                    array = plots._scalar_arrays[name]
                    if array is None:
                        history = plots._scalar_buffers[name]
                        array = np.full(plots._plot_history_size, np.nan, dtype=np.float32)
                        array[len(array) - len(history) :] = history
                        plots._scalar_arrays[name] = array
                    implot.plot_line(name[len(base_name) :] or term_label, array)
                implot.end_plot()

        panel_width = imgui.get_content_region_avail().x
        for name, array in plots._array_buffers.items():
            shown = imgui.collapsing_header(name)
            hover_tooltip(imgui, self._live_plot_tooltip(name))
            if shown:
                plots._render_array_heatmap(imgui, name, array, panel_width - 20 * scale, dpi_scale=scale)

    def _live_plot_tooltip(self, name: str) -> str:
        """Describe a plotted ``<manager>/<term>`` from the term's docstring, or name where it comes from."""
        manager_name, _, term = name.partition("/")
        source = next((source for source in self._live_plot_sources if source.manager_name == manager_name), None)
        if source is None or not term:
            return name
        summary = term_summary(getattr(source, "_manager", None), term)
        return summary or f"{term} from the {manager_name.replace('_', ' ')}"

    def _render_live_plots(self) -> None:
        """Push manager-term scalars to the Newton viewer's built-in plot panel."""
        if self._viewer is None or not self._live_plot_sources:
            return
        if self._runtime_headless:
            return
        self._live_plots_step_counter += 1
        if self._live_plots_step_counter % max(1, self.cfg.live_plots_update_interval) != 0:
            return
        for source in self._live_plot_sources:
            for term_name, values in source.collect(self._live_plot_env_idx).items():
                if len(values) == 1:
                    self._viewer.log_scalar(f"{source.manager_name}/{term_name}", values[0])
                else:
                    for i, v in enumerate(values):
                        self._viewer.log_scalar(f"{source.manager_name}/{term_name}[{i}]", v)

    def _configure_viewer(self) -> None:
        """Apply model overlays and GL appearance after binding a model."""
        self._viewer.show_joints = self.cfg.backend.show_joints
        self._viewer.show_contacts = self.cfg.backend.show_contacts
        self._viewer.show_collision = self.cfg.backend.show_collision
        self._viewer.show_springs = self.cfg.backend.show_springs
        self._viewer.show_inertia_boxes = self.cfg.backend.show_inertia_boxes
        self._viewer.show_com = self.cfg.backend.show_com
        self._viewer.show_particles = self.cfg.backend.show_particles
        self._viewer.show_lidar_hits = self.cfg.backend.show_lidar_hits
        self._viewer.up_axis = 2  # Z-up
        self._viewer.scaling = 1.0
        self._viewer.particle_color = self.cfg.backend.particle_color
        self._viewer.renderer.draw_wireframe = self.cfg.backend.enable_wireframe
        self._apply_lighting_cfg()

    def _reset_lighting(self) -> None:
        """Return the OpenGL lighting and sky to the cfg, dropping the user's edits."""
        for name in ("draw_shadows", "draw_sky", "sky_upper", "sky_lower", "_light_color"):
            self._viewer._display_options_user.pop(name, None)  # Newton reapplies these when the model changes
        self._apply_lighting_cfg()

    def _apply_lighting_cfg(self) -> None:
        """Set the OpenGL lighting and sky from the cfg."""
        self._viewer.renderer.draw_shadows = self.cfg.backend.enable_shadows
        # Accept list/tuple/array-like config colors; provide a stable tuple for nanobind conversion.
        if self.cfg.background_color is None:
            self._viewer.renderer.draw_sky = self.cfg.backend.enable_sky
            upper_color = self.cfg.backend.sky_upper_color
            lower_color = self.cfg.backend.sky_lower_color
        else:
            self._viewer.renderer.draw_sky = False
            upper_color = lower_color = self.cfg.background_color
        self._viewer.renderer.sky_upper = tuple(upper_color)
        self._viewer.renderer.sky_lower = tuple(lower_color)
        self._viewer.renderer._light_color = tuple(self.cfg.backend.light_color)
