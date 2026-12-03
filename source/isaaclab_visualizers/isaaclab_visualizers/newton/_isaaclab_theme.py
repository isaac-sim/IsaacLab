# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Window-local Isaac Lab colors for Newton's native interface."""

from __future__ import annotations

from functools import wraps
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from newton._src.viewer.gui.viewer_gui import ViewerGui


# Match NVIDIA green used by isaaclab.app.loading_screen's CLI greeting.
_GREEN = (118 / 255, 185 / 255, 0.0, 1.0)
_GREEN_LIGHT = (0.60, 0.85, 0.18, 1.0)
_GREEN_DARK = (0.23, 0.34, 0.10, 1.0)


def install_isaaclab_theme(gui: ViewerGui, *, workspace_enabled: bool = False) -> None:
    """Install a green theme on one GUI, preserving other windows and native attribution.

    Colors are applied before drawing because Newton restores its default palette when display
    scaling changes. Only the supplied GUI and its workspace widgets are customized; Newton's
    widget classes and the ImGui module remain unchanged. Install once when the GUI is created.

    Args:
        gui: Native GUI whose current ImGui context is owned by the viewer.
        workspace_enabled: Whether this Newton version supports the native workspace.
    """
    render_ui = gui._render_ui

    @wraps(render_ui)
    def render() -> None:
        imgui = gui.ui.imgui
        style = imgui.get_style()
        for name, color in (
            ("check_mark", _GREEN),
            ("slider_grab", _GREEN),
            ("slider_grab_active", _GREEN_LIGHT),
            ("button_hovered", (0.27, 0.34, 0.20, 1.0)),
            ("button_active", _GREEN_DARK),
            ("header", (0.25, 0.30, 0.20, 1.0)),
            ("header_hovered", (0.29, 0.38, 0.19, 1.0)),
            ("header_active", _GREEN_DARK),
            ("tab_hovered", (0.29, 0.38, 0.19, 1.0)),
            ("tab_selected_overline", _GREEN),
            ("tab_dimmed_selected_overline", (0.34, 0.48, 0.16, 1.0)),
            ("separator_hovered", _GREEN),
            ("separator_active", _GREEN_LIGHT),
            ("resize_grip", (*_GREEN[:3], 0.20)),
            ("resize_grip_hovered", (*_GREEN[:3], 0.65)),
            ("resize_grip_active", (*_GREEN[:3], 0.90)),
            ("nav_cursor", _GREEN),
            ("input_text_cursor", _GREEN),
            ("text_selected_bg", (*_GREEN[:3], 0.30)),
            ("docking_preview", (*_GREEN[:3], 0.45)),
        ):
            # Newton versions share ImGui's named colors; newer optional colors may be absent
            # when the viewer uses an older imgui-bundle installation.
            if hasattr(imgui.Col_, name):
                style.set_color_(getattr(imgui.Col_, name), imgui.ImVec4(*color))

        workspace = gui.workspace if workspace_enabled else None
        if workspace is not None:
            workspace.widgets.accent = _GREEN
        render_ui()

    gui._render_ui = render



class _TimelineDrawList:
    """Translate Newton's ImGui 1.92.9 draw call for older bindings."""

    def __init__(self, draw_list) -> None:
        self._draw_list = draw_list

    def __getattr__(self, name):
        return getattr(self._draw_list, name)

    def add_rect(self, p_min, p_max, col, rounding=0.0, thickness=1.0, flags=0):
        self._draw_list.add_rect(p_min, p_max, col, rounding=rounding, thickness=thickness, flags=flags)


class _TimelineImGui:
    """Keep the compatibility adapter local to one timeline draw."""

    def __init__(self, imgui) -> None:
        self._imgui = imgui

    def __getattr__(self, name):
        return getattr(self._imgui, name)

    def get_window_draw_list(self):
        return _TimelineDrawList(self._imgui.get_window_draw_list())


def bind_timeline_compatibility(workspace) -> None:
    """Draw Newton's timeline with the ImGui binding also pinned by Isaac Sim."""
    timeline = workspace._active_timeline
    if timeline is None or hasattr(timeline, "_isaaclab_draw_gui"):
        return

    # Newton passes ImDrawList.add_rect's thickness positionally. Dear ImGui
    # 1.92.8 changed its position. Remove this adapter when Newton uses keywords.
    draw_gui = type(timeline).draw_gui

    def draw(imgui, viewer, **kwargs):
        return draw_gui(viewer.gui.workspace._active_timeline, _TimelineImGui(imgui), viewer, **kwargs)

    timeline.draw_gui = timeline._isaaclab_draw_gui = draw
