# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Newton GL HUD section and checkpoint discovery window for Checkpoint Ghosts."""

from __future__ import annotations

import os
import time
from typing import Any

from isaaclab.visualizers.checkpoint_ghost import CheckpointGhostCheckpoint, CheckpointGhostController

from .newton_ghosts import NewtonGhostStyle

SECTION_TOOLTIP = (
    "Checkpoint visualization: replays other checkpoints of this task from the same starts as translucent copies,"
    " to compare their behavior."
)
"""Tooltip of the Checkpoint Ghosts section header, shown whether or not the feature is enabled."""


class NewtonCheckpointGhostPanel(NewtonGhostStyle):
    """Draws the Checkpoint Ghosts HUD for a :class:`~isaaclab.visualizers.checkpoint_ghost.CheckpointGhostController`.

    The panel owns the checkpoint discovery window; the slots are tinted by :class:`NewtonGhostStyle`.
    """

    def __init__(self, controller: CheckpointGhostController):
        """Create the panel.

        Args:
            controller: Playback-loop side of Checkpoint Ghosts.
        """
        super().__init__(controller)
        self.controller: CheckpointGhostController
        self._window_open = False
        self._replacing: int | None = None
        """Ghost slot the checkpoint window is choosing a replacement for, or None when it fills a free slot."""
        self._directory: str | None = None
        """Directory the checkpoint window shows; it keeps the last one across openings and selections."""
        self._folders: list[str] = []
        self._task_cache: dict[str, str | None] = {}
        """Task of each directory read so far, so reopening or navigating does not read every run manifest again."""
        self._other_tasks: dict[str, str] = {}
        """Task of each listed folder (and of the current one, under ``""``) that is a run of another task."""
        self._files: list[CheckpointGhostCheckpoint] = []
        self._browse_error = ""
        self._message = ""

    def draw(self, imgui: Any, rtx_view: bool = False, owner: Any = None) -> None:
        """Draw the Checkpoint Ghosts section and, when open, the checkpoint discovery window.

        Args:
            imgui: The ImGui module.
            rtx_view: Whether the window shows the RTX view, where the controls are disabled.
            owner: The visualizer, used to report how many environments are drawn.
        """
        imgui.set_next_item_open(False, imgui.Cond_.appearing)
        ghosts_open = imgui.collapsing_header("Checkpoint Ghosts")
        if imgui.is_item_hovered():
            imgui.set_tooltip(SECTION_TOOLTIP)
        if ghosts_open:
            imgui.separator()
            layout = self.layout
            if rtx_view:
                imgui.push_style_color(imgui.Col_.text, imgui.ImVec4(0.55, 0.7, 0.95, 0.85))
                imgui.text_wrapped("RTX: switch the Renderer to OpenGL to use Checkpoint Ghosts.")
                imgui.pop_style_color()
                imgui.begin_disabled()
            total = layout.num_envs
            loaded = len(layout.active_slots)
            if owner is not None:
                per_slot = owner.visible_env_count
                shown = sum(slot.shown for slot in layout.slots)
                imgui.text(f"Showing {per_slot * shown}/{total} envs: {per_slot} per slot x {shown} ckpts")
            else:
                imgui.text(f"Simulating {total} envs: {layout.slice_size} per slot x {loaded} ckpts")
            if imgui.is_item_hovered():
                imgui.set_tooltip(
                    f"The {total} envs are split evenly among the checkpoints you load ({layout.slice_size} each now),"
                    " so adding or removing one resizes every slot and restarts. Lower Visible Envs in Playback to draw"
                    " fewer per checkpoint."
                )
            for slot in layout.slots:
                if slot.active:
                    self._draw_slot(imgui, slot)
            empty = sum(not slot.active for slot in layout.slots[1:])
            if not empty:
                imgui.begin_disabled()
            if imgui.button(f"Add Checkpoint...  ({empty} free)"):
                self._open_window()
            if imgui.is_item_hovered(imgui.HoveredFlags_.allow_when_disabled):
                imgui.set_tooltip("Load another checkpoint of this task into a free slot")
            if not empty:
                imgui.end_disabled()
            if self._message:
                imgui.text_wrapped(self._message)
            if rtx_view:
                imgui.end_disabled()
        if self._window_open and not rtx_view:
            self._draw_window(imgui)

    def _draw_slot(self, imgui: Any, slot: Any) -> None:
        imgui.push_id(slot.index)
        self.draw_slot_header(imgui, slot)
        if slot.index > 0:
            _, slot.visible = imgui.checkbox("##show", slot.visible)
            if imgui.is_item_hovered():
                imgui.set_tooltip("Show or hide this checkpoint")
            imgui.same_line()
            if imgui.button("Change..."):
                self._open_window(slot.index)
            if imgui.is_item_hovered():
                imgui.set_tooltip("Replace this ghost's checkpoint with another one")
            imgui.same_line()
            if imgui.button("Remove"):
                self.controller.remove_ghost(slot.index)
                self._message = ""
            if imgui.is_item_hovered():
                imgui.set_tooltip("Unload this checkpoint and free its slot")
            self.draw_slot_appearance(imgui, slot)
        imgui.pop_id()

    def _open_window(self, replacing: int | None = None) -> None:
        """Open the checkpoint window, to fill a free slot or, with ``replacing``, to change that ghost's checkpoint."""
        self._replacing = replacing
        self._window_open = True
        self._refresh()

    def _refresh(self) -> None:
        """List the window's directory again."""
        if self._directory is None:
            self._directory = self.controller.checkpoint_root
        try:
            self._folders, self._files = self.controller.browse(self._directory)
            self._browse_error = ""
            self._other_tasks = {
                name: task
                for name, task in (
                    ("", self._other_task(self._directory)),
                    *((f, self._other_task(os.path.join(self._directory, f))) for f in self._folders),
                )
                if task is not None
            }
        except OSError as error:
            self._folders, self._files, self._other_tasks = [], [], {}
            self._browse_error = f"Cannot read this folder: {error.strerror or error}"

    def _other_task(self, directory: str) -> str | None:
        """Return the other task a run directory belongs to, reading its manifest only once."""
        if directory not in self._task_cache:
            self._task_cache[directory] = self.controller.other_task(directory)
        return self._task_cache[directory]

    def _go(self, directory: str) -> None:
        self._directory = os.path.abspath(directory)
        self._refresh()

    def _draw_window(self, imgui: Any) -> None:
        """Draw the checkpoint window: a folder browser that starts in the experiment's log directory."""
        imgui.set_next_window_pos(imgui.ImVec2(400, 60), imgui.Cond_.first_use_ever)
        imgui.set_next_window_size(imgui.ImVec2(520, 420), imgui.Cond_.first_use_ever)
        expanded, self._window_open = imgui.begin("Choose Checkpoint", self._window_open)
        if expanded:
            if self._replacing is not None:
                imgui.text(f"Replacing Ghost {self._replacing}")
            if imgui.button("Up"):
                self._go(os.path.dirname(self._directory))
            if imgui.is_item_hovered():
                imgui.set_tooltip("Go to the parent folder")
            imgui.same_line()
            if imgui.button("Refresh"):
                self._task_cache.clear()  # a run may have been added or changed since it was read
                self._refresh()
            if imgui.is_item_hovered():
                imgui.set_tooltip("List this folder again, such as for checkpoints training just saved")
            imgui.same_line()
            if imgui.button("Experiment Folder"):
                self._go(self.controller.checkpoint_root)
            if imgui.is_item_hovered():
                imgui.set_tooltip("Return to the folder this task's runs are saved in")
            imgui.set_next_item_width(-1)
            submitted, text = imgui.input_text("##path", self._directory, imgui.InputTextFlags_.enter_returns_true)
            if imgui.is_item_hovered():
                imgui.set_tooltip("Type a folder anywhere on this machine and press Enter")
            if submitted:
                self._go(os.path.expanduser(text))
            imgui.separator()
            if self._browse_error:
                imgui.text_wrapped(self._browse_error)
            elif not self._folders and not self._files:
                imgui.text_wrapped("No folders or checkpoint files here.")
            if "" in self._other_tasks:
                imgui.text_colored(
                    imgui.ImVec4(1.0, 0.8, 0.2, 1.0),
                    f"This run is {self._other_tasks['']}, not this task. Its checkpoints will not fit.",
                )
            for folder in self._folders:
                other = self._other_tasks.get(folder)
                if other is not None:
                    imgui.push_style_color(imgui.Col_.text, imgui.ImVec4(0.55, 0.55, 0.55, 1.0))
                clicked, _ = imgui.selectable(f"{folder}/" + (f"   ({other})" if other else "") + "##folder", False)
                if other is not None:
                    imgui.pop_style_color()
                    if imgui.is_item_hovered():
                        imgui.set_tooltip("A run of a different task, so its checkpoints will not fit this policy")
                if clicked:
                    self._go(os.path.join(self._directory, folder))
                    break  # the listing just changed
            loaded = {slot.source.path for slot in self.layout.slots if slot.active}
            for checkpoint in self._files:
                taken = checkpoint.path in loaded
                stamp = time.strftime("%Y-%m-%d %H:%M", time.localtime(checkpoint.modified))
                label = f"{checkpoint.name}   {stamp}{'   (loaded)' if taken else ''}##{checkpoint.path}"
                clicked, _ = imgui.selectable(label, taken)
                if imgui.is_item_hovered():
                    imgui.set_tooltip(
                        "Already loaded" if taken else "Load this checkpoint as a tinted ghost over the reference"
                    )
                if clicked and not taken:
                    if self._replacing is None:
                        error = self.controller.add_ghost(checkpoint)
                    else:
                        error = self.controller.replace_ghost(self._replacing, checkpoint)
                    self._message = error or ""
                    if error is None:
                        self._window_open = False
        imgui.end()


def draw_checkpoint_ghost_offer(imgui: Any) -> None:
    """Draw the greyed-out Checkpoint Ghosts section of a play run that started without ``--checkpoint_ghosts``.

    Args:
        imgui: The ``imgui`` module.
    """
    imgui.set_next_item_open(False, imgui.Cond_.appearing)
    imgui.push_style_color(imgui.Col_.text, imgui.ImVec4(0.6, 0.6, 0.6, 1.0))
    ghosts_open = imgui.collapsing_header("Checkpoint Ghosts (not enabled)")
    imgui.pop_style_color()
    if imgui.is_item_hovered():
        imgui.set_tooltip(SECTION_TOOLTIP)
    if ghosts_open:
        imgui.separator()
        imgui.push_style_color(imgui.Col_.text, imgui.ImVec4(0.6, 0.6, 0.6, 1.0))
        imgui.text_wrapped(
            "Not enabled. Add --checkpoint_ghosts to play to use it."
            " It needs extra environments, so plain play skips it."
        )
        imgui.pop_style_color()
