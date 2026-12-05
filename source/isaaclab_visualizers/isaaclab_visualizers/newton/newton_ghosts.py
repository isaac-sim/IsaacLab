# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tinting, translucency and slot controls for ghosts in the Newton GL viewer."""

from __future__ import annotations

from typing import Any

import numpy as np
import warp as wp

from isaaclab.visualizers.ghost import GhostController, GhostSlot

MAX_GHOST_OPACITY = 1.0
"""Highest value of the opacity slider."""

OPAQUE_LIMIT = 0.998
"""Highest opacity written to the model. Newton re-batches shapes at 0.999 and above, so the slider's top stops here."""


def display_opacity(slider: float) -> float:
    """Return the opacity Newton draws for a slider value.

    The curve eases toward opaque, so the slider's upper half looks nearly solid instead of staying see-through, and
    its top is just under the level where Newton switches a shape to its opaque path.
    """
    return min(1.0 - (1.0 - float(slider)) ** 2, OPAQUE_LIMIT)


TEXTURE_ENABLE = 3
"""Component of a Newton instance material, ``(roughness, metallic, checker, texture)``, that enables the texture."""

METALLIC = 1
"""Component of a Newton instance material that holds the metallic factor."""


class NewtonGhostStyle:
    """Overlays and tints the slots of a :class:`~isaaclab.visualizers.ghost.GhostController` in the Newton GL viewer.

    Each ghost slot's shapes are tinted through the Newton model's per-shape color and opacity arrays, which the viewer
    re-reads every frame. A ghost at full tint also drops its mesh textures and metallic shading, so no native material
    color shows through. A subclass adds the HUD for the workflow that owns the slots, such as
    :class:`~isaaclab_visualizers.newton.newton_checkpoint_ghosts.NewtonCheckpointGhostPanel`.
    """

    def __init__(self, controller: GhostController):
        """Create the style.

        Args:
            controller: Loop side of the ghosts.
        """
        self.controller = controller
        self._base_colors: np.ndarray | None = None
        self._base_opacity: np.ndarray | None = None
        self._tint_signature: tuple | None = None
        self._shown_signature: tuple | None = None
        self._native_materials: dict[int, tuple[Any, np.ndarray]] = {}
        self._material_signature: tuple | None = None

    @property
    def layout(self):
        """Environment-to-slot layout of the controller."""
        return self.controller.layout

    def draw(self, imgui: Any, rtx_view: bool = False, owner: Any = None) -> None:
        """Draw the HUD section of the ghosts: one row per slot with its appearance controls.

        Args:
            imgui: The ImGui module.
            rtx_view: Whether the window shows the RTX view, where the controls are disabled.
            owner: The visualizer, used to report how many environments are drawn.
        """
        imgui.set_next_item_open(False, imgui.Cond_.appearing)
        if imgui.collapsing_header("Ghosts"):
            imgui.separator()
            if rtx_view:
                imgui.text_wrapped("RTX: switch the Renderer to OpenGL to use Ghosts.")
                imgui.begin_disabled()
            for slot in self.layout.slots:
                if slot.active:
                    imgui.push_id(slot.index)
                    self.draw_slot_header(imgui, slot)
                    if slot.index > 0:
                        _, slot.visible = imgui.checkbox("##show", slot.visible)
                        self.draw_slot_appearance(imgui, slot)
                    imgui.pop_id()
            if rtx_view:
                imgui.end_disabled()

    def apply_tint(self, model: Any) -> None:
        """Write each slot's tint color and opacity to the shapes of its worlds when anything changed."""
        tint_signature = (
            self._layout_signature(),
            *((slot.shown, slot.opacity, slot.tint, slot.color) for slot in self.layout.slots),
        )
        if tint_signature == self._tint_signature or model.shape_color is None or model.shape_world is None:
            return
        self._tint_signature = tint_signature
        if self._base_colors is None:
            self._base_colors = model.shape_color.numpy().copy()
            opacity = getattr(model, "shape_opacity", None)
            self._base_opacity = None if opacity is None else opacity.numpy().copy()
        worlds = model.shape_world.numpy()
        slot_of_shape = self.layout.slot_of_env(worlds)
        colors = self._base_colors.copy()
        opacity = np.ones(len(worlds), dtype=np.float32) if self._base_opacity is None else self._base_opacity.copy()
        for slot in self.layout.slots[1:]:
            if slot.shown:
                mask = slot_of_shape == slot.index
                colors[mask] = self._base_colors[mask] * (1.0 - slot.tint) + np.asarray(slot.color) * slot.tint
                opacity[mask] = display_opacity(slot.opacity)
        model.shape_color = wp.array(colors, dtype=wp.vec3, device=model.shape_color.device)
        model.shape_opacity = wp.array(opacity, dtype=wp.float32, device=model.shape_color.device)

    def apply_materials(self, viewer: Any) -> None:
        """Drop the native textures of tinted ghosts and fade their metallic shading out as the tint rises.

        Textures multiply the shape color and switch on or off in Newton's shader, so keeping them for a nearly full
        tint made the last step to 1.0 jump. Dropping them for any tint above 0 keeps the whole slider smooth.

        Newton rebuilds its shape batches, and with them the native materials, whenever the visible worlds change, so
        the native materials are re-read from every batch the panel has not seen yet.

        Args:
            viewer: Newton GL viewer whose shape batches are modified.
        """
        batches = getattr(viewer, "_shape_instances", None)
        if not batches:
            return
        flat = tuple((slot.tint if slot.shown and slot.tint > 0.0 else 0.0) for slot in self.layout.slots)
        signature = (flat, self._layout_signature(), tuple(id(batch) for batch in batches.values()))
        if signature == self._material_signature:
            return
        self._material_signature = signature
        known = {id(batch) for batch in batches.values()}
        self._native_materials = {k: v for k, v in self._native_materials.items() if k in known}
        for batch in batches.values():
            if id(batch) not in self._native_materials:
                self._native_materials[id(batch)] = (batch, batch.materials.numpy().copy())
            native = self._native_materials[id(batch)][1]
            worlds = batch.worlds.numpy()
            slot_of_instance = self.layout.slot_of_env(worlds)
            materials = native.copy()
            for slot in self.layout.slots[1:]:
                if flat[slot.index]:
                    mask = slot_of_instance == slot.index
                    materials[mask, TEXTURE_ENABLE] = 0.0
                    materials[mask, METALLIC] = native[mask, METALLIC] * (1.0 - flat[slot.index])
            batch.materials = wp.array(materials, dtype=wp.vec4, device=batch.materials.device)
        # Newton uploads instance materials only while the model is flagged as changed
        viewer.model_changed = True

    def _layout_signature(self) -> tuple:
        """Identify how environments map to slots, which changes whenever a checkpoint is loaded or unloaded."""
        return (self.layout.slice_size, tuple(slot.index for slot in self.layout.active_slots))

    def consume_slots_changed(self) -> bool:
        """Return whether slots were filled, emptied, or shown/hidden since the last call."""
        signature = (self._layout_signature(), tuple(slot.shown for slot in self.layout.slots))
        changed = signature != self._shown_signature
        self._shown_signature = signature
        return changed

    def draw_slot_header(self, imgui: Any, slot: GhostSlot) -> None:
        """Draw a slot's color swatch (an outline for the reference) and its role and label on one line."""
        if slot.index == 0:
            # The reference keeps its own colors and is always shown, so it gets an outline, not a swatch or checkbox.
            corner = imgui.get_cursor_screen_pos()
            imgui.dummy(imgui.ImVec2(14, 14))
            imgui.get_window_draw_list().add_rect(
                corner,
                imgui.ImVec2(corner.x + 14, corner.y + 14),
                imgui.get_color_u32(imgui.ImVec4(0.85, 0.85, 0.85, 1.0)),
                0.0,
                0,
                1.5,
            )
            if imgui.is_item_hovered():
                imgui.set_tooltip("The reference: drawn in its own colors, opaque, and always shown")
        else:
            color = slot.color if slot.color is not None else (0.8, 0.8, 0.8)
            imgui.color_button(
                "##swatch", imgui.ImVec4(*color, 1.0), imgui.ColorEditFlags_.no_tooltip, imgui.ImVec2(14, 14)
            )
        imgui.same_line()
        role = "Reference" if slot.index == 0 else f"Ghost {slot.index}"
        imgui.text(f"{role}: {slot.label}")

    def draw_slot_appearance(self, imgui: Any, slot: GhostSlot) -> None:
        """Draw a ghost slot's opacity and tint sliders in a collapsed tree."""
        imgui.set_next_item_open(False, imgui.Cond_.appearing)
        if imgui.tree_node("Appearance"):
            _, slot.opacity = imgui.slider_float("Opacity", slot.opacity, 0.1, MAX_GHOST_OPACITY)
            if imgui.is_item_hovered():
                imgui.set_tooltip("How solid this ghost looks. 1.0 is nearly opaque")
            _, slot.tint = imgui.slider_float("Tint", slot.tint, 0.0, 1.0)
            if imgui.is_item_hovered():
                imgui.set_tooltip(
                    "Blends toward the ghost color. Any tint above 0 drops native textures, and metal shading fades out"
                )
            imgui.tree_pop()
