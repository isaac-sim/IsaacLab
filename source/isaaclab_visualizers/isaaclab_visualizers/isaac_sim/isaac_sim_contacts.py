# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Contact arrows of the scene's contact sensors, drawn as meshes in the viewer's OVRTX scene."""

from __future__ import annotations

from typing import Any

import warp as wp

from isaaclab_visualizers.contact_arrows import contact_sensor_arrows
from isaaclab_visualizers.overlay_meshes import OverlayMeshPublisher

_NAME = "contacts"
_COLOR = (0.0, 1.0, 0.0)
_WIDTH = 0.03
"""Arrow width [m], wider than the Newton viewer's so the arrows read from the viewer's default distance."""


class ContactOverlay:
    """Draws an arrow at every contact above its sensor's force threshold, for every viewport at once.

    The switch is set from the host's HTTP thread, but the meshes are written only by :meth:`update`, which Isaac
    Lab's loop calls, because the renderer's scene belongs to that loop.
    """

    def __init__(self, renderer: Any, prefix: str) -> None:
        """Create the overlay.

        Args:
            renderer: The OVRTX renderer whose scene shows the arrows.
            prefix: Mesh path prefix, unique to the owning visualizer.
        """
        self._renderer = renderer
        self._meshes = OverlayMeshPublisher(prefix)
        self._shown = False
        self._drawn = False
        self._length_scale = self._width_scale = 1.0
        self._resized = False

    @property
    def length_scale(self) -> float:
        """Length of the arrows relative to the default."""
        return self._length_scale

    @length_scale.setter
    def length_scale(self, scale: float) -> None:
        self._length_scale, self._resized = float(scale), True  # redrawn on the next update, also while paused

    @property
    def width_scale(self) -> float:
        """Width of the arrows relative to the default."""
        return self._width_scale

    @width_scale.setter
    def width_scale(self, scale: float) -> None:
        self._width_scale, self._resized = float(scale), True

    @property
    def shown(self) -> bool:
        """Whether the arrows are switched on."""
        return self._shown

    def toggle(self) -> bool:
        """Switch the arrows on or off; return the new state. Safe to call from any thread."""
        self._shown = not self._shown
        return self._shown

    def update(self, sim: Any, env_ids: Any, physics_backend: str | None) -> bool:
        """Draw the arrows of the current step, or remove them after the switch went off.

        Args:
            sim: The simulation, whose scene data provider lists the contact sensors.
            env_ids: Environments to draw, or ``None`` for all.
            physics_backend: Name of the physics backend.

        Returns:
            Whether the overlay changed although the simulation did not, so the viewports need a new render.
        """
        if not self._shown:
            if self._drawn:
                self._meshes.hide_all((self._renderer,))
                self._drawn = False
                return True
            return False
        sensors = sim.get_scene_data_provider().get_contact_sensors().values()
        arrows = contact_sensor_arrows(sensors, env_ids, physics_backend)
        changed = not self._drawn or self._resized  # a running simulation outdates the cameras by itself
        self._resized = False
        width = _WIDTH * self._width_scale
        if arrows is None:
            self._meshes.record(_NAME, None, None, None, width, False, arrow=True)
        else:
            starts, ends = arrows
            ends = starts + (ends - starts) * self._length_scale
            starts, ends = (wp.from_torch(points.contiguous(), dtype=wp.vec3) for points in (starts, ends))
            self._meshes.record(_NAME, starts, ends, _COLOR, width, False, arrow=True)
        self._meshes.publish((self._renderer,))
        self._drawn = True
        return changed

    def close(self) -> None:
        """Remove the arrows from the shared renderer's scene."""
        self._shown = False
        self.update(None, None, None)
