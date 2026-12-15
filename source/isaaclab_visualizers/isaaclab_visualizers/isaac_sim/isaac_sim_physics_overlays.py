# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Newton's physics overlays (joints, centers of mass, inertia boxes, springs) in the Isaac Sim viewer's OVRTX scene.

Newton's viewer builds these overlays from its model as line and point batches. A windowless Newton viewer here logs
them each frame, and :class:`~isaaclab_visualizers.overlay_meshes.OverlayMeshPublisher` turns every batch into one
mesh in the viewer's OVRTX scene, so an overlay costs a handful of prims however many environments it covers. Centers
of mass, which Newton draws as points, become small three-axis crosses.
"""

from __future__ import annotations

import logging
from typing import Any

import torch
import warp as wp

from isaaclab_visualizers.overlay_meshes import OverlayMeshPublisher

logger = logging.getLogger(__name__)

OVERLAYS = {
    "joints": ("show_joints", "Show Joints", "Joint frames and axes"),
    "com": ("show_com", "Show Center of Mass", "A cross at each body's center of mass"),
    "inertia_boxes": ("show_inertia_boxes", "Show Inertia Boxes", "Each body's equivalent inertia box"),
    "springs": ("show_springs", "Show Springs", "Spring connections of deformable bodies"),
}
"""Overlay key: (Newton viewer flag, Controls tab label, tooltip)."""

_COM_WIDTH = 0.2
"""Width of a center-of-mass cross's arms, relative to the cross's size."""


def _recording_viewer_type() -> type:
    from newton.viewer import ViewerNull

    class RecordingViewer(ViewerNull):
        """Windowless Newton viewer that hands its line, arrow and point batches to a publisher."""

        capture: OverlayMeshPublisher | None = None

        def log_lines(self, name, starts, ends, colors, width=0.01, hidden=False):
            if self.capture is not None:
                self.capture.record(name, starts, ends, colors, width, hidden, arrow=False)

        def log_arrows(self, name, starts, ends, colors, width=0.01, hidden=False):
            if self.capture is not None:
                self.capture.record(name, starts, ends, colors, width, hidden, arrow=True)

        def log_points(self, name, points, radii=None, colors=None, hidden=False):
            if self.capture is None:
                return
            if hidden or points is None or not len(points):
                self.capture.record(name, None, None, None, 0.01, True, arrow=False)
                return
            size = float(radii) if isinstance(radii, (int, float)) else 0.02
            centers = wp.to_torch(points)
            axes = torch.eye(3, device=centers.device, dtype=centers.dtype) * size
            starts = (centers[:, None, :] - axes[None]).reshape(-1, 3).contiguous()
            ends = (centers[:, None, :] + axes[None]).reshape(-1, 3).contiguous()
            if isinstance(colors, wp.array):
                colors = wp.from_torch(wp.to_torch(colors).repeat_interleave(3, dim=0).contiguous(), dtype=wp.vec3)
            self.capture.record(
                name,
                wp.from_torch(starts, dtype=wp.vec3),
                wp.from_torch(ends, dtype=wp.vec3),
                colors,
                size * _COM_WIDTH,
                False,
                arrow=False,
            )

    return RecordingViewer


class PhysicsOverlays:
    """Newton's physics overlays for every viewport of the Isaac Sim viewer.

    The switches are set from the host's HTTP thread, but the meshes are written only by :meth:`update`, which Isaac
    Lab's loop calls. Nothing is built or written until an overlay is switched on.

    Args:
        sim: The simulation, which builds the Newton model of the scene that the overlays are drawn from.
        renderer: The OVRTX renderer whose scene shows the overlays.
        prefix: Mesh path prefix, unique to the owning visualizer.
    """

    def __init__(self, sim: Any, renderer: Any, prefix: str) -> None:
        self._sim = sim
        self._renderer = renderer
        self._meshes = OverlayMeshPublisher(prefix)
        self.shown: dict[str, bool] = dict.fromkeys(OVERLAYS, False)
        """Which overlays are switched on, by key of :data:`OVERLAYS`."""
        self._viewer = None
        self._backend = None
        self._mapping = None
        self._drawn = False
        self._drawn_as: tuple[frozenset[str], tuple[int, ...] | None] | None = None
        """Overlays and worlds of the last draw, to tell when a paused viewer needs a new render."""
        self._worlds: tuple[int, ...] | None = None
        self.error: str | None = None
        """Why the overlays cannot be drawn, once building the Newton model failed; ``None`` while they can."""

    def set(self, key: str, shown: bool) -> None:
        """Switch one overlay on or off. Safe to call from any thread."""
        if key in self.shown:
            self.shown[key] = bool(shown)

    def update(self, env_ids: Any) -> bool:
        """Draw the switched-on overlays for the current step, or remove them once all are off.

        Args:
            env_ids: Environments to draw, or ``None`` for all.

        Returns:
            Whether the overlays changed although the simulation did not, so the viewports need a new render.
        """
        shown = {key for key, on in self.shown.items() if on}
        if not shown or self.error is not None:
            if self._drawn:
                self._meshes.hide_all((self._renderer,))
                self._drawn = False
                self._drawn_as = None
                return True
            return False
        viewer = self._viewer or self._create_viewer()
        if viewer is None:
            return False
        worlds = None if env_ids is None else tuple(int(env) for env in env_ids)
        if worlds != self._worlds:
            viewer.set_visible_worlds(worlds, reflow=False)
            self._worlds = worlds
        for key, (flag, _, _) in OVERLAYS.items():
            setattr(viewer, flag, key in shown)
        viewer.capture = self._meshes
        try:
            # Only the overlays are needed, not the per-shape instances that log_state also updates.
            viewer._log_non_shape_state(self._state())
        finally:
            viewer.capture = None
        self._meshes.publish((self._renderer,))
        # a running simulation outdates the cameras by itself; a paused one needs a render when the overlays change
        drawn = (frozenset(shown), worlds)
        changed = drawn != self._drawn_as
        self._drawn_as = drawn
        self._drawn = True
        return changed

    def close(self) -> None:
        """Remove the overlays from the shared renderer's scene."""
        self.shown = dict.fromkeys(OVERLAYS, False)
        if self._drawn:
            self._meshes.hide_all((self._renderer,))
            self._drawn = False
            self._drawn_as = None

    def _create_viewer(self):
        """Build the Newton model of the scene and a windowless viewer over it; on failure, record why."""
        try:
            from isaaclab_newton.physics import NewtonBackendCfg

            sim = self._sim
            self._backend = sim.get_or_create_backend(NewtonBackendCfg(physics_cfg=sim.cfg.physics, device=sim.device))
            self._mapping = sim.get_scene_data_provider().create_mapping(list(self._backend.model.body_label))
            viewer = _recording_viewer_type()()
            viewer.set_model(self._backend.model)
            # The bodies are at Isaac Lab's poses, which already place each environment; Newton's viewer would
            # otherwise spread the worlds apart for display and the overlays would miss their robots.
            viewer.set_world_offsets((0.0, 0.0, 0.0))
            viewer.up_axis = 2  # Z-up
            viewer.scaling = 1.0
        except Exception as error:  # noqa: BLE001 - the viewer keeps running without these overlays
            self.error = f"Physics overlays are unavailable: {error}"
            logger.warning("[IsaacSimVisualizer] %s", self.error, exc_info=True)
            return None
        self._viewer = viewer
        return viewer

    def _state(self):
        """The Newton state with the bodies at the poses of the current step."""
        from isaaclab.scene_data import SceneDataFormat

        state = self._backend.state_0
        poses = SceneDataFormat.Transform()
        provider = self._sim.get_scene_data_provider()
        if provider.get_transforms(poses, mapping=self._mapping, count=self._backend.model.body_count):
            state.body_q = poses.transforms
        return state
