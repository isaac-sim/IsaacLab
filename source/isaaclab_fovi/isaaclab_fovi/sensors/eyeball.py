# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""An eyeball that marks a foveated camera in the Newton viewer windows, turned with the camera's gaze."""

from __future__ import annotations

import logging
from typing import Any, ClassVar

import torch
import warp as wp

from isaaclab.sim import SimulationContext
from isaaclab.utils.assets import ISAACLAB_NUCLEUS_DIR, check_file_path, retrieve_file_path
from isaaclab.utils.math import quat_apply, quat_from_matrix, quat_mul

logger = logging.getLogger(__name__)

EYEBALL_USD = f"{ISAACLAB_NUCLEUS_DIR}/Foveated/active_camera_eyeball.usda"
"""FOVI-Dex's eyeball on the Nucleus server, about 24 mm across, with its cornea facing +Z."""
EYEBALL_SCALE = 2.0
"""Scale of the drawn eyeball: 48 mm across, which leaves a gap between eyes 65 mm apart."""
EYEBALL_FRONT = 0.0127
"""Distance from the eyeball's centre to the front of its cornea, as authored [m]."""
EYEBALL_CLEARANCE = 0.002
"""Gap from the front of the drawn cornea to the camera [m]."""


def gaze_matrix(angles_deg: torch.Tensor) -> torch.Tensor:
    """Pan-then-tilt rotations of gazes (tilt, pan) [deg], shape (N, 2), as (N, 3, 3) matrices that turn a camera's
    optical axis (ROS +Z) onto each line of sight; the Torch twin of the gaze kernels' ``gaze_rotation``."""
    tilt, pan = angles_deg.float().deg2rad().unbind(-1)
    x, y, z = -tilt.cos() * pan.sin(), -tilt.sin(), tilt.cos() * pan.cos()
    pitch, roll = torch.atan2(x, z), torch.atan2(-y, torch.hypot(x, z))
    cp, sp, cr, sr = pitch.cos(), pitch.sin(), roll.cos(), roll.sin()
    zero = torch.zeros_like(cp)
    rows = (cp, sp * sr, sp * cr), (zero, cr, -sr), (-sp, cp * sr, cp * cr)
    return torch.stack([torch.stack(row, dim=-1) for row in rows], dim=-2)


class ViewerEyeball:
    """Draw FOVI-Dex's eyeball at each of a camera's environments in every Newton viewer window, as mesh instances
    that the cameras' own images never see. The cornea sits just behind the camera, and the eyeball turns with the
    gaze.

    The asset's iris fibers and veins are curves, which the viewer could only draw as lines that surfaces do not hide,
    so they would show through the eyeball; the iris keeps its base, collarette and limbal ring.
    """

    _parts: ClassVar[list[tuple[str, list, list[int], tuple[float, float, float], float, float]] | None] = None
    """Each mesh's name, points, triangle indices, color, opacity and roughness, read from :data:`EYEBALL_USD` once."""
    _available: ClassVar[bool | None] = None
    """Whether :data:`EYEBALL_USD` exists, checked once."""

    def __init__(self, name: str, sim: SimulationContext):
        """Create the eyeball, drawn under the viewer path ``name`` in ``sim``'s Newton viewer windows."""
        self.name = name
        self._sim = sim
        self._windows: dict[int, Any] = {}
        """The Newton viewer windows the meshes are registered in, by identity."""
        self._arrays: list[wp.array] = []
        """The logged arrays, which stay alive until the next draw replaces them."""

    @classmethod
    def available(cls) -> bool:
        """Whether :data:`EYEBALL_USD` exists, locally or on the Nucleus server, checked once per process. A warning
        is logged when it does not, and the cameras then draw no eyeball."""
        if cls._available is None:
            cls._available = check_file_path(EYEBALL_USD) != 0
            if not cls._available:
                logger.warning("The eyeball asset is not available, so no eyeball is drawn: %s", EYEBALL_USD)
        return cls._available

    @classmethod
    def parts(cls) -> list[tuple[str, list, list[int], tuple[float, float, float], float, float]]:
        """The eyeball's meshes: name, points, triangle indices, color, opacity and roughness."""
        if cls._parts is None:
            # USD comes from Kit when the selected backends start it, so it is imported once the simulation runs.
            from pxr import Usd, UsdGeom, UsdShade

            parts = []
            stage = Usd.Stage.Open(retrieve_file_path(EYEBALL_USD))  # The traversal needs the stage alive.
            for prim in stage.Traverse():
                material = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()[0]
                if not material or not prim.IsA(UsdGeom.Mesh):
                    continue
                shader = material.ComputeSurfaceSource()[0]
                mesh = UsdGeom.Mesh(prim)
                counts, indices = mesh.GetFaceVertexCountsAttr().Get(), mesh.GetFaceVertexIndicesAttr().Get()
                triangles, start = [], 0
                for count in counts:
                    # A fan of triangles from each face's first vertex.
                    for k in range(start + 1, start + count - 1):
                        triangles += [indices[start], indices[k], indices[k + 1]]
                    start += count
                points = [tuple(point) for point in mesh.GetPointsAttr().Get()]
                color = tuple(float(value) for value in shader.GetInput("diffuseColor").Get())
                opacity, roughness = (float(shader.GetInput(key).Get()) for key in ("opacity", "roughness"))
                parts.append((prim.GetName(), points, triangles, color, opacity, roughness))
            cls._parts = parts
        return cls._parts

    def windows(self) -> list[Any]:
        """The open Newton viewer windows, each with the eyeball's meshes registered."""
        windows = []
        for visualizer in self._sim.visualizers:
            window = getattr(visualizer, "_viewer", None)
            if visualizer.cfg.backend.visualizer_type != "newton" or window is None:
                continue
            if id(window) not in self._windows:
                for part, points, triangles, *_ in self.parts():
                    window.log_mesh(
                        f"/isaaclab_fovi/eyeball/{part}",
                        wp.array(points, dtype=wp.vec3, device=window.device),
                        wp.array(triangles, dtype=wp.int32, device=window.device),
                        hidden=True,
                    )
                self._windows[id(window)] = window
            windows.append(window)
        return windows

    def draw(self, positions: torch.Tensor, mounts: torch.Tensor, gazes: torch.Tensor, image_frame: torch.Tensor):
        """Draw an eyeball at each camera.

        Args:
            positions: The cameras' positions [m], shape (N, 3).
            mounts: The cameras' orientations (x, y, z, w) before the gaze, ROS convention, shape (N, 4).
            gazes: The cameras' gazes (tilt, pan) [deg], shape (N, 2).
            image_frame: Rotation from the upright image frame, in which gazes are measured, to the camera's frame,
                shape (3, 3).
        """
        windows = self.windows()
        if not windows:
            return
        frame = image_frame.to(gazes.device, torch.float32)
        turn = quat_from_matrix(frame @ gaze_matrix(gazes) @ frame.T)
        quats = quat_mul(mounts.float(), turn)
        forward = quat_apply(quats, positions.new_tensor((0.0, 0.0, 1.0)).expand(len(positions), -1).float())
        centres = positions.float() - forward * (EYEBALL_FRONT * EYEBALL_SCALE + EYEBALL_CLEARANCE)
        poses = torch.cat((centres, quats), dim=-1).cpu().numpy()
        count = len(positions)
        self._arrays = []
        for window in windows:
            xforms = wp.array(poses, dtype=wp.transform, device=window.device)
            scales = wp.array([wp.vec3(EYEBALL_SCALE)] * count, dtype=wp.vec3, device=window.device)
            self._arrays += [xforms, scales]
            for part, _, _, color, opacity, roughness in self.parts():
                colors = wp.array([wp.vec3(*color)] * count, dtype=wp.vec3, device=window.device)
                materials = wp.array([wp.vec4(roughness, 0.0, 0.0, 0.0)] * count, dtype=wp.vec4, device=window.device)
                opacities = wp.array([opacity] * count, dtype=wp.float32, device=window.device)
                window.log_instances(
                    f"{self.name}/{part}",
                    f"/isaaclab_fovi/eyeball/{part}",
                    xforms,
                    scales,
                    colors,
                    materials,
                    opacities=opacities,
                )
                self._arrays += [colors, materials, opacities]

    def hide(self) -> None:
        """Hide the eyeball in every window it was drawn in."""
        for window in self._windows.values():
            for part, *_ in self.parts():
                window.log_instances(
                    f"{self.name}/{part}", f"/isaaclab_fovi/eyeball/{part}", None, None, None, None, hidden=True
                )
        self._arrays = []
