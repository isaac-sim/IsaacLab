# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Declare scene resources required by the Newton viewer at launch."""

from __future__ import annotations

import os
import sys
from contextlib import ExitStack

import pyglet
import torch
from isaaclab_ov.renderers.ovrtx_renderer_cfg import decode_render_settings

from isaaclab.scene.interactive_scene_cfg import InteractiveSceneCfg
from isaaclab.sensors.camera.camera_cfg import CameraCfg
from isaaclab.sim.spawners.sensors.sensors_cfg import PinholeCameraCfg
from isaaclab.utils.math import create_rotation_matrix_from_view, quat_from_matrix
from isaaclab.visualizers.visualizer_cfg import VisualizerCfg


def declare_viewer_camera(
    scenes: list[InteractiveSceneCfg], index: int, viewer: VisualizerCfg, scope: ExitStack | None
) -> None:
    """Declare the viewer's RTX camera when starting in RTX or offering the interactive switch."""
    backend = viewer.backend
    if backend.initial_renderer == "rtx":
        if backend.rtx_camera is False:
            raise ValueError("NewtonGLBackendCfg.initial_renderer='rtx' requires rtx_camera to be enabled.")
    elif not backend.rtx_camera or viewer.headless or viewer.view is not None:
        return

    if len(scenes) > 1:
        raise ValueError("An RTX viewer camera requires an unambiguous InteractiveSceneCfg.")
    scene = scenes[0]
    name = f"viewer_camera_{index}_rtx"
    if hasattr(scene, name):
        raise ValueError(f"Scene already declares {name!r}, which the selected RTX viewer requires.")

    # Fit the window and camera together, reserving space for window decorations.
    width, height = viewer.window.size
    if sys.platform in ("win32", "darwin") or os.environ.get("DISPLAY"):
        try:
            screen = pyglet.display.get_display().get_default_screen()
        except Exception:
            pass  # The display may be unreachable even when DISPLAY is set.
        else:
            scale = min(1.0, 0.92 * screen.width / width, 0.92 * screen.height / height)
            width, height = max(1, int(width * scale)), max(1, int(height * scale))
            viewer.window.size = (width, height)

    eye, lookat = torch.tensor([viewer.eye]), torch.tensor([viewer.lookat])
    rotation = create_rotation_matrix_from_view(eye, lookat, "Z", device="cpu")
    orientation = tuple(quat_from_matrix(rotation)[0].tolist())
    settings = decode_render_settings(backend.rtx_render_settings)
    if settings.quality is None:
        settings = settings.replace(quality=0)
    backend.rtx_render_settings = settings
    camera = CameraCfg(
        prim_path=f"/World/{name}",
        width=width,
        height=height,
        data_types=["rgba"],
        render_on_demand=True,
        spawn=PinholeCameraCfg(
            focal_length=viewer.focal_length, vertical_aperture=15.2908, horizontal_aperture=15.2908 * width / height
        ),
        offset=CameraCfg.OffsetCfg(pos=viewer.eye, rot=orientation, convention="opengl"),
        background_color=viewer.background_color,
    )
    # The camera and the viewer must reference the same renderer declaration.
    camera.renderer_cfg = backend.rtx_renderer_cfg
    camera.render_settings = settings
    setattr(scene, name, camera)
    if scope is not None:

        @scope.callback
        def release_camera():
            if vars(scene).get(name) is camera:
                delattr(scene, name)
            backend.rtx_camera_path = None

    viewer.streaming_view = True  # The window lists scene cameras, including this one, as view sources.
    backend.rtx_camera_path = camera.prim_path
