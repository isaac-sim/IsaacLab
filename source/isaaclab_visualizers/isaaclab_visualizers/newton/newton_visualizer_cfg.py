# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Configuration classes for the Newton visualizer backend."""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar, Literal

import torch
from isaaclab_ov.renderers import OVRTXRendererCfg, RtxRenderSettingsCfg
from isaaclab_ov.renderers.ovrtx_renderer_cfg import decode_render_settings

from isaaclab.sensors.camera.camera_cfg import CameraCfg
from isaaclab.sim.spawners.sensors.sensors_cfg import PinholeCameraCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import create_rotation_matrix_from_view, quat_from_matrix
from isaaclab.visualizers.visualizer_cfg import VisualizerBackendCfg, VisualizerCfg

if TYPE_CHECKING:
    from contextlib import ExitStack

    from isaaclab.scene import InteractiveSceneCfg

    from .newton_visualizer import NewtonGLVisualizer


@configclass
class NewtonGLBackendCfg(VisualizerBackendCfg):
    """Newton visualizer options: OpenGL rendering and model display, and the optional OVRTX view."""

    class_type: type[NewtonGLVisualizer] | str = "{DIR}.newton_visualizer:NewtonGLVisualizer"
    visualizer_type: str = "newton"
    cloning_contexts: ClassVar[tuple[type | str, ...]] = ("isaaclab_newton.cloner:NewtonReplicateContext",)

    world_spacing: tuple[float, float, float] = (0.0, 0.0, 0.0)
    """Visual spacing between simulation worlds along each axis [m].

    Non-zero axes arrange visible worlds in a compact grid without changing their simulated poses.
    """

    show_joints: bool = False
    """Show joint visualization."""

    show_contacts: bool = False
    """Show contact visualization."""

    show_collision: bool = False
    """Show collision visualization."""

    show_springs: bool = False
    """Show spring visualization."""

    show_inertia_boxes: bool = False
    """Show inertia box visualization."""

    show_com: bool = False
    """Show center of mass visualization."""

    show_particles: bool = True
    """Show simulation particles. Set to False to hide them, for example in a surface-only view."""

    show_lidar_hits: bool = False
    """Show lidar hit visualization. Set to True to copy and draw hits; a dense scan is expensive to upload."""

    particle_color: tuple[float, float, float] | None = None
    """Optional particle color RGB [0, 1]. Uses Newton viewer defaults when ``None``."""

    enable_picking: bool = True
    """Enable right-click dragging with Newton rigid-body solvers.

    Supported coupled solvers may expose dragging through a rigid-body entry.
    Disabled automatically for headless viewers, standalone MPM, and non-Newton
    physics. MPM particles are not pickable.
    """

    enable_shadows: bool = True
    """Enable shadow rendering."""

    enable_sky: bool = True
    """Enable procedural sky rendering when ``background_color`` is ``None``."""

    enable_wireframe: bool = False
    """Enable wireframe rendering."""

    sky_upper_color: tuple[float, float, float] = (0.2, 0.4, 0.6)
    """Sky upper color RGB [0, 1]."""

    sky_lower_color: tuple[float, float, float] = (0.5, 0.6, 0.7)
    """Sky lower color RGB [0, 1]."""

    light_color: tuple[float, float, float] = (1.0, 1.0, 1.0)
    """Light color RGB [0, 1]."""

    rtx_camera: bool | None = None
    """Declare an OVRTX viewer camera so the HUD can switch the main view between Newton GL and OVRTX.

    The camera is added to the scene at launch because scene sensors cannot be added later, and it adds startup
    time and some frame time even while OpenGL is shown, so it is off by default. It renders only while the OVRTX
    view is selected. Enabling it needs the ``ovrtx`` package.
    ``None`` leaves it off unless ``initial_renderer="rtx"`` asks for it (``--viz newton_rtx`` does); ``True`` adds it;
    ``False`` forbids it.
    """

    rtx_camera_path: str | None = None
    """Prim path of the OVRTX viewer camera that launch declared for this window; launch sets it, not users.

    None means the window shows the first scene camera whose prim path starts with ``/World/viewer_camera_``.
    """

    initial_renderer: Literal["opengl", "rtx"] = "opengl"
    """Renderer the window opens with: the Newton OpenGL view or the OVRTX viewer camera.

    ``"rtx"`` requires the OVRTX camera (see :attr:`rtx_camera`) and starts in the RTX view
    that the HUD's Renderer selector otherwise switches to.
    """

    rtx_renderer_cfg: OVRTXRendererCfg = OVRTXRendererCfg()
    """Renderer of the OVRTX viewer camera."""

    rtx_render_settings: RtxRenderSettingsCfg = RtxRenderSettingsCfg()
    """Per-camera RTX settings. The interactive viewer disables convergence by default."""


@configclass
class NewtonGLVisualizerCfg(NewtonGLBackendCfg, VisualizerCfg):
    """Deprecated combined configuration; use ``VisualizerCfg(backend=NewtonGLBackendCfg())``.

    Simulation launch translates this declaration before constructing visualizers.
    """

    backend: NewtonGLBackendCfg = NewtonGLBackendCfg()
    streaming_view: bool = True


@configclass
class NewtonVisualizerCfg(NewtonGLVisualizerCfg):
    """Deprecated Newton GL configuration; use ``VisualizerCfg(backend=NewtonGLBackendCfg())``."""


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
    # The window must open at the camera's aspect ratio; an oversized window is clamped by the window manager.
    viewer.window.size = viewer.window.fit_to_display()
    width, height = viewer.window.size
    rotation = quat_from_matrix(create_rotation_matrix_from_view(
        torch.tensor([viewer.eye]), torch.tensor([viewer.lookat]), "Z", device="cpu"
    ))[0].tolist()  # fmt: skip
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
        offset=CameraCfg.OffsetCfg(pos=viewer.eye, rot=tuple(rotation), convention="opengl"),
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
