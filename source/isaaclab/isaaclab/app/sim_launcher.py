# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Resolve configured consumers, then launch their required process runtimes."""

from __future__ import annotations

import argparse
import logging
import os
import sys
import traceback
import warnings
from collections.abc import Generator, Mapping
from contextlib import contextmanager
from dataclasses import is_dataclass
from types import SimpleNamespace
from typing import Any

import torch
from isaaclab_isaacsim.physics import PhysxCfg
from isaaclab_isaacsim.renderers import IsaacRtxRendererCfg
from isaaclab_newton.physics import NewtonCfg, VBDSolverCfg
from isaaclab_ov.physics import OvPhysxCfg
from isaaclab_ov.renderers import OVRTXRendererCfg
from isaaclab_visualizers.kit import KitBackendCfg
from isaaclab_visualizers.newton import NewtonGLBackendCfg
from isaaclab_visualizers.rerun import RerunBackendCfg
from isaaclab_visualizers.viser import ViserBackendCfg

from ..envs.utils.video_recorder_cfg import CAPTURE_VISUALIZER_TYPES, VideoRecorderCfg, parse_video_source
from ..physics.physics_manager_cfg import PhysicsCfg, PhysxAutoCfg, _resolve_physx_auto_cfg
from ..renderers._rtx_renderer_cfg import _resolve_rtx_render_mode, _RtxRenderMode
from ..renderers.renderer_cfg import RendererCfg
from ..scene.interactive_scene_cfg import InteractiveSceneCfg
from ..sensors.camera.camera_cfg import CameraCfg, _render_data_types
from ..sensors.sensor_base_cfg import SensorBaseCfg
from ..sim.simulation_cfg import SimulationCfg
from ..sim.spawners.sensors.sensors_cfg import PinholeCameraCfg
from ..utils.backend_utils import warn_kit_selector
from ..utils.device import set_cuda_device
from ..utils.math import create_rotation_matrix_from_view, quat_from_matrix
from ..utils.string import string_to_callable
from ..visualizers import ImageViewCfg, VisualizerBackendCfg, VisualizerCfg
from ..visualizers.visualizer_cfg import (
    VISUALIZER_ALIAS_OPTIONS,
    VISUALIZER_ALIASES,
    migrate_visualizer_cfgs,
)
from .logging_utils import apply_python_logging_level, ensure_console_handlers, resolve_python_logging_level
from .settings_manager import get_settings_manager

logger = logging.getLogger(__name__)

_KIT_LAUNCHER = "isaaclab_isaacsim.app:KitLauncher"
"""Launcher for Kit needs that no config names, e.g. a default-renderer camera or ``require_kit``."""


class SimulationLauncher:
    """Starts the process runtime a resolved simulation config requires, and stops it.

    A backend package subclasses this and names the subclass in its config's ``launcher_type``.
    :func:`launch_simulation` constructs it, which starts the runtime, and calls :meth:`close` when the
    simulation ends.
    """

    device: str | None = None
    """Simulation device chosen by the runtime, or None to keep the config's device."""

    def __init__(self, launcher_args: argparse.Namespace | dict | None = None):
        """Start the runtime.

        Args:
            launcher_args: Parsed launcher arguments.
        """

    def close(self, exit_code: int = 0) -> None:
        """Stop the runtime.

        Args:
            exit_code: Exit status of the simulation, for runtimes that end the process.
        """


def add_launcher_args(parser: argparse.ArgumentParser) -> None:
    """Add simulation-launcher CLI arguments (``--device``, ``--viz``, etc.) to *parser*.

    The arguments are defined by the Kit launcher, which consumes most of them.
    """
    string_to_callable(_KIT_LAUNCHER).add_launcher_args(parser)


def fuse_kit_args(argv: list[str]) -> list[str]:
    """Fuse ``["--kit_args", "<option-like value>"]`` pairs into single ``--kit_args=<value>`` tokens.

    Argparse rejects a value token that itself looks like an option (starts with ``-`` and contains
    no space) with "expected one argument", and Kit arguments always start with ``--``. Fusing the
    pair into the ``=``-attached form before parsing makes the documented space-separated form work
    for a single Kit argument. All other forms pass through unchanged.

    Args:
        argv: Command-line tokens, excluding the program name.

    Returns:
        Tokens with any affected pair replaced by one fused token.
    """
    fused: list[str] = []
    index = 0
    while index < len(argv):
        token = argv[index]
        next_token = argv[index + 1] if index + 1 < len(argv) else None
        if token == "--kit_args" and next_token is not None and next_token.startswith("-") and " " not in next_token:
            fused.append(f"--kit_args={next_token}")
            index += 2
        else:
            fused.append(token)
            index += 1
    return fused


def _walk_runtime_configs(cfg: Any, replacements: dict[int, Any] | None = None) -> tuple[Any, ...]:
    """Collect runtime configs once per object, preserving aliases when replacing automatic backends."""
    replacements = {} if replacements is None else replacements
    visited = {}
    configs = []

    def visit(node):
        if id(node) in visited:
            return visited[id(node)]
        if id(node) in replacements and replacements[id(node)] is not node:
            visited[id(node)] = visit(replacements[id(node)])
            return visited[id(node)]
        visited[id(node)] = node
        if callable(node):
            return node
        if isinstance(node, (PhysicsCfg, RendererCfg, VisualizerBackendCfg)):
            configs.append(node)
            return node
        if isinstance(node, (SimulationCfg, InteractiveSceneCfg, VisualizerCfg, SensorBaseCfg, VideoRecorderCfg)):
            configs.append(node)
        if isinstance(node, tuple):
            children = tuple(visit(child) for child in node)
            if any(old is not new for old, new in zip(node, children, strict=True)):
                visited[id(node)] = children
            return visited[id(node)]
        if is_dataclass(node) or isinstance(node, (argparse.Namespace, SimpleNamespace)):
            children = vars(node)
            items = ((name, value) for name, value in children.items() if not name.startswith("_"))
        elif isinstance(node, (Mapping, list)):
            children = node
            items = enumerate(node) if isinstance(node, list) else node.items()
        else:
            return node
        for name, child in items:
            replacement = visit(child)
            if replacement is not child:
                children[name] = replacement
        return node

    visit(cfg)
    return tuple(configs)


def _wants_rtx_viewer_camera(visualizer: VisualizerCfg) -> bool:
    """Return whether a Newton GL window should get an OVRTX viewer camera in its scene."""
    backend = visualizer.backend
    if not isinstance(backend, NewtonGLBackendCfg):
        return False
    if backend.initial_renderer == "rtx":
        if backend.rtx_camera is False:
            raise ValueError("NewtonGLBackendCfg.initial_renderer='rtx' requires rtx_camera to be enabled.")
        return True  # Starting in RTX needs the camera for a recording-only window or one with a view as well.
    if visualizer.headless or visualizer.view is not None:
        return False
    # opt-in: the camera costs startup time and frame rate even while OpenGL is shown
    return bool(backend.rtx_camera)


def _declare_viewer_camera(
    scene_cfg: InteractiveSceneCfg, viewer_index: int, visualizer: VisualizerCfg
) -> tuple[str, VisualizerCfg, tuple[int, int], bool]:
    """Add the OVRTX camera a Newton GL window shows in its RTX view to the scene.

    Returns:
        The camera name, the visualizer, and the window size and ``streaming_view`` it declared, which a Kit run
        restores when it drops the camera.
    """
    name = f"viewer_camera_{viewer_index}_rtx"
    declared = (visualizer.window.size, visualizer.streaming_view)
    # The window must open at the camera's aspect ratio; an oversized window is clamped by the window manager.
    visualizer.window.size = visualizer.window.fit_to_display()
    width, height = visualizer.window.size
    rotation = quat_from_matrix(create_rotation_matrix_from_view(
        torch.tensor([visualizer.eye]), torch.tensor([visualizer.lookat]), "Z", device="cpu"
    ))[0].tolist()  # fmt: skip
    vars(scene_cfg)[name] = CameraCfg(
        prim_path=f"/World/{name}", width=width, height=height, data_types=["rgba"],
        spawn=PinholeCameraCfg(
            focal_length=visualizer.focal_length, vertical_aperture=15.2908,
            horizontal_aperture=15.2908 * width / height,
        ),
        offset=CameraCfg.OffsetCfg(pos=visualizer.eye, rot=tuple(rotation), convention="opengl"),
        renderer_cfg=visualizer.backend.rtx_renderer_cfg, background_color=visualizer.background_color,
        render_on_demand=True,
        render_settings={"omni:rtx:quality": ("Int", 0), **visualizer.backend.rtx_render_settings},
    )  # fmt: skip
    visualizer.streaming_view = True  # The window lists scene cameras, including this one, as view sources.
    visualizer.backend.rtx_camera_path = f"/World/{name}"
    return name, visualizer, *declared


def _renders_minimal(camera: CameraCfg) -> bool:
    """Return whether a camera's render settings, outputs, and processor inputs resolve to RTX Minimal."""
    try:
        mode, _ = _resolve_rtx_render_mode(camera.render_settings, _render_data_types(camera))
    except ValueError:
        # Camera creation may still drop a processor whose input Minimal cannot render, such as PPISP when the
        # camera has no PPISP attributes, and it reports any conflict that remains.
        return False
    return mode == _RtxRenderMode.MINIMAL


def _ovrtx_minimal_only(
    configs: tuple[Any, ...], scene_cfg: InteractiveSceneCfg | None, viewers: list[VisualizerCfg]
) -> bool:
    """Return whether OVRTX can start with only RTX Minimal available.

    OVRTX fixes its available render modes when its first native renderer starts. Every configuration that uses
    the OVRTX runtime must therefore be a renderer of declared cameras, only cameras may render with it, and every
    such camera must render in Minimal mode, counting viewer cameras and the renderer inputs of tensor processors.

    Args:
        configs: Resolved runtime configurations, including declared viewer cameras.
        scene_cfg: Scene declaring viewer cameras, or None when the configuration has no scene.
        viewers: Selected visualizers.
    """
    sensors = [
        node
        for node in configs
        if isinstance(node, SensorBaseCfg) and isinstance(getattr(node, "renderer_cfg", None), OVRTXRendererCfg)
    ]
    consumers = [
        node
        for node in configs
        if isinstance(node, (PhysicsCfg, RendererCfg, VisualizerBackendCfg))
        and node.launcher_type == OVRTXRendererCfg.launcher_type
    ]
    return (
        bool(sensors)
        # A lidar keeps every mode available, including when it shares a camera's renderer configuration.
        and all(isinstance(sensor, CameraCfg) for sensor in sensors)
        and all(any(sensor.renderer_cfg is consumer for sensor in sensors) for consumer in consumers)
        and all(_renders_minimal(camera) for camera in sensors)
        # Without a scene, a requested viewer camera cannot be declared and may be created after startup.
        and not (scene_cfg is None and any(_wants_rtx_viewer_camera(viewer) for viewer in viewers))
    )


def validate_launch(  # noqa: C901
    cfg, launcher_args: argparse.Namespace | dict | None = None
) -> tuple[tuple[Any, ...], tuple[str, ...]]:
    """Prepare configured consumers and reject incompatible runtimes without starting them.

    Applies launcher selections and resolves automatic physics/renderer configurations in place.
    Task-run enumeration and :func:`launch_simulation` use this same preparation step.

    Args:
        cfg: Configuration tree declaring physics, renderers, visualizers, and recorders.
        launcher_args: Parsed launcher arguments; derived runtime options are written back.

    Returns:
        Resolved runtime configurations and the components requiring Isaac Sim / Kit.

    Raises:
        ValueError: If selections are invalid or configured runtimes cannot share one process.
    """
    launcher_args = {} if launcher_args is None else launcher_args
    launcher_args = vars(launcher_args) if isinstance(launcher_args, argparse.Namespace) else launcher_args
    max_visible = launcher_args.get("max_visible_envs")
    if max_visible is not None and max_visible < 0:
        raise ValueError("--max_visible_envs must be non-negative.")
    livestream = launcher_args.get("livestream", -1)
    livestream = int(os.environ.get("LIVESTREAM", 0) if livestream is None or int(livestream) < 0 else livestream)
    if livestream not in (0, 1, 2):
        raise ValueError(f"Invalid livestream mode: {livestream}. Expected 0 (disabled), 1, or 2.")
    cfg = SimulationCfg() if cfg is None else cfg
    physics = None
    if launcher_args.get("physics"):
        physics_options = {
            "physx": lambda: PhysxAutoCfg(isaacsim_physx=PhysxCfg(), ovphysx=OvPhysxCfg()),
            "isaacsim_physx": PhysxCfg,
            "ovphysx": OvPhysxCfg,
            "newton_mjwarp": NewtonCfg,
            "newton_vbd": lambda: NewtonCfg(solver_cfg=VBDSolverCfg()),
        }
        warn_kit_selector(launcher_args["physics"], stacklevel=3)
        physics = physics_options[launcher_args["physics"]]()
    visualizer_types = {
        "kit": KitBackendCfg,
        "newton": NewtonGLBackendCfg,
        "rerun": RerunBackendCfg,
        "viser": ViserBackendCfg,
    }
    selection = launcher_args.get("visualizer")
    if isinstance(selection, str):
        selection = selection.split(",")
    if selection is not None:
        alias_options = {}
        for name in selection:
            alias_options.update(VISUALIZER_ALIAS_OPTIONS.get(name, {}))
        selection = list(dict.fromkeys(VISUALIZER_ALIASES.get(name, name) for name in selection))
        if selection == ["none"]:
            selection = []
        if any(name not in visualizer_types for name in selection):
            raise ValueError(f"Invalid visualizer selection: {selection}. Expected one of {tuple(visualizer_types)}.")
        if livestream and not selection:
            raise ValueError("Livestreaming requires the Kit visualizer; visualizer=none disables it.")

    configs = _walk_runtime_configs(cfg)
    configured = []
    simulations = [node for node in configs if isinstance(node, SimulationCfg)]
    for node in simulations:
        if node.physics is None and physics is not None:
            node.physics = physics
        if launcher_args.get("device"):
            node.device = launcher_args["device"]
        node.visualizer_cfgs = migrate_visualizer_cfgs(node.visualizer_cfgs, node.default_visualizer_cfg)
        node.default_visualizer_cfg = None
        declarations = node.visualizer_cfgs or [VisualizerCfg()]
        viewers = []
        for viewer in node.visualizer_cfgs:
            if isinstance(viewer.backend, list) and viewer.backend:
                viewers.extend(viewer.replace(backend=backend) for backend in viewer.backend)
            elif not viewer.backend and selection:
                viewers.extend(viewer.replace(backend=visualizer_types[name]()) for name in selection)
            else:
                viewers.append(viewer)
        node.visualizer_cfgs = viewers
        configured.extend(node.visualizer_cfgs)
        template = node.visualizer_cfgs[0] if node.visualizer_cfgs else VisualizerCfg()
        if selection is not None:
            viewers = []
            for name in selection:
                viewers.extend(
                    [
                        viewer
                        for viewer in node.visualizer_cfgs
                        if viewer.backend and viewer.backend.visualizer_type == name
                    ]
                    or [viewer.replace(backend=visualizer_types[name]()) for viewer in declarations]
                )
            node.visualizer_cfgs = viewers
            if alias_options:  # a name that also chose how the window starts, such as newton_rtx
                for viewer in node.visualizer_cfgs:
                    if isinstance(viewer.backend, NewtonGLBackendCfg):
                        for option, value in alias_options.items():
                            setattr(viewer.backend, option, value)
        if livestream or launcher_args.get("xr", False):
            if not any(isinstance(viewer.backend, KitBackendCfg) for viewer in node.visualizer_cfgs):
                node.visualizer_cfgs.append(
                    template.replace(backend=KitBackendCfg(), headless=bool(launcher_args.get("xr", False)))
                )
        node.visualizer_cfgs = [viewer for viewer in node.visualizer_cfgs if viewer.backend]

    viewers = [viewer for sim in simulations for viewer in sim.visualizer_cfgs]
    for recorder in (node for node in configs if isinstance(node, VideoRecorderCfg)):
        if isinstance(recorder.source, ImageViewCfg):
            if isinstance(recorder.source.source, str):
                continue
            owners = [viewer for viewer in configured if viewer.view is recorder.source]
            if len(owners) != 1:
                raise ValueError("A recorded perspective view requires exactly one configured visualizer.")
            producer = next((viewer for viewer in viewers if viewer.view is recorder.source), owners[0])
            if not producer.backend:
                producer = producer.replace(backend=NewtonGLBackendCfg())
        else:
            kind, name, channel = parse_video_source(recorder.source)
            if kind == "sensor":
                continue
            name = name or next(
                (v.backend.visualizer_type for v in viewers if v.backend.visualizer_type in CAPTURE_VISUALIZER_TYPES),
                "newton",
            )
            if name not in CAPTURE_VISUALIZER_TYPES:
                raise ValueError(
                    f"Cannot record video source {recorder.source!r}: the {name!r} visualizer streams to a viewer and"
                    " has no frame capture. Use 'viz:kit', 'viz:newton', or 'sensor:<name>'."
                )
            recorder.source = f"viz:{name}:{channel}" if channel else f"viz:{name}"
            producer = next(
                (
                    viewer
                    for viewer in viewers + configured
                    if viewer.backend and viewer.backend.visualizer_type == name
                ),
                None,
            )
            if producer is None:
                template = configured[0] if configured else VisualizerCfg()
                producer = template.replace(backend=visualizer_types[name]())
            if channel == "streaming_view":
                producer.streaming_view = True
            if name == "kit":
                launcher_args["enable_cameras"] = True
        if not any(viewer is producer for viewer in viewers):
            producer = producer.replace(headless=True)
            simulations[0].visualizer_cfgs.append(producer)
            viewers.append(producer)

    # Declare RTX perspective cameras before scene construction; runtime viewers only borrow their output.
    scene_cfg = next((node for node in configs if isinstance(node, InteractiveSceneCfg)), None)
    # A Newton window can switch its main view to an OVRTX camera, which must already exist in the scene.
    implicit_viewer_cameras: list[tuple[str, VisualizerCfg, tuple[int, int], bool]] = []
    for viewer_index, visualizer in enumerate(viewers):
        if scene_cfg is not None and _wants_rtx_viewer_camera(visualizer):
            implicit_viewer_cameras.append(_declare_viewer_camera(scene_cfg, viewer_index, visualizer))
    configs = _walk_runtime_configs(cfg)
    replacements = {id(node): physics for node in configs if isinstance(node, PhysicsCfg) and physics is not None}
    configs = tuple(replacements.get(id(node), node) for node in configs)
    # Decide the process runtime before resolving automatic physics and renderer backends.
    kit_sources = []
    launcher_args["kit_visualizer"] = False
    launcher_args.setdefault("enable_cameras", False)
    if not any(isinstance(node, PhysicsCfg) for node in configs):
        kit_sources.append("the default Isaac Sim / Kit runtime")
    for node in configs:
        if isinstance(node, PhysxAutoCfg) and node.ovphysx is None:
            kit_sources.append("Isaac Sim PhysX physics (PhysxCfg)")
        elif isinstance(node, CameraCfg) and (
            node.renderer_cfg is None or node.renderer_cfg.renderer_type in ("default", "isaac_rtx")
        ):
            kit_sources.append("a Kit-based renderer (IsaacRtxRendererCfg)")
        elif isinstance(node, (PhysicsCfg, RendererCfg, VisualizerBackendCfg)) and node.launcher_type == _KIT_LAUNCHER:
            kit_sources.append("the Kit visualizer" if isinstance(node, VisualizerBackendCfg) else type(node).__name__)
        elif isinstance(node, VisualizerCfg) and isinstance(node.backend, KitBackendCfg):
            launcher_args["kit_visualizer"] |= not node.headless
            launcher_args["enable_cameras"] |= node.streaming_view or node.headless
    for enabled, source in (
        (launcher_args.get("experience"), "an explicit Kit experience"),
        (livestream, "livestreaming"),
        (launcher_args.get("require_kit"), "the caller's explicit Kit requirement"),
    ):
        if enabled:
            kit_sources.append(source)
    kit_sources = tuple(dict.fromkeys(kit_sources))
    auto_rtx_cameras = tuple(
        node
        for node in configs
        if isinstance(node, CameraCfg) and getattr(node.renderer_cfg, "renderer_type", None) == "auto_rtx"
    )
    for node in configs:
        if isinstance(node, PhysxAutoCfg):
            replacements[id(node)] = _resolve_physx_auto_cfg(node, bool(kit_sources))
        elif isinstance(node, RendererCfg) and node.renderer_type == "auto_rtx":
            renderer = IsaacRtxRendererCfg() if kit_sources else OVRTXRendererCfg()
            if kit_sources and hasattr(node, "global_settings"):
                renderer.global_settings = node.global_settings
            replacements[id(node)] = renderer
        elif isinstance(node, VisualizerCfg) and max_visible is not None:
            node.max_visible_envs = max_visible

    configs = _walk_runtime_configs(cfg, replacements)
    for camera in auto_rtx_cameras:
        camera._forward_deprecated_renderer_fields()
    if kit_sources and implicit_viewer_cameras:
        # The OVRTX runtime cannot share a process with Kit, so a Kit run keeps the OpenGL view only.
        for name, visualizer, window_size, streaming_view in implicit_viewer_cameras:
            vars(scene_cfg).pop(name, None)
            visualizer.window.size, visualizer.streaming_view = window_size, streaming_view
            visualizer.backend.rtx_camera_path = None
        configs = _walk_runtime_configs(cfg, replacements)
    if kit_sources:
        for node in configs:
            if isinstance(node, OvPhysxCfg):
                conflict = "OvPhysX physics (OvPhysxCfg)"
            elif isinstance(node, OVRTXRendererCfg) or (
                isinstance(node, NewtonGLBackendCfg) and node.initial_renderer == "rtx"
            ):
                conflict = "the OVRTX runtime (OVRTXRendererCfg or the newton visualizer's initial_renderer='rtx')"
            else:
                continue
            raise ValueError(
                f"Invalid backend combination: {conflict} cannot be used together with Isaac Sim / Kit "
                f"({', '.join(kit_sources)}). Use Kit-compatible physics with IsaacRtxRendererCfg, "
                "or remove the Kit requirements and use a kitless renderer/visualizer."
            )
    minimal_only = _ovrtx_minimal_only(configs, scene_cfg, viewers)
    for node in configs:
        if isinstance(node, OVRTXRendererCfg):
            node._minimal_only = minimal_only
    launcher_args["livestream"] = livestream
    launcher_args["enable_cameras"] |= any(
        isinstance(node, CameraCfg)
        and (node.renderer_cfg is None or node.renderer_cfg.renderer_type in ("default", "isaac_rtx"))
        for node in configs
    )

    return configs, kit_sources


@contextmanager
def launch_simulation(
    cfg,
    launcher_args: argparse.Namespace | dict | None = None,
) -> Generator[PhysicsCfg | None, None, None]:
    """Context manager that launches the appropriate simulation runtime for *cfg*.

    Resolves configured consumers before starting their required runtimes. Each runtime starts
    once and closes on exit. Cameras are auto-enabled for Kit-renderer sensors.

    Resolve viewer and physics choices on the same config used to construct the simulation::

        sim_cfg = SimulationCfg()
        with launch_simulation(sim_cfg, args_cli):
            sim = SimulationContext(sim_cfg)

    Yields the resolved physics config when a caller needs to adjust solver settings before construction.

    Args:
        cfg: Concrete config tree declaring backend, renderer, and sensor requirements.
        launcher_args: Parsed launcher arguments, typically the script's ``args_cli``. Besides the
            arguments added by :func:`add_launcher_args`, the following keys are read when a script
            contributes them:

            * ``physics``: Backend selector applied to every physics config in *cfg*.
            * ``require_kit``: Whether the caller needs Kit for a reason *cfg* cannot express, e.g.
              a tool that reaches a Kit-only extension API. This is additive -- it can only turn a
              kitless launch into a Kit one, never the reverse, so a config that already needs Kit
              still launches it when the key is absent or ``False``.
    """
    launcher_args = {} if launcher_args is None else launcher_args
    launcher_args = vars(launcher_args) if isinstance(launcher_args, argparse.Namespace) else launcher_args
    configs, kit_sources = validate_launch(cfg, launcher_args)
    sim_cfg = next((node for node in configs if isinstance(node, SimulationCfg)), None)
    physics_cfg = next((node for node in configs if isinstance(node, PhysicsCfg)), None)

    python_logging_level = resolve_python_logging_level(launcher_args)
    apply_python_logging_level(python_logging_level)
    ensure_console_handlers(python_logging_level)

    # Resolve the device before any launcher or physics init: --device, else this rank's GPU, else the config's.
    if launcher_args.get("distributed", False):
        local_rank = int(os.getenv("LOCAL_RANK", "0")) + int(os.getenv("JAX_LOCAL_RANK", "0"))
        num_visible_gpus = torch.cuda.device_count()
        # A launcher may mask each rank to one GPU; otherwise use its local device index.
        launcher_args["device"] = f"cuda:{local_rank}" if local_rank < num_visible_gpus else "cuda:0"
        set_cuda_device(launcher_args["device"])
        logger.info("Distributed device resolved to %s (local_rank=%d)", launcher_args["device"], local_rank)
    if (
        sys.platform == "darwin"
        and launcher_args.get("device") == "cpu"
        and not launcher_args.get("device_explicit", False)
    ):
        # the --device default on macOS, which has no CUDA
        logger.warning("No --device given; using 'cpu' because macOS has no CUDA.")
    if sim_cfg is not None:
        launcher_args["device"] = launcher_args.get("device") or sim_cfg.device

    livestream = launcher_args.get("livestream", -1)
    livestream = int(os.environ.get("LIVESTREAM", 0) if livestream is None or int(livestream) < 0 else livestream)
    xr = (
        launcher_args.get("xr", False) is True or os.environ.get("XR", "0") == "1"
    )  # the XR flag or environment variable
    if kit_sources and not livestream and not xr:
        # Livestreaming and XR need Kit and have no replacement yet, so they do not warn.
        warnings.warn(
            f"Running on Isaac Sim (Kit) is deprecated in 3.1 and will be removed in 3.2 ({', '.join(kit_sources)}). "
            "Use Newton or OvPhysX physics, the OVRTX or Newton Warp renderer, and the Newton GL visualizer.",
            FutureWarning,
            stacklevel=3,
        )
    launcher_types = [_KIT_LAUNCHER] if kit_sources else []
    launcher_types += [
        node.launcher_type
        for node in configs
        if isinstance(node, (PhysicsCfg, RendererCfg, VisualizerBackendCfg)) and node.launcher_type
    ]
    launchers = [string_to_callable(launcher_type)(launcher_args) for launcher_type in dict.fromkeys(launcher_types)]
    # after the launchers, so a started Kit already backs the settings
    device = launcher_args.get("device")
    for launcher in launchers:
        device = launcher.device or device
    if device is not None and device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(f"Device '{device}' requires CUDA, which is not available; pass --device cpu.")
    if device == "cuda":
        cuda_device = get_settings_manager().get("/physics/cudaDevice")
        device = f"cuda:{max(0, int(cuda_device) if cuda_device is not None else 0)}"
    if device is not None:
        launcher_args["device"] = device
        if sim_cfg is not None:
            sim_cfg.device = device

    from ..sim.simulation_context import SimulationContext

    previous_context = SimulationContext.instance()
    exit_code = 0
    try:
        yield physics_cfg
    except KeyboardInterrupt:
        exit_code = 130
        raise
    except SystemExit as exc:
        # keep the status of ``sys.exit(n)`` in the block; Kit would otherwise exit with 0
        exit_code = exc.code if isinstance(exc.code, int) else int(exc.code is not None)
        raise
    except Exception:
        exit_code = 1
        traceback.print_exc()
        raise
    finally:
        # Release runtime consumers before a launcher can terminate the process.
        context = SimulationContext.instance()
        if context is not None and context is not previous_context:
            SimulationContext.clear_instance()
        for launcher in reversed(launchers):
            launcher.close(exit_code)
