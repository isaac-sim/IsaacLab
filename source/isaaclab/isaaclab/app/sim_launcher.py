# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Resolve configured consumers, then launch their required process runtimes."""

from __future__ import annotations

import argparse
import os
import sys
import warnings
from collections.abc import Generator
from contextlib import ExitStack, contextmanager
from copy import copy
from typing import Any, TypeVar

import torch
from isaaclab_newton.physics import NewtonCfg, VBDSolverCfg
from isaaclab_ov.physics import OvPhysxCfg
from isaaclab_ov.renderers import ovrtx_launch
from isaaclab_visualizers.newton import NewtonGLBackendCfg
from isaaclab_visualizers.rerun import RerunBackendCfg
from isaaclab_visualizers.viser import ViserBackendCfg

from ..envs.utils.video_recorder_cfg import CAPTURE_VISUALIZER_TYPES, VideoRecorderCfg, parse_video_source
from ..physics.physics_manager_cfg import PhysicsCfg
from ..renderers.rtx_renderer_cfg import decode_render_settings
from ..scene.interactive_scene_cfg import InteractiveSceneCfg
from ..sensors.camera.camera_cfg import CameraCfg
from ..sensors.sensor_base_cfg import SensorBaseCfg
from ..sim.simulation_cfg import BackendCfg, SimulationCfg, prepare_simulation
from ..sim.spawners.sensors.sensors_cfg import PinholeCameraCfg
from ..utils.configclass import _SCALARS, config_items, map_config_children
from ..utils.device import resolve_device, set_cuda_device
from ..utils.math import create_rotation_matrix_from_view, quat_from_matrix
from ..visualizers import ImageViewCfg, VisualizerBackendCfg, VisualizerCfg
from ..visualizers.visualizer_cfg import (
    VISUALIZER_ALIAS_OPTIONS,
    VISUALIZER_ALIASES,
)
from .logging_utils import apply_python_logging_level, ensure_console_handlers, resolve_python_logging_level

_ConfigT = TypeVar("_ConfigT")
_VIEWER_BACKENDS = {"newton": NewtonGLBackendCfg, "rerun": RerunBackendCfg, "viser": ViserBackendCfg}


def add_launcher_args(parser: argparse.ArgumentParser, *, visualizers: tuple[str, ...] | None = None) -> None:
    """Add device, logging, reproducibility and viewer options.

    Omit ``--viz`` for headless runs. Selected viewers use their settings from
    :attr:`~isaaclab.sim.SimulationCfg.visualizer_cfgs`.

    Args:
        parser: Argument parser to extend.
        visualizers: Restrict the script to one of these viewer names. By default, accept
            comma-separated selections such as ``--viz newton,viser``.
    """

    def parse_viewers(value: str) -> list[str]:
        if value == "none":
            warnings.warn("Omit --viz instead of passing --viz none.", FutureWarning, stacklevel=2)
            return []
        if visualizers is not None and value not in visualizers:
            raise argparse.ArgumentTypeError(f"Expected one of {visualizers}.")
        return value.split(",")

    group = parser.add_argument_group("launcher arguments")
    group.add_argument("--device", help="cpu, cuda or cuda:N. Defaults to the task device, or cpu on macOS.")
    group.add_argument(
        "--visualizer",
        "--viz",
        type=parse_viewers,
        default=[],
        metavar="{" + ",".join(visualizers) + "}" if visualizers else None,
        help="Omit to run headlessly." if visualizers else "Select viewers (comma-separated). Omit to run headlessly.",
    )
    group.add_argument("--verbose", action="store_true", help="Enable verbose logging.")
    group.add_argument("--info", action="store_true", help="Enable info logging.")
    group.add_argument("--deterministic", action="store_true", help="Request deterministic simulation and rendering.")
    group.add_argument("--max_visible_envs", type=int, default=argparse.SUPPRESS, help="Limit visible environments.")


def _recording_viewer(
    recorder: VideoRecorderCfg, viewers: list[VisualizerCfg], configured: list[VisualizerCfg]
) -> VisualizerCfg | None:
    """Bind this recording to a displayed or configured producer. Scene sensors need no viewer."""
    if isinstance(recorder.source, ImageViewCfg):
        if isinstance(recorder.source.source, str):
            return None
        owners = [viewer for viewer in configured if viewer.view is recorder.source]
        if len(owners) != 1:
            raise ValueError("A recorded perspective view requires exactly one configured visualizer.")
        producer = next((viewer for viewer in viewers if viewer.view is recorder.source), owners[0])
        if producer.backend:
            return producer
        return producer.replace(backend=_VIEWER_BACKENDS[CAPTURE_VISUALIZER_TYPES[0]]())

    kind, name, channel = parse_video_source(recorder.source)
    if kind == "sensor":
        return None
    name = name or next(
        (v.backend.visualizer_type for v in viewers if v.backend.visualizer_type in CAPTURE_VISUALIZER_TYPES),
        CAPTURE_VISUALIZER_TYPES[0],
    )
    if name not in CAPTURE_VISUALIZER_TYPES:
        raise ValueError(
            f"Cannot record video source {recorder.source!r}: the {name!r} visualizer streams to a viewer and"
            " has no frame capture. Use 'viz:newton' or 'sensor:<name>'."
        )
    recorder.source = f"viz:{name}:{channel}" if channel else f"viz:{name}"
    for producer in viewers + configured:
        if producer.backend and producer.backend.visualizer_type == name:
            break
    else:
        template = configured[0] if configured else VisualizerCfg()
        producer = template.replace(backend=_VIEWER_BACKENDS[name]())
    if channel == "streaming_view":
        producer.streaming_view = True
    return producer


def _declare_viewer_camera(
    scenes: list[InteractiveSceneCfg], index: int, viewer: VisualizerCfg, scope: ExitStack | None
):
    """Declare the viewer's RTX camera when starting in RTX or offering the interactive switch."""
    backend = viewer.backend
    if not isinstance(backend, NewtonGLBackendCfg):
        return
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


def validate_launch(cfg, launcher_args: argparse.Namespace | dict | None = None) -> tuple[Any, ...]:
    """Prepare configured consumers and reject incompatible runtimes without starting them.

    Preview launcher selections without changing the supplied declarations.
    Task-run enumeration and :func:`launch_simulation` use this same preparation step.

    Args:
        cfg: Configuration tree declaring physics, renderers, visualizers, and recorders.
        launcher_args: Parsed launcher arguments.

    Returns:
        Selected configurations, including cameras required by viewers.

    Raises:
        ValueError: If selections are invalid or configured runtimes cannot share one process.
    """
    _, configs = _resolve_launch(cfg, launcher_args, scope=None)
    return configs


_BACKENDS = (BackendCfg, PhysicsCfg, VisualizerBackendCfg)
_CONSUMERS = (*_BACKENDS, SimulationCfg, InteractiveSceneCfg, VisualizerCfg, SensorBaseCfg, VideoRecorderCfg)


def _declare_viewers(sim, templates, declarations, names, scope):
    """Select windows and recorder producers before discovering renderer dependencies."""
    viewers = sim.visualizer_cfgs if sim else []
    configured = viewers + [v for v in templates if not v.backend]
    if isinstance(names, str):
        names = names.split(",")
    if names == ["none"]:
        warnings.warn("Use an empty visualizer selection to run headlessly.", FutureWarning, stacklevel=2)
        names = []
    if names is not None:
        viewers = []
        for alias in dict.fromkeys(names):
            name = VISUALIZER_ALIASES.get(alias, alias)
            if name not in _VIEWER_BACKENDS:
                raise ValueError(f"Invalid visualizer selection: {names}. Expected one of {tuple(_VIEWER_BACKENDS)}.")
            if sim is None:
                continue
            options = VISUALIZER_ALIAS_OPTIONS.get(alias, {})
            matches = [v for v in sim.visualizer_cfgs if v.backend.visualizer_type == name]
            if not matches:
                matches = [v.replace(backend=_VIEWER_BACKENDS[name](**options)) for v in templates or [VisualizerCfg()]]
            elif options:
                matches = [v.replace(backend=v.backend.replace(**options)) for v in matches]
            viewers.extend(matches)
        if sim is not None:
            sim.visualizer_cfgs = viewers
    for recorder in (node for node in declarations if isinstance(node, VideoRecorderCfg)):
        producer = _recording_viewer(recorder, viewers, configured)
        if producer is not None and not any(viewer is producer for viewer in viewers):
            if sim is None:
                raise ValueError("A viewer recording requires a SimulationCfg.")
            viewers.append(producer.replace(headless=True))
    scenes = [node for node in declarations if isinstance(node, InteractiveSceneCfg)]
    if scenes:
        for index, viewer in enumerate(viewers):
            _declare_viewer_camera(scenes, index, viewer, scope)
    return viewers


def _resolve_launch(cfg, launcher_args, *, scope):
    """Only the live launch commits selections. Validation projects the affected declarations."""
    launcher_args = vars(launcher_args) if isinstance(launcher_args, argparse.Namespace) else launcher_args
    if launcher_args is None:
        launcher_args = {}
    max_visible = launcher_args.get("max_visible_envs")
    if max_visible is not None and max_visible < 0:
        raise ValueError("--max_visible_envs must be non-negative.")
    cfg = SimulationCfg() if cfg is None else cfg
    physics = None
    if name := launcher_args.get("physics"):
        physics = {
            "physx": OvPhysxCfg,
            "ovphysx": OvPhysxCfg,
            "newton_mjwarp": NewtonCfg,
            "newton_vbd": lambda: NewtonCfg(solver_cfg=VBDSolverCfg()),
        }[name]()
    device = launcher_args.get("device")
    if launcher_args.get("distributed", False):
        rank = int(os.getenv("LOCAL_RANK", "0")) + int(os.getenv("JAX_LOCAL_RANK", "0"))
        device = f"cuda:{rank}" if rank < torch.cuda.device_count() else "cuda:0"
    elif sys.platform == "darwin" and not device:
        device = "cpu"
    solver = type(getattr(physics, "solver_cfg", None))
    simulation = None
    prepared = None
    visited = {}
    consumers = []
    selected_viewers = ()

    def expand(node):
        if scope is not None or isinstance(node, (SimulationCfg, InteractiveSceneCfg)):
            return map_config_children(node, visit)
        for _, child in config_items(node):
            visit(child)
        return node

    def visit(node, _key=None):
        nonlocal simulation, prepared
        if type(node) in _SCALARS:
            return node
        key = id(node)
        if key in visited:
            return visited[key]
        if not isinstance(node, _CONSUMERS):
            visited[key] = node
            visited[key] = expand(node)
            return visited[key]
        if physics is not None and isinstance(node, PhysicsCfg):
            if type(node) is not type(physics) or type(getattr(node, "solver_cfg", None)) is not solver:
                node = physics
        if isinstance(node, SimulationCfg):
            if simulation is not None:
                raise ValueError("Launch each SimulationCfg with its own scene in a separate launch_simulation scope.")
            # Commit the selected simulation fields only after engine requirements have been checked.
            simulation, prepared = node, copy(node)
            prepared.device = device or node.device
            prepared.physics = node.physics or physics
            consumers.append(prepared)
            visited[key] = node
            return node
        if scope is None and (
            isinstance(node, (InteractiveSceneCfg, VideoRecorderCfg))
            or isinstance(node, VisualizerCfg)
            and not any(node is viewer for viewer in selected_viewers)
        ):
            node = copy(node)
        if isinstance(node, CameraCfg) and isinstance(node.render_settings, dict):
            # Remove compatibility with dictionaries assigned after construction in Isaac Lab 3.3.
            if scope is None:
                node = copy(node)
            node.render_settings = decode_render_settings(node.render_settings)
        if isinstance(node, VisualizerCfg) and max_visible is not None:
            node.max_visible_envs = max_visible
        visited[key] = node
        consumers.append(node)
        return node

    resolved = visit(cfg)
    templates = prepare_simulation(prepared, preview=scope is None) if prepared else []
    selected_viewers = _declare_viewers(prepared, templates, consumers, launcher_args.get("visualizer"), scope)
    # Newly discovered consumers are appended in dependency order.
    for node in consumers:
        if not isinstance(node, _BACKENDS):
            expand(node)

    configs = tuple(consumers)
    startup = ovrtx_launch.resolve(configs, prepared)
    if scope is not None:
        device = prepared.device if prepared else device
        if device is not None:
            if device.startswith("cuda") and not torch.cuda.is_available():
                raise RuntimeError(f"Device '{device}' requires CUDA, which is not available; pass --device cpu.")
            launcher_args["device"] = resolve_device(device)
            if launcher_args.get("distributed", False):
                set_cuda_device(device)
        scope.enter_context(ovrtx_launch.start(startup))
        if simulation is not None:
            simulation.physics = prepared.physics
            simulation.device = prepared.device
            simulation.visualizer_cfgs = prepared.visualizer_cfgs
            simulation.default_visualizer_cfg = None
    return resolved, configs


@contextmanager
def launch_simulation(
    cfg: _ConfigT,
    launcher_args: argparse.Namespace | dict | None = None,
) -> Generator[_ConfigT, None, None]:
    """Context manager that launches the appropriate simulation runtime for *cfg*.

    Resolves configured consumers and registers required schemas before stage creation.

    Resolve viewer and physics choices on the same config used to construct the simulation::

        with launch_simulation((sim_cfg, scene_cfg), args_cli) as (sim_cfg, scene_cfg):
            sim = SimulationContext(sim_cfg)
            scene = InteractiveScene(scene_cfg, sim)

    Args:
        cfg: Concrete config tree declaring backend, renderer, and sensor requirements.
        launcher_args: Parsed launcher arguments, typically the script's ``args_cli``. Besides the
            arguments added by :func:`add_launcher_args`, the following keys are read when a script
            contributes them:

            * ``physics``: Backend selector applied to every physics config in *cfg*. A config
              already of that backend (and, for Newton, that solver) keeps the values the caller
              set. A different backend is replaced.

    Yields:
        The resolved configuration tree. Mutable configs are updated in place. Use the yielded
        value when a selector can replace the root itself, such as a bare physics config or a
        tuple containing one.
    """
    launcher_args = {} if launcher_args is None else launcher_args
    launcher_args = vars(launcher_args) if isinstance(launcher_args, argparse.Namespace) else launcher_args
    python_logging_level = resolve_python_logging_level(launcher_args)
    apply_python_logging_level(python_logging_level)
    ensure_console_handlers(python_logging_level)

    from ..sim.simulation_context import SimulationContext

    with ExitStack() as scope:
        resolved, _ = _resolve_launch(cfg, launcher_args, scope=scope)
        previous_context = SimulationContext.instance()
        try:
            yield resolved
        finally:
            context = SimulationContext.instance()
            if context is not None and context is not previous_context:
                SimulationContext.clear_instance()
