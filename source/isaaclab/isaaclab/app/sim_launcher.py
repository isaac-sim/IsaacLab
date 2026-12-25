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
import warnings
from collections.abc import Generator
from contextlib import ExitStack, contextmanager
from typing import Any

import torch
from isaaclab_newton.physics import NewtonCfg, VBDSolverCfg
from isaaclab_ov.physics import OvPhysxCfg
from isaaclab_visualizers.newton import NewtonGLBackendCfg
from isaaclab_visualizers.rerun import RerunBackendCfg
from isaaclab_visualizers.viser import ViserBackendCfg

from ..envs.utils.video_recorder_cfg import CAPTURE_VISUALIZER_TYPES, VideoRecorderCfg, parse_video_source
from ..physics.physics_manager_cfg import PhysicsCfg
from ..scene.interactive_scene_cfg import InteractiveSceneCfg
from ..sensors.camera.camera_cfg import CameraCfg
from ..sensors.sensor_base_cfg import SensorBaseCfg
from ..sim.simulation_cfg import BackendCfg, SimulationCfg, select_visualizers
from ..sim.spawners.sensors.sensors_cfg import PinholeCameraCfg
from ..utils.configclass import _SCALARS, config_items, map_config_children, walk_config
from ..utils.device import resolve_device, set_cuda_device
from ..utils.math import create_rotation_matrix_from_view, quat_from_matrix
from ..utils.string import string_to_callable
from ..visualizers import ImageViewCfg, VisualizerBackendCfg, VisualizerCfg
from ..visualizers.visualizer_cfg import (
    VISUALIZER_ALIAS_OPTIONS,
    VISUALIZER_ALIASES,
)
from .logging_utils import apply_python_logging_level, ensure_console_handlers, resolve_python_logging_level

logger = logging.getLogger(__name__)

_VIEWER_BACKENDS = {"newton": NewtonGLBackendCfg, "rerun": RerunBackendCfg, "viser": ViserBackendCfg}


class SimulationLauncher:
    """Deprecated in 3.2. Declare a static prepare_launch function on the backend instead."""

    device: str | None = None

    def __init__(self, launcher_args: argparse.Namespace | dict | None = None):
        """Start the runtime."""

    @staticmethod
    def resolve_configs(configs: tuple[Any, ...]) -> None:
        """Resolve shared settings before startup."""

    def close(self, exit_code: int = 0) -> None:
        """Release the runtime."""

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        if isinstance(exc, SystemExit):
            self.close(exc.code if isinstance(exc.code, int) else int(exc.code is not None))
        else:
            self.close(130 if isinstance(exc, KeyboardInterrupt) else int(exc is not None))


def add_launcher_args(parser: argparse.ArgumentParser, *, visualizers: tuple[str, ...] | None = None) -> None:
    """Add the simulation-launcher options to *parser*.

    The device, logging, reproducibility and visualizer options are defined here.

    * ``device`` (str): The device to run the simulation on: ``cpu``, ``cuda`` (device ID ``0``) or ``cuda:N``.
    * ``visualizer`` (list[str]): Visualizer backends to run. A visualizer configured in
      :attr:`~isaaclab.sim.SimulationCfg.visualizer_cfgs` supplies the settings of its type when selected.
      Valid options are ``rerun``, ``newton`` (``newton_gl`` is an alias) and ``viser``; several can be given
      as a comma-delimited list, for example ``--viz rerun,newton,viser``.
    * ``max_visible_envs`` (int): Caps how many environments the visualizers show. More partial visualization
      settings are in :class:`~isaaclab.visualizers.VisualizerCfg`.

    Args:
        parser: Argument parser to extend.
        visualizers: Restrict this application to the listed viewer names.
    """

    def parse_viewers(value: str) -> list[str]:
        if value == "none":
            warnings.warn("Omit --viz instead of passing --viz none.", FutureWarning, stacklevel=2)
            return []
        if visualizers is not None and value not in visualizers:
            raise argparse.ArgumentTypeError(f"Expected one of {visualizers}.")
        return value.split(",")

    arg_group = parser.add_argument_group(
        "launcher arguments",
        description="Simulation device, logging, reproducibility and visualizer options.",
    )
    arg_group.add_argument(
        "--device",
        type=str,
        default=None,
        help=(
            'The device to run the simulation on. Can be "cpu", "cuda", "cuda:N", where N is the device ID.'
            ' Defaults to the task\'s device, or "cpu" on macOS.'
        ),
    )
    arg_group.add_argument(
        "--visualizer",
        "--viz",
        type=parse_viewers,
        default=[],
        metavar="{" + ",".join(visualizers) + "}" if visualizers else None,
        help="Omit to run headlessly." if visualizers else "Select viewers (comma-separated). Omit to run headlessly.",
    )
    arg_group.add_argument(
        "--verbose",
        action="store_true",
        help="Enable verbose-level log output from the simulation.",
    )
    arg_group.add_argument(
        "--info",
        action="store_true",
        help="Enable info-level log output from the simulation.",
    )
    arg_group.add_argument(
        "--deterministic",
        action="store_true",
        default=False,
        help="Request reproducible simulation and rendering.",
    )
    arg_group.add_argument(
        "--max_visible_envs",
        type=int,
        default=argparse.SUPPRESS,
        help="Caps how many environments the visualizers show.",
    )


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


def _declare_viewer_camera(scene: InteractiveSceneCfg, index: int, viewer: VisualizerCfg) -> None:
    """Declare the viewer's RTX camera when starting in RTX or offering the interactive switch."""
    backend = viewer.backend
    if not isinstance(backend, NewtonGLBackendCfg):
        return
    if backend.initial_renderer == "rtx":
        if backend.rtx_camera is False:
            raise ValueError("NewtonGLBackendCfg.initial_renderer='rtx' requires rtx_camera to be enabled.")
    elif not backend.rtx_camera or viewer.headless or viewer.view is not None:
        return

    name = f"viewer_camera_{index}_rtx"
    # The window must open at the camera's aspect ratio; an oversized window is clamped by the window manager.
    viewer.window.size = viewer.window.fit_to_display()
    width, height = viewer.window.size
    rotation = quat_from_matrix(create_rotation_matrix_from_view(
        torch.tensor([viewer.eye]), torch.tensor([viewer.lookat]), "Z", device="cpu"
    ))[0].tolist()  # fmt: skip
    camera = vars(scene).get(name)
    if camera is None:
        camera = CameraCfg(prim_path=f"/World/{name}", data_types=["rgba"], render_on_demand=True)
        setattr(scene, name, camera)
    camera.width, camera.height = width, height
    camera.spawn = PinholeCameraCfg(
        focal_length=viewer.focal_length, vertical_aperture=15.2908, horizontal_aperture=15.2908 * width / height
    )
    camera.offset = CameraCfg.OffsetCfg(pos=viewer.eye, rot=tuple(rotation), convention="opengl")
    camera.renderer_cfg = backend.rtx_renderer_cfg
    camera.background_color = viewer.background_color
    camera.render_settings = {"omni:rtx:quality": ("Int", 0), **backend.rtx_render_settings}
    viewer.streaming_view = True  # The window lists scene cameras, including this one, as view sources.
    backend.rtx_camera_path = camera.prim_path


def validate_launch(cfg, launcher_args: argparse.Namespace | dict | None = None) -> tuple[Any, ...]:
    """Prepare configured consumers and reject incompatible runtimes without starting them.

    Applies launcher selections to the configurations in place.
    Task-run enumeration and :func:`launch_simulation` use this same preparation step.

    Args:
        cfg: Configuration tree declaring physics, renderers, visualizers, and recorders.
        launcher_args: Parsed launcher arguments; derived runtime options are written back.

    Returns:
        Selected configurations, including cameras required by viewers.

    Raises:
        ValueError: If selections are invalid or configured runtimes cannot share one process.
    """
    launcher_args = {} if launcher_args is None else launcher_args
    launcher_args = vars(launcher_args) if isinstance(launcher_args, argparse.Namespace) else launcher_args
    configs, _ = _prepare_launch(cfg, launcher_args)
    return configs


_BACKENDS = (BackendCfg, PhysicsCfg, VisualizerBackendCfg)
_CONSUMERS = (*_BACKENDS, SimulationCfg, InteractiveSceneCfg, VisualizerCfg, SensorBaseCfg, VideoRecorderCfg)


def _select_physics(cfg, name: str):
    """Replace incompatible physics nodes once, preserving matching settings and shared references."""
    physics = {
        "physx": OvPhysxCfg,
        "ovphysx": OvPhysxCfg,
        "newton_mjwarp": NewtonCfg,
        "newton_vbd": lambda: NewtonCfg(solver_cfg=VBDSolverCfg()),
    }[name]()
    solver = type(getattr(physics, "solver_cfg", None))
    visited = {}

    def replace(node, key=None):
        if type(node) in _SCALARS:
            return node
        if isinstance(node, PhysicsCfg):
            if type(node) is type(physics) and type(getattr(node, "solver_cfg", None)) is solver:
                return node
            return physics
        if isinstance(node, _BACKENDS):
            return node
        if id(node) not in visited:
            visited[id(node)] = node
            if isinstance(node, SimulationCfg) and node.physics is None:
                node.physics = physics
            visited[id(node)] = map_config_children(node, replace)
        return visited[id(node)]

    return replace(cfg)


def _collect(cfg, kinds, *, leaves=_BACKENDS):
    """Backend settings are opaque. Only consumers in the active graph request runtimes."""

    def children(node):
        return () if isinstance(node, leaves) else config_items(node)

    return tuple(node for _, node in walk_config(cfg, children=children) if isinstance(node, kinds))


def _parse_selection(names):
    """Keep configured windows when no selector was supplied and disable them for an empty selection."""
    if names is None:
        return None
    if isinstance(names, str):
        names = names.split(",")
    if names == ["none"]:
        warnings.warn("Use an empty visualizer selection to run headlessly.", FutureWarning, stacklevel=2)
        return {}
    selection = {}
    for name in names:
        backend = VISUALIZER_ALIASES.get(name, name)
        if backend not in _VIEWER_BACKENDS:
            raise ValueError(f"Invalid visualizer selection: {names}. Expected one of {tuple(_VIEWER_BACKENDS)}.")
        _, options = selection.setdefault(backend, (_VIEWER_BACKENDS[backend], {}))
        options.update(VISUALIZER_ALIAS_OPTIONS.get(name, {}))
    return selection


def _declare_viewers(declarations, selection):
    """Bind recording sources and refresh viewer cameras before discovering runtime dependencies."""
    simulations = [node for node in declarations if isinstance(node, SimulationCfg)]
    scene = next((node for node in declarations if isinstance(node, InteractiveSceneCfg)), None)
    configured = [viewer for sim in simulations for viewer in select_visualizers(sim, selection)]
    viewers = [viewer for sim in simulations for viewer in sim.visualizer_cfgs]
    for recorder in (node for node in declarations if isinstance(node, VideoRecorderCfg)):
        producer = _recording_viewer(recorder, viewers, configured)
        if producer is not None and not any(viewer is producer for viewer in viewers):
            producer = producer.replace(headless=True)
            simulations[0].visualizer_cfgs.append(producer)
            viewers.append(producer)

    if scene is not None:
        previous = set()
        for viewer in configured:
            backend = viewer.backend
            if isinstance(backend, NewtonGLBackendCfg) and backend.rtx_camera_path:
                previous.add(backend.rtx_camera_path)
                backend.rtx_camera_path = None
        for index, viewer in enumerate(viewers):
            _declare_viewer_camera(scene, index, viewer)
            if isinstance(viewer.backend, NewtonGLBackendCfg):
                previous.discard(viewer.backend.rtx_camera_path)
        for path in previous:
            vars(scene).pop(path.rsplit("/", 1)[-1], None)


def _prepare_launch(cfg, launcher_args: dict):
    """Finish all selections before collecting dependencies from the resulting graph."""
    max_visible = launcher_args.get("max_visible_envs")
    if max_visible is not None and max_visible < 0:
        raise ValueError("--max_visible_envs must be non-negative.")
    cfg = SimulationCfg() if cfg is None else cfg
    if launcher_args.get("physics"):
        cfg = _select_physics(cfg, launcher_args["physics"])
    roots = (SimulationCfg, InteractiveSceneCfg, VideoRecorderCfg)
    declarations = _collect(cfg, roots, leaves=(*_BACKENDS, *roots))
    _declare_viewers(declarations, _parse_selection(launcher_args.get("visualizer")))

    configs = _collect(cfg, _CONSUMERS)
    dependencies = {}
    for node in configs:
        if isinstance(node, SimulationCfg) and launcher_args.get("device"):
            node.device = launcher_args["device"]
        if isinstance(node, VisualizerCfg) and max_visible is not None:
            node.max_visible_envs = max_visible
        if isinstance(node, _BACKENDS) and node.prepare_launch:
            dependencies.setdefault(node.prepare_launch, []).append(node)
    return configs, [prepare(consumers, configs) for prepare, consumers in dependencies.items()]


@contextmanager
def launch_simulation(
    cfg,
    launcher_args: argparse.Namespace | dict | None = None,
) -> Generator[PhysicsCfg | None, None, None]:
    """Context manager that launches the appropriate simulation runtime for *cfg*.

    Resolves configured consumers before starting their required runtimes. Each runtime starts
    once and closes on exit.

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

            * ``physics``: Backend selector applied to every physics config in *cfg*. A config
              already of that backend (and, for Newton, that solver) keeps the values the caller
              set. A different backend is replaced.
    """
    launcher_args = {} if launcher_args is None else launcher_args
    launcher_args = vars(launcher_args) if isinstance(launcher_args, argparse.Namespace) else launcher_args
    configs, contexts = _prepare_launch(cfg, launcher_args)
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
    if sys.platform == "darwin" and not launcher_args.get("device"):
        logger.warning("No --device given; using 'cpu' because macOS has no CUDA.")
        launcher_args["device"] = "cpu"
    if sim_cfg is not None:
        launcher_args["device"] = launcher_args.get("device") or sim_cfg.device

    from ..sim.simulation_context import SimulationContext

    legacy = dict.fromkeys(
        node.launcher_type
        for node in configs
        if isinstance(node, _BACKENDS) and node.launcher_type and not node.prepare_launch
    )
    launchers = [string_to_callable(name) for name in legacy]
    if launchers:
        warnings.warn("launcher_type is deprecated. Use prepare_launch instead.", DeprecationWarning, stacklevel=2)
        for launcher in launchers:
            launcher.resolve_configs(configs)

    with ExitStack() as stack:
        device = launcher_args.get("device")
        for launcher in launchers:
            device = stack.enter_context(launcher(launcher_args)).device or device
        if device is not None and device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError(f"Device '{device}' requires CUDA, which is not available; pass --device cpu.")
        if device is not None:
            device = resolve_device(device)
            launcher_args["device"] = device
            if sim_cfg is not None:
                sim_cfg.device = device

        for context in contexts:
            stack.enter_context(context)
        previous_context = SimulationContext.instance()
        try:
            yield physics_cfg
        finally:
            context = SimulationContext.instance()
            if context is not None and context is not previous_context:
                SimulationContext.clear_instance()
