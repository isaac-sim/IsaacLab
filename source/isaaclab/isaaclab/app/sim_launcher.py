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
from typing import Any, TypeVar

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
from ..utils.configclass import _SCALARS, map_config_children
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

_ConfigT = TypeVar("_ConfigT")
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

    @staticmethod
    def _start_legacy(configs, args, stack):
        """Translate v3.1 launchers into managed resources before resolving the device."""
        device = args.get("device")
        names = dict.fromkeys(
            cfg.launcher_type for cfg in configs if isinstance(cfg, _BACKENDS) and not cfg.prepare_launch
        )
        launchers = [string_to_callable(name) for name in names if name]
        if launchers:
            warnings.warn("launcher_type is deprecated. Use prepare_launch instead.", DeprecationWarning, stacklevel=3)
        for launcher in launchers:
            launcher.resolve_configs(configs)
        for launcher in launchers:
            device = stack.enter_context(launcher(args)).device or device
        return device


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


def _declare_viewer_camera(scene: InteractiveSceneCfg, index: int, viewer: VisualizerCfg) -> str | None:
    """Declare the viewer's RTX camera when starting in RTX or offering the interactive switch."""
    backend = viewer.backend
    if not isinstance(backend, NewtonGLBackendCfg):
        return None
    if backend.initial_renderer == "rtx":
        if backend.rtx_camera is False:
            raise ValueError("NewtonGLBackendCfg.initial_renderer='rtx' requires rtx_camera to be enabled.")
    elif not backend.rtx_camera or viewer.headless or viewer.view is not None:
        return None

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
    return camera.prim_path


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
    _, configs, _ = _prepare_launch(cfg, launcher_args)
    return configs


_BACKENDS = (BackendCfg, PhysicsCfg, VisualizerBackendCfg)
_CONSUMERS = (*_BACKENDS, SimulationCfg, InteractiveSceneCfg, VisualizerCfg, SensorBaseCfg, VideoRecorderCfg)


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
            previous.discard(_declare_viewer_camera(scene, index, viewer))
        for path in previous:
            vars(scene).pop(path.rsplit("/", 1)[-1], None)


def _prepare_launch(cfg, launcher_args: dict):
    """Visit each config once, deferring simulation and scene contents until viewer selection."""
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
    solver = type(getattr(physics, "solver_cfg", None))
    visited = {}
    consumers = []

    def visit(node, key=None):
        if type(node) in _SCALARS:
            return node
        if physics is not None and isinstance(node, PhysicsCfg):
            if type(node) is not type(physics) or type(getattr(node, "solver_cfg", None)) is not solver:
                node = physics
        if id(node) in visited:
            return visited[id(node)]
        visited[id(node)] = node
        if isinstance(node, _CONSUMERS):
            consumers.append(node)
        else:
            visited[id(node)] = map_config_children(node, visit)
        return visited[id(node)]

    resolved = visit(cfg)
    _declare_viewers(consumers, _parse_selection(launcher_args.get("visualizer")))

    # Each consumer appends its dependencies to this queue. Backends are leaves.
    dependencies = {}
    for node in consumers:
        if isinstance(node, _BACKENDS):
            if node.prepare_launch:
                dependencies.setdefault(node.prepare_launch, []).append(node)
            continue
        if isinstance(node, SimulationCfg):
            if node.physics is None:
                node.physics = physics
            node.device = launcher_args.get("device") or node.device
        elif isinstance(node, VisualizerCfg) and max_visible is not None:
            node.max_visible_envs = max_visible
        map_config_children(node, visit)

    configs = tuple(consumers)
    return resolved, configs, [prepare(nodes, configs) for prepare, nodes in dependencies.items()]


@contextmanager
def launch_simulation(
    cfg: _ConfigT,
    launcher_args: argparse.Namespace | dict | None = None,
) -> Generator[_ConfigT, None, None]:
    """Context manager that launches the appropriate simulation runtime for *cfg*.

    Resolves configured consumers before starting their required runtimes. Each runtime starts
    once and closes on exit.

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
    resolved, configs, contexts = _prepare_launch(cfg, launcher_args)
    sim_cfg = next((node for node in configs if isinstance(node, SimulationCfg)), None)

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

    with ExitStack() as stack:
        device = SimulationLauncher._start_legacy(configs, launcher_args, stack)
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
            yield resolved
        finally:
            context = SimulationContext.instance()
            if context is not None and context is not previous_context:
                SimulationContext.clear_instance()
