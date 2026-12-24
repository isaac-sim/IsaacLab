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
from collections.abc import Generator
from contextlib import ExitStack, contextmanager
from typing import Any

import torch
from isaaclab_newton.physics import NewtonCfg, VBDSolverCfg
from isaaclab_ov.physics import OvPhysxCfg

from ..envs.utils.video_recorder_cfg import CAPTURE_VISUALIZER_TYPES, VideoRecorderCfg, parse_video_source
from ..physics.physics_manager_cfg import PhysicsCfg
from ..scene.interactive_scene_cfg import InteractiveSceneCfg
from ..sensors.camera.camera_cfg import CameraCfg
from ..sensors.sensor_base_cfg import SensorBaseCfg
from ..sim.simulation_cfg import BackendCfg, RuntimeCfg, SimulationCfg, select_visualizers
from ..sim.spawners.sensors.sensors_cfg import PinholeCameraCfg
from ..utils.configclass import instantiate, map_config_children
from ..utils.device import resolve_device, set_cuda_device
from ..utils.math import create_rotation_matrix_from_view, quat_from_matrix
from ..visualizers import ImageViewCfg, VisualizerBackendCfg, VisualizerCfg
from ..visualizers.visualizer_cfg import (
    VISUALIZER_ALIAS_OPTIONS,
    VISUALIZER_ALIASES,
    VISUALIZER_TYPES,
)
from .logging_utils import apply_python_logging_level, ensure_console_handlers, resolve_python_logging_level

logger = logging.getLogger(__name__)


class SimulationLauncher:
    """Optional base for launch services that require no teardown."""

    def __init__(self, cfg: RuntimeCfg, *, launcher_args: dict):
        """Start the service with its declared settings and parsed launcher arguments."""

    def close(self) -> None:
        """Stop the service."""


def add_launcher_args(parser: argparse.ArgumentParser, *, visualizer_choices: list[str] | None = None) -> None:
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
        visualizer_choices: Restrict the script to one of these viewers. Omit to allow comma-separated viewers.
    """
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
        choices=visualizer_choices,
        nargs=1 if visualizer_choices is not None else None,
        type=str if visualizer_choices is not None else lambda value: value.split(","),
        default=[],
        help="Select a viewer. Omit to run without a GUI.",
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
        return producer.replace(backend=VISUALIZER_TYPES[CAPTURE_VISUALIZER_TYPES[0]]())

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
        producer = template.replace(backend=VISUALIZER_TYPES[name]())
    if channel == "streaming_view":
        producer.streaming_view = True
    return producer


def _declare_viewer_camera(scene: InteractiveSceneCfg, index: int, viewer: VisualizerCfg) -> CameraCfg | None:
    """Declare the viewer's RTX camera when starting in RTX or offering the interactive switch."""
    from isaaclab_visualizers.newton import NewtonGLBackendCfg

    backend = viewer.backend
    if not isinstance(backend, NewtonGLBackendCfg):
        return None
    if backend.initial_renderer == "rtx":
        if backend.rtx_camera is False:
            raise ValueError("NewtonGLBackendCfg.initial_renderer='rtx' requires rtx_camera to be enabled.")
    elif not backend.rtx_camera or viewer.headless or viewer.view is not None:
        return None

    name = f"viewer_camera_{index}_rtx"
    # Preflight and launch may prepare the same window twice.
    if backend.rtx_camera_path == f"/World/{name}" and name in vars(scene):
        return vars(scene)[name]
    # The window must open at the camera's aspect ratio; an oversized window is clamped by the window manager.
    viewer.window.size = viewer.window.fit_to_display()
    width, height = viewer.window.size
    rotation = quat_from_matrix(create_rotation_matrix_from_view(
        torch.tensor([viewer.eye]), torch.tensor([viewer.lookat]), "Z", device="cpu"
    ))[0].tolist()  # fmt: skip
    camera = CameraCfg(
        prim_path=f"/World/{name}", width=width, height=height, data_types=["rgba"],
        spawn=PinholeCameraCfg(
            focal_length=viewer.focal_length, vertical_aperture=15.2908,
            horizontal_aperture=15.2908 * width / height,
        ),
        offset=CameraCfg.OffsetCfg(pos=viewer.eye, rot=tuple(rotation), convention="opengl"),
        renderer_cfg=backend.rtx_renderer_cfg, background_color=viewer.background_color,
        render_on_demand=True,
        render_settings={"omni:rtx:quality": ("Int", 0), **backend.rtx_render_settings},
    )  # fmt: skip
    viewer.streaming_view = True  # The window lists scene cameras, including this one, as view sources.
    backend.rtx_camera_path = camera.prim_path
    vars(scene)[name] = camera
    return camera


def validate_launch(  # noqa: C901
    cfg, launcher_args: argparse.Namespace | dict | None = None
) -> tuple[Any, ...]:
    """Prepare configured consumers and reject incompatible runtimes without starting them.

    Applies launcher selections to the configurations in place.
    Task-run enumeration and :func:`launch_simulation` use this same preparation step.

    Args:
        cfg: Configuration tree declaring physics, renderers, visualizers, and recorders.
        launcher_args: Parsed launcher arguments; derived runtime options are written back.

    Returns:
        Resolved runtime configurations.

    Raises:
        ValueError: If selections are invalid or configured runtimes cannot share one process.
    """
    launcher_args = {} if launcher_args is None else launcher_args
    launcher_args = vars(launcher_args) if isinstance(launcher_args, argparse.Namespace) else launcher_args
    max_visible = launcher_args.get("max_visible_envs")
    if max_visible is not None and max_visible < 0:
        raise ValueError("--max_visible_envs must be non-negative.")
    cfg = SimulationCfg() if cfg is None else cfg
    physics = None
    if launcher_args.get("physics"):
        physics_options = {
            "physx": OvPhysxCfg,
            "ovphysx": OvPhysxCfg,
            "newton_mjwarp": NewtonCfg,
            "newton_vbd": lambda: NewtonCfg(solver_cfg=VBDSolverCfg()),
        }
        physics = physics_options[launcher_args["physics"]]()
    names = launcher_args.get("visualizer")
    selection = None
    if names is not None:
        if isinstance(names, str):
            names = names.split(",")
        selection = {}
        for name in names:
            backend = VISUALIZER_ALIASES.get(name, name)
            if backend not in VISUALIZER_TYPES:
                raise ValueError(f"Invalid visualizer selection: {names}. Expected one of {tuple(VISUALIZER_TYPES)}.")
            selection.setdefault(backend, {}).update(VISUALIZER_ALIAS_OPTIONS.get(name, {}))

    configured = []
    configs = []
    runtimes = []
    visited = {}
    selected_physics = physics and (type(physics), type(getattr(physics, "solver_cfg", None)))

    def visit(node: Any, key: Any = None) -> Any:
        # Keep settings on matching backends and share one replacement across all other aliases.
        if selected_physics and isinstance(node, PhysicsCfg):
            if (type(node), type(getattr(node, "solver_cfg", None))) != selected_physics:
                node = physics
        if id(node) in visited:
            return visited[id(node)]
        visited[id(node)] = node
        if isinstance(node, RuntimeCfg):
            if node not in runtimes:
                runtimes.append(node)
                configs.append(node)
            return node
        if isinstance(node, (BackendCfg, PhysicsCfg, VisualizerBackendCfg)):
            configs.append(node)
            # Only explicit runtime dependencies of a backend are active, not its implementation settings.
            if isinstance(runtime := getattr(node, "runtime", None), RuntimeCfg):
                visit(runtime)
            return node
        if isinstance(node, SimulationCfg):
            if node.physics is None and physics is not None:
                node.physics = physics
            if launcher_args.get("device"):
                node.device = launcher_args["device"]
            configured.extend(select_visualizers(node, selection))
        if isinstance(node, VisualizerCfg) and max_visible is not None:
            node.max_visible_envs = max_visible
        if isinstance(node, (SimulationCfg, InteractiveSceneCfg, VisualizerCfg, SensorBaseCfg, VideoRecorderCfg)):
            configs.append(node)
        visited[id(node)] = map_config_children(node, visit)
        return visited[id(node)]

    visit(cfg)
    simulations = [node for node in configs if isinstance(node, SimulationCfg)]
    viewers = [viewer for sim in simulations for viewer in sim.visualizer_cfgs]
    for recorder in (node for node in configs if isinstance(node, VideoRecorderCfg)):
        producer = _recording_viewer(recorder, viewers, configured)
        if producer is not None and not any(viewer is producer for viewer in viewers):
            producer = producer.replace(headless=True)
            simulations[0].visualizer_cfgs.append(producer)
            viewers.append(producer)
            visit(producer)

    scene_cfg = next((node for node in configs if isinstance(node, InteractiveSceneCfg)), None)
    if scene_cfg is not None:
        for index, viewer in enumerate(viewers):
            if camera := _declare_viewer_camera(scene_cfg, index, viewer):
                visit(camera)
    return tuple(configs)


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
    configs = validate_launch(cfg, launcher_args)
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

    runtimes = [node for node in configs if isinstance(node, RuntimeCfg)]
    # Process-wide settings depend on all consumers and must agree before any runtime starts.
    for implementation in dict.fromkeys(runtime.class_type for runtime in runtimes):
        if prepare := getattr(implementation, "resolve_configs", None):
            prepare(configs)
    device = launcher_args.get("device")
    if device is not None and device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(f"Device '{device}' requires CUDA, which is not available; pass --device cpu.")
    if device is not None:
        device = resolve_device(device)
        launcher_args["device"] = device
        if sim_cfg is not None:
            sim_cfg.device = device

    from ..sim.simulation_context import SimulationContext

    with ExitStack() as stack:
        for runtime in runtimes:
            stack.callback(instantiate(runtime, launcher_args=launcher_args).close)
        previous_context = SimulationContext.instance()
        try:
            yield physics_cfg
        finally:
            context = SimulationContext.instance()
            if context is not None and context is not previous_context:
                SimulationContext.clear_instance()
