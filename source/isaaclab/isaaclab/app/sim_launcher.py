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
from collections.abc import Generator, Mapping
from contextlib import contextmanager
from dataclasses import is_dataclass
from types import SimpleNamespace
from typing import Any

import torch
from isaaclab_newton.physics import NewtonCfg, VBDSolverCfg
from isaaclab_ov.physics import OvPhysxCfg
from isaaclab_visualizers.newton import NewtonGLBackendCfg
from isaaclab_visualizers.rerun import RerunBackendCfg
from isaaclab_visualizers.viser import ViserBackendCfg

from ..envs.utils.video_recorder_cfg import CAPTURE_VISUALIZER_TYPES, VideoRecorderCfg, parse_video_source
from ..physics.physics_manager_cfg import PhysicsCfg
from ..renderers.renderer_cfg import RendererCfg
from ..scene.interactive_scene_cfg import InteractiveSceneCfg
from ..sensors.camera.camera_cfg import CameraCfg
from ..sensors.sensor_base_cfg import SensorBaseCfg
from ..sim.simulation_cfg import SimulationCfg
from ..sim.spawners.sensors.sensors_cfg import PinholeCameraCfg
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


class SimulationLauncher:
    """Starts the process runtime a resolved simulation config requires, and stops it.

    A backend package subclasses this and names the subclass in its config's ``launcher_type``.
    :func:`launch_simulation` calls :meth:`resolve_configs` on every required launcher, then constructs each
    one, which starts its runtime, and calls :meth:`close` when the simulation ends. Validation alone, such as
    :func:`validate_launch`, does not import launchers.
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

    @staticmethod
    def resolve_configs(configs: tuple[Any, ...]) -> None:
        """Derive this runtime's settings from every consumer the launch declares.

        :func:`launch_simulation` calls this once per required runtime, after :func:`validate_launch` declares
        every consumer, including implicit viewer cameras, and before any runtime starts. The default leaves the
        configurations unchanged.

        Args:
            configs: Configurations collected from the launch, such as physics, renderer, visualizer, and
                sensor configurations, including nested ones.
        """


def add_launcher_args(parser: argparse.ArgumentParser) -> None:
    """Add the simulation-launcher options to *parser*.

    The device, logging, reproducibility and visualizer options are defined here.

    * ``device`` (str): The device to run the simulation on: ``cpu``, ``cuda`` (device ID ``0``) or ``cuda:N``.
    * ``visualizer`` (list[str]): Visualizer backends to run; omit it to run none. A visualizer configured in
      :attr:`~isaaclab.sim.SimulationCfg.visualizer_cfgs` supplies the settings of its type when selected.
      Valid options are ``rerun``, ``newton`` (``newton_gl`` is an alias) and ``viser``; several can be given
      as a comma-delimited list, for example ``--viz rerun,newton,viser``.
    * ``max_visible_envs`` (int): Caps how many environments the visualizers show. More partial visualization
      settings are in :class:`~isaaclab.visualizers.VisualizerCfg`.

    Args:
        parser: Argument parser to extend.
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
        type=lambda value: value.split(","),
        default=None,
        help="Alias for visualizer=NAME (comma-separated names enable multiple viewers).",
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


def _walk_runtime_configs(cfg: Any, replacements: dict[int, Any] | None = None) -> tuple[Any, ...]:
    """Collect runtime configs once per object, preserving aliases when applying launcher selections."""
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


def _declare_viewer_camera(scene_cfg: InteractiveSceneCfg, viewer_index: int, visualizer: VisualizerCfg) -> str:
    """Add the OVRTX camera a Newton GL window shows in its RTX view to the scene.

    Returns:
        The camera name.
    """
    name = f"viewer_camera_{viewer_index}_rtx"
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
    return name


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
    visualizer_types = {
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
                    " has no frame capture. Use 'viz:newton' or 'sensor:<name>'."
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
        if not any(viewer is producer for viewer in viewers):
            producer = producer.replace(headless=True)
            simulations[0].visualizer_cfgs.append(producer)
            viewers.append(producer)

    # Declare RTX perspective cameras before scene construction; runtime viewers only borrow their output.
    scene_cfg = next((node for node in configs if isinstance(node, InteractiveSceneCfg)), None)
    # A Newton window can switch its main view to an OVRTX camera, which must already exist in the scene.
    for viewer_index, visualizer in enumerate(viewers):
        if scene_cfg is not None and _wants_rtx_viewer_camera(visualizer):
            _declare_viewer_camera(scene_cfg, viewer_index, visualizer)
    configs = _walk_runtime_configs(cfg)
    # A config already of the selected backend and solver keeps the caller's settings.
    selected = physics and (type(physics), type(getattr(physics, "solver_cfg", None)))
    replacements = {
        id(node): physics
        for node in configs
        if isinstance(node, PhysicsCfg)
        and selected
        and (type(node), type(getattr(node, "solver_cfg", None))) != selected
    }
    configs = tuple(replacements.get(id(node), node) for node in configs)
    for node in configs:
        if isinstance(node, VisualizerCfg) and max_visible is not None:
            node.max_visible_envs = max_visible

    return _walk_runtime_configs(cfg, replacements)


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

    launcher_types = [
        node.launcher_type
        for node in configs
        if isinstance(node, (PhysicsCfg, RendererCfg, VisualizerBackendCfg)) and node.launcher_type
    ]
    launcher_classes = [string_to_callable(launcher_type) for launcher_type in dict.fromkeys(launcher_types)]
    # Every runtime resolves its settings before the first one starts.
    for launcher_class in launcher_classes:
        launcher_class.resolve_configs(configs)
    launchers = [launcher_class(launcher_args) for launcher_class in launcher_classes]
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
        # keep the status of ``sys.exit(n)`` in the block for launchers that end the process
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
