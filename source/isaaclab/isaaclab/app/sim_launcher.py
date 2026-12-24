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

from ..envs.utils.video_recorder_cfg import VideoRecorderCfg
from ..physics.physics_manager_cfg import PhysicsCfg
from ..renderers.renderer_cfg import RendererCfg
from ..scene.interactive_scene_cfg import InteractiveSceneCfg
from ..sensors.sensor_base_cfg import SensorBaseCfg
from ..sim.simulation_cfg import RuntimeCfg, SimulationCfg
from ..utils.configclass import instantiate, map_config_children
from ..utils.device import resolve_device, set_cuda_device
from ..visualizers import VisualizerBackendCfg, VisualizerCfg
from ..visualizers.visualizer_cfg import (
    VISUALIZER_ALIAS_OPTIONS,
    VISUALIZER_ALIASES,
    VISUALIZER_TYPES,
)
from .logging_utils import apply_python_logging_level, ensure_console_handlers, resolve_python_logging_level

logger = logging.getLogger(__name__)


class SimulationLauncher:
    """Starts the process runtime a resolved simulation config requires, and stops it.

    A :class:`~isaaclab.sim.RuntimeCfg` selects this implementation through ``class_type``.
    :func:`launch_simulation` calls :meth:`resolve_configs` on every required launcher, then constructs each
    one, which starts its runtime, and calls :meth:`close` when the simulation ends. Validation alone, such as
    :func:`validate_launch`, does not import launchers.
    """

    def __init__(self, cfg: RuntimeCfg, *, launcher_args: dict):
        """Start the runtime.

        Args:
            cfg: Settings shared by the consumers of this runtime.
            launcher_args: Parsed launcher arguments.
        """

    def close(self) -> None:
        """Stop the runtime."""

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
        if names == ["none"]:
            names = []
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
        if isinstance(node, (PhysicsCfg, RendererCfg, VisualizerBackendCfg)):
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
            configured.extend(node._select_visualizers(selection))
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
        producer = recorder._recording_viewer(viewers, configured)
        if producer is not None and not any(viewer is producer for viewer in viewers):
            producer = producer.replace(headless=True)
            simulations[0].visualizer_cfgs.append(producer)
            viewers.append(producer)
            visit(producer)

    scene_cfg = next((node for node in configs if isinstance(node, InteractiveSceneCfg)), None)
    if scene_cfg is not None:
        for index, viewer in enumerate(viewers):
            if declare_camera := getattr(viewer.backend, "declare_camera", None):
                visit(declare_camera(scene_cfg, index, viewer))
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
        implementation.resolve_configs(configs)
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
