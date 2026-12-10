# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Command-line arguments shared by every simulation launcher."""

from __future__ import annotations

import argparse
import sys
from typing import Any


def add_launcher_args(parser: argparse.ArgumentParser) -> None:
    """Add the device, logging, reproducibility and visualizer options to *parser*.

    * ``device`` (str): The device to run the simulation on: ``cpu``, ``cuda`` (device ID ``0``) or ``cuda:N``.
    * ``visualizer`` (list[str]): Visualizer backends to run; omit it to run none. A visualizer configured in
      :attr:`~isaaclab.sim.SimulationCfg.visualizer_cfgs` supplies the settings of its type when selected.
      Valid options are ``rerun``, ``newton`` (``newton_gl`` is an alias), ``viser`` and ``kit``; several can be
      given as a comma-delimited list, for example ``--viz rerun,newton,viser``.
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
        action=_StoreAndMarkExplicit,
        # macOS has no CUDA; checked without importing torch
        default="cpu" if sys.platform == "darwin" else "cuda:0",
        help=(
            'The device to run the simulation on. Can be "cpu", "cuda", "cuda:N", where N is the device ID.'
            ' Defaults to "cuda:0", or "cpu" on macOS.'
        ),
    )
    arg_group.add_argument(
        "--visualizer",
        "--viz",
        type=lambda value: value.split(","),
        action=_StoreAndMarkExplicit,
        default=None,
        help="Alias for visualizer=NAME (comma-separated names enable multiple viewers).",
    )
    arg_group.add_argument(
        "--verbose",  # Also read from sys.argv by the Kit launcher
        action="store_true",
        help="Enable verbose-level log output from the simulation.",
    )
    arg_group.add_argument(
        "--info",  # Also read from sys.argv by the Kit launcher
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


class _StoreAndMarkExplicit(argparse.Action):
    """Store the value and set ``<dest>_explicit``, for options whose default must stay a real value.

    ``--device`` defaults to ``"cuda:0"`` (``"cpu"`` on macOS) because scripts read ``args_cli.device`` before
    launch, yet the macOS CPU fallback in :func:`~isaaclab.app.launch_simulation` needs to know whether it was passed.
    """

    def __call__(
        self,
        parser: argparse.ArgumentParser,
        namespace: argparse.Namespace,
        values: Any,
        option_string: str | None = None,
    ) -> None:
        setattr(namespace, self.dest, values)
        setattr(namespace, f"{self.dest}_explicit", True)
