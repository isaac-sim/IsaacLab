# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Command-line arguments for simulation launchers."""

from __future__ import annotations

import argparse
import sys


class _StoreAndMarkExplicit(argparse.Action):
    """Store the value and set ``<dest>_explicit``, for options whose default must stay a real value.

    ``--device`` defaults to ``"cuda:0"`` (``"cpu"`` on macOS) because scripts read ``args_cli.device`` before
    launch, yet callers need to know whether it was passed explicitly.
    """

    def __call__(self, parser, namespace, values, option_string=None):
        setattr(namespace, self.dest, values)
        setattr(namespace, f"{self.dest}_explicit", True)


def add_launcher_args(parser: argparse.ArgumentParser) -> None:
    """Add device, logging, and visualization options without importing a runtime backend."""
    # Add custom arguments to the parser
    arg_group = parser.add_argument_group(
        "launcher arguments",
        description="Simulation runtime, device, and visualization options.",
    )
    arg_group.add_argument(
        "--device",
        type=str,
        action=_StoreAndMarkExplicit,
        # macOS has no CUDA; keep argument parsing independent of torch.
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
        help=("When set, caps the nums of envs shown in the launched visualizers."),
    )
