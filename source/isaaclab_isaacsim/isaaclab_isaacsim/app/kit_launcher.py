# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Compatibility options for the disabled Isaac Sim Kit launcher."""

from __future__ import annotations

import argparse
import logging
import sys

from isaaclab.app.sim_launcher import SimulationLauncher, fuse_kit_args

# Suppress noisy debug-level logs from third-party libraries
logging.getLogger("websockets").setLevel(logging.WARNING)
logging.getLogger("matplotlib").setLevel(logging.WARNING)
logging.getLogger("h5py").setLevel(logging.WARNING)


class KitLauncher(SimulationLauncher):
    """Retain the Kit command-line options while Kit startup is disabled."""

    def __init__(self, launcher_args: argparse.Namespace | dict | None = None):
        """Reject Kit startup, including when Isaac Sim is installed.

        Args:
            launcher_args: Launcher arguments, as normalized by :func:`~isaaclab.app.launch_simulation`.

        Raises:
            RuntimeError: Kit startup is disabled.
        """
        raise RuntimeError(
            "Kit startup is disabled. Use Newton or OVPhysX for standalone simulation, or Isaac Lab 3.1 for Kit."
        )

    @classmethod
    def is_available(cls) -> bool:
        """Return False even if Isaac Sim is installed, since this launcher no longer starts Kit."""
        return False

    @staticmethod
    def add_launcher_args(parser: argparse.ArgumentParser) -> None:
        """Accept legacy Kit arguments so existing commands can still be parsed.

        Args:
            parser: Parser to extend with the Kit options.
        """
        # Fuse option-like values before argparse can mistake them for separate flags.
        sys.argv[1:] = fuse_kit_args(sys.argv[1:])
        arg_group = parser.add_argument_group("Kit launcher arguments", description="Kit startup is disabled.")
        arg_group.add_argument("--experience", type=str, default="", help="Legacy Kit experience file.")
        arg_group.add_argument("--kit_args", type=str, default="", help="Legacy arguments for Omniverse Kit.")
