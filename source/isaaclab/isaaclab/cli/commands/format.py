# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import importlib.util
import sys

from ..utils import ISAACLAB_ROOT, print_info, run_command


def command_format(files: list[str] | None = None) -> None:
    """Run pre-commit once on selected files, or all tracked files when none are supplied."""
    if importlib.util.find_spec("pre_commit") is None:
        print_info('Pre-commit not found. Installing "pre-commit" module...')
        run_command(["uv", "pip", "install", "--python", sys.executable, "pre-commit"])

    print_info("Formatting the repository...")

    scope = ["--files", *files] if files else ["--all-files"]
    run_command([sys.executable, "-m", "pre_commit", "run", *scope], cwd=ISAACLAB_ROOT)
