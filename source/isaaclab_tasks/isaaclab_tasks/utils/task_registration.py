# Copyright (c) 2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Task-owned registration callbacks for downstream Isaac Lab environments."""

from __future__ import annotations

import argparse
import sys

import gymnasium as gym

from isaaclab.utils.string import string_to_callable

TASK_REGISTRATION_CALLBACK_KEY = "task_registration_callback"
"""Gym task metadata key containing a callback that completes task registration."""


def run_task_registration_callback(argv: list[str]) -> list[str] | None:
    """Run the explicit or task-owned registration callback selected by command-line arguments.

    Call after loading external task plugins and before preset parsing or task configuration lookup.
    The caller owns plugin discovery through :func:`isaaclab.cli.load_external_tasks`.
    The callback sees the complete workflow arguments in ``sys.argv``. Parse its returned arguments
    with the workflow parser before handing them to Hydra. An explicit ``--external_callback``
    takes precedence.

    Args:
        argv: Command-line arguments excluding the executable name.

    Returns:
        Arguments left for the workflow's configuration system, or None when no callback is registered.
    """
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--task")
    parser.add_argument("--external_callback")
    args, _ = parser.parse_known_args(argv)

    callback = args.external_callback
    if callback is None:
        if args.task is None:
            return None
        try:
            spec = gym.spec(args.task.rsplit(":", 1)[-1])
        except gym.error.Error:
            return None
        callback = spec.kwargs.get(TASK_REGISTRATION_CALLBACK_KEY)
        if callback is None:
            return None
    if isinstance(callback, str):
        callback = string_to_callable(callback, separator=".")
    assert callable(callback), (
        f"Gym task metadata {TASK_REGISTRATION_CALLBACK_KEY!r} must be a callable or dotted import path,"
        f" got {callback!r}"
    )

    original_argv = sys.argv
    try:
        sys.argv = [original_argv[0], *argv]
        return callback()
    finally:
        sys.argv = original_argv
