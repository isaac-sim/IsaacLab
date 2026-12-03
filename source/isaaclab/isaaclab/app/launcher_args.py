# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Command-line arguments shared by standalone and Kit simulation launchers."""

from __future__ import annotations

import argparse
import sys


class _StoreAndMarkExplicit(argparse.Action):
    """Store the value and set ``<dest>_explicit``, for options whose default must stay a real value.

    ``--device`` defaults to ``"cuda:0"`` (``"cpu"`` on macOS) because scripts read ``args_cli.device`` before
    launch, yet XR needs to know whether it was passed (including the Kit XR device resolver).
    """

    def __call__(self, parser, namespace, values, option_string=None):
        setattr(namespace, self.dest, values)
        setattr(namespace, f"{self.dest}_explicit", True)


def fuse_kit_args(argv: list[str]) -> list[str]:
    """Fuse ``["--kit_args", "<option-like value>"]`` pairs into single ``--kit_args=<value>`` tokens.

    Argparse rejects a value token that itself looks like an option (starts with ``-`` and contains
    no space) with "expected one argument", and Kit arguments always start with ``--``. Fusing the
    pair into the ``=``-attached form before parsing makes the documented space-separated form work
    for a single Kit argument. All other forms pass through unchanged.

    Args:
        argv: Command-line tokens, excluding the program name.

    Returns:
        Tokens with any affected pair replaced by one fused token.
    """
    fused: list[str] = []
    index = 0
    while index < len(argv):
        token = argv[index]
        next_token = argv[index + 1] if index + 1 < len(argv) else None
        if token == "--kit_args" and next_token is not None and next_token.startswith("-") and " " not in next_token:
            fused.append(f"--kit_args={next_token}")
            index += 2
        else:
            fused.append(token)
            index += 1
    return fused


def add_launcher_args(parser: argparse.ArgumentParser) -> None:
    """Add simulation launcher arguments without importing a runtime backend.

    This function appends the command-line arguments relevant to the SimulationApp to the input
    :class:`argparse.ArgumentParser` instance. This allows overriding the environment variables using
    command-line arguments.

    Currently, it adds the following parameters to the argparser object:

    * ``livestream`` (int): If one of {1, 2}, then livestreaming and headless mode is enabled. The values
      map the same as that for the ``LIVESTREAM`` environment variable. If :obj:`-1`, then livestreaming is
      determined by the ``LIVESTREAM`` environment variable.
      Valid options are:

      - ``0``: Disabled
      - ``1``: `WebRTC`_ over public network
      - ``2``: `WebRTC`_ over local/private network

    * ``device`` (str): The device to run the simulation on.
      Valid options are:

      - ``cpu``: Use CPU.
      - ``cuda``: Use GPU with device ID ``0``.
      - ``cuda:N``: Use GPU, where N is the device ID. For example, "cuda:0".

    * ``experience`` (str): The experience file to load when launching the SimulationApp. If a relative path
      is provided, it is resolved relative to the ``apps`` folder in Isaac Sim and Isaac Lab (in that order).

      If provided as an empty string, the experience file is selected from the resolved visualizer and XR
      settings. Rendering support is available by default, including in headless execution.

    * ``deterministic`` (bool): Publishes ``/isaaclab/render/deterministic`` for reproducible rendering.
      Does not change how the default experience file is chosen.

    * ``kit_args`` (str): Optional command line arguments to be passed to Omniverse Kit directly.
      Arguments should be combined into a single string separated by space.
      Example usage: --kit_args "--ext-folder=/path/to/ext1 --ext-folder=/path/to/ext2"
      A single Kit argument works in both the space-separated and the ``=``-attached form
      (e.g. ``--kit_args "--ext-folder=/path/to/ext1"`` or ``--kit_args=--ext-folder=/path/to/ext1``).
      Isaac Lab experiences use one renderer GPU by default. Applications that need single-process
      multi-GPU rendering can override the ``renderer.multiGpu`` settings through this argument.

    * ``visualizer`` (str): Visualizer backends to run. Omit it to run none. A visualizer configured in
      :attr:`~isaaclab.sim.SimulationCfg.visualizer_cfgs` supplies the settings of its type when selected.
      Valid options are:

      - ``rerun``: Use Rerun visualizer.
      - ``newton``: Use Newton visualizer (``newton_gl`` is an alias). It renders with OpenGL or RTX.
      - ``viser``: Use Viser visualizer.
      - ``kit``: Use Omniverse Kit visualizer.
      - Multiple visualizers can be specified as a comma-delimited list:
        ``--viz rerun,newton,viser``.


    * ``max_visible_envs`` (int | None): Optional global override for partial visualization by capping
      how many environments are shown in the visualizers.
      More partial visualization configuration fields are available in the ``VisualizerCfg`` class.

    .. _`WebRTC`: https://docs.isaacsim.omniverse.nvidia.com/latest/installation/manual_livestream_clients.html#isaac-sim-short-webrtc-streaming-client

    Args:
        parser: An argument parser instance to be extended with the KitLauncher specific options.
    """
    # argparse rejects an option-like value token after "--kit_args"; fuse the pair before
    # anything parses the command line so the space-separated form works on every entry point
    sys.argv[1:] = fuse_kit_args(sys.argv[1:])

    # Add custom arguments to the parser
    arg_group = parser.add_argument_group(
        "launcher arguments",
        description="Simulation runtime, device, and visualization options.",
    )
    arg_group.add_argument(
        "--livestream",
        type=int,
        default=-1,
        choices={0, 1, 2},
        help="Force enable livestreaming. Mapping corresponds to that for the `LIVESTREAM` environment variable.",
    )
    arg_group.add_argument(
        "--xr",
        action="store_true",
        default=False,
        help="Enable XR mode for VR/AR applications.",
    )
    arg_group.add_argument(
        "--device",
        type=str,
        action=_StoreAndMarkExplicit,
        # macOS has no CUDA; checked without importing torch, which must load after Kit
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
        "--verbose",  # Note: This is read by SimulationApp through sys.argv
        action="store_true",
        help="Enable verbose-level log output from the SimulationApp.",
    )
    arg_group.add_argument(
        "--info",  # Note: This is read by SimulationApp through sys.argv
        action="store_true",
        help="Enable info-level log output from the SimulationApp.",
    )
    arg_group.add_argument(
        "--experience",
        type=str,
        default="",
        help=(
            "The experience file to load when launching the SimulationApp. If an empty string is provided,"
            " the experience file is determined from the resolved visualizer and XR settings. If a relative"
            " path is provided,"
            " it is resolved relative to the `apps` folder in Isaac Sim and Isaac Lab (in that order)."
        ),
    )
    arg_group.add_argument(
        "--deterministic",
        action="store_true",
        default=False,
        help="Request reproducible simulation and rendering.",
    )
    arg_group.add_argument(
        "--kit_args",
        type=str,
        default="",
        help=(
            "Command line arguments for Omniverse Kit as a string separated by a space delimiter."
            ' Example usage: --kit_args "--ext-folder=/path/to/ext1 --ext-folder=/path/to/ext2".'
            ' A single Kit argument works in both forms: --kit_args "--ext-folder=/path/to/ext1"'
            " or --kit_args=--ext-folder=/path/to/ext1."
        ),
    )
    arg_group.add_argument(
        "--anim_recording_enabled",
        action="store_true",
        help="Enable recording time-sampled USD animations from IsaacLab PhysX simulations.",
    )
    arg_group.add_argument(
        "--anim_recording_start_time",
        type=float,
        default=0,
        help=(
            "Set time that animation recording begins playing. If not set, the recording will start from the beginning."
        ),
    )
    arg_group.add_argument(
        "--anim_recording_stop_time",
        type=float,
        default=10,
        help=(
            "Set time that animation recording stops playing. If the process is shutdown before the stop time is"
            " exceeded, then the animation is not recorded."
        ),
    )
    arg_group.add_argument(
        "--max_visible_envs",
        type=int,
        default=argparse.SUPPRESS,
        help=("When set, caps the nums of envs shown in the launched visualizers."),
    )
