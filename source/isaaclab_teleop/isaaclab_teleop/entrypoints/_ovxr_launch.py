# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Launch checks shared by the live, recording and replay OVXR entrypoints."""

from __future__ import annotations

import argparse
import logging
import math
from typing import TYPE_CHECKING, Any

from ..xr_cfg import remove_camera_configs

if TYPE_CHECKING:
    from ..ovxr_cfg import OvLibrariesXrCameraFeedCfg
    from ..ovxr_renderer import OvxrRendererCfg

logger = logging.getLogger(__name__)


def prepare_teleop_launch(
    env_cfg: Any,
    args: argparse.Namespace,
    *,
    ovxr: bool,
    recording_device: str | None = None,
    active_cuda_gpus: str | None = None,
) -> tuple[OvLibrariesXrCameraFeedCfg, ...]:
    """Validate the selected backends before task preparation. OVXR panels must be selected before camera filtering."""
    from isaaclab.app import validate_launch
    from isaaclab.visualizers import VisualizerBackendCfg

    panels = ()
    if ovxr:
        if env_cfg.scene.num_envs != 1:
            raise ValueError("--ovxr currently requires --num_envs 1")
        if args.ovxr_camera_feed is not None:
            from ..camera_feed import resolve_ovxr_camera_configs, select_ovxr_camera_feeds
            from ..isaac_teleop_cfg import XrCameraFeedLayoutCfg

            selected = select_ovxr_camera_feeds(env_cfg, args.ovxr_camera_feed, ovxr_renderer_cfg(active_cuda_gpus))
            layout = env_cfg.isaac_teleop.xr_camera_feed_layout or XrCameraFeedLayoutCfg()
            panels = resolve_ovxr_camera_configs(selected, layout, max_fps=args.ovxr_camera_feed_fps)

        _filter_cameras(env_cfg, tuple(args.ovxr_camera_feed or ()), recording_device, active_cuda_gpus)
    configs = validate_launch(env_cfg, vars(args))
    if ovxr and any(isinstance(cfg, VisualizerBackendCfg) for cfg in configs):
        raise ValueError("Local visualizers are not currently supported with --ovxr; remove the --viz selection")
    return panels


def _filter_cameras(
    env_cfg: Any, keep: tuple[str, ...], recording_device: str | None, active_cuda_gpus: str | None
) -> None:
    """Keep panel cameras and, for recordings, task cameras that can share the simulation GPU."""
    if recording_device is None:
        remove_camera_configs(env_cfg, keep=keep)
        return

    from isaaclab.sensors import CameraCfg

    on_cuda = recording_device.startswith("cuda")
    split_gpus = False
    if on_cuda and active_cuda_gpus is not None:
        from ..ovxr_gpu_publication import parse_active_cuda_gpus

        # The OVXR renderer rejects ordinary OVRTX cameras when it renders on other GPUs than the simulation.
        split_gpus = parse_active_cuda_gpus(active_cuda_gpus) != (int(recording_device.partition(":")[2] or 0),)
    unsupported = []
    if not on_cuda or split_gpus:
        for name in dir(env_cfg.scene):
            camera = getattr(env_cfg.scene, name)
            if (
                name not in keep
                and isinstance(camera, CameraCfg)
                and getattr(camera.renderer_cfg, "renderer_type", None) == "ovrtx"
            ):
                unsupported.append(name)
    if unsupported and not on_cuda:
        logger.warning(
            "OVRTX cameras need a CUDA simulation device, so --device %s records without %s. Record with"
            " --device cuda:0 to include them.",
            recording_device,
            ", ".join(unsupported),
        )
    elif unsupported:
        logger.warning(
            "OVRTX cameras cannot share the simulation with an OVXR session that renders on GPUs %s, so"
            " --device %s records without %s. Render the session on the simulation GPU alone to include them.",
            active_cuda_gpus,
            recording_device,
            ", ".join(unsupported),
        )
    remove_camera_configs(env_cfg, keep=keep, cameras=(*unsupported, *keep))


def add_ovxr_presentation_args(parser: argparse.ArgumentParser) -> None:
    """Add the OVXR camera-panel and desktop-mirror options shared by live teleoperation, recording and replay."""
    parser.add_argument(
        "--ovxr_desktop_mirror",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Show the OVXR desktop mirror (disabled by default).",
    )
    parser.add_argument(
        "--ovxr_desktop_mirror_fps",
        type=float,
        default=30.0,
        help="Maximum desktop-mirror update rate (default: 30 Hz).",
    )
    parser.add_argument(
        "--ovxr_camera_feed",
        type=str,
        nargs="+",
        default=None,
        help=(
            "Show up to three task-configured cameras as application-owned XR panels. Place Hydra"
            " overrides such as presets=rgb before this option or after another option."
        ),
    )
    parser.add_argument(
        "--ovxr_camera_feed_fps",
        type=float,
        default=30.0,
        help="Maximum OVXR camera feed update rate (default: 30 Hz).",
    )


def cuda_index_list(value: str) -> str:
    """Validate ``--ovrtx_active_cuda_gpus`` at parse time."""
    from ..ovxr_gpu_publication import parse_active_cuda_gpus

    try:
        parse_active_cuda_gpus(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError(str(error)) from error
    return value


def ovxr_renderer_cfg(active_cuda_gpus: str | None) -> OvxrRendererCfg:
    """Build the OVXR renderer configuration shared by the OVXR session and its camera panels."""
    from ..ovxr_renderer import OvxrRendererCfg

    return OvxrRendererCfg(active_cuda_gpus=active_cuda_gpus)


def validate_ovxr_presentation_args(
    parser: argparse.ArgumentParser, args: argparse.Namespace, *, using_ovxr: bool
) -> None:
    """Validate the shared OVXR presentation options.

    Args:
        parser: Parser used to report errors.
        args: Parsed namespace.
        using_ovxr: Whether the command selected ``--ovxr``.
    """
    if args.ovxr_camera_feed is not None and not using_ovxr:
        parser.error("--ovxr_camera_feed requires --ovxr")
    if args.ovxr_camera_feed is not None:
        # The option takes every following bare token, including Hydra overrides placed after it.
        overrides = [name for name in args.ovxr_camera_feed if "=" in name]
        if overrides:
            parser.error(
                f"--ovxr_camera_feed takes camera names, not overrides {overrides}; place overrides such as"
                " presets=rgb before --ovxr_camera_feed or after another option"
            )
    if args.ovxr_desktop_mirror and not using_ovxr:
        parser.error("--ovxr_desktop_mirror requires --ovxr")
    if args.ovxr_camera_feed is not None and args.disable_external_cameras:
        parser.error("--ovxr_camera_feed cannot be combined with --disable_external_cameras")
    if not math.isfinite(args.ovxr_camera_feed_fps) or args.ovxr_camera_feed_fps <= 0.0:
        parser.error("--ovxr_camera_feed_fps must be finite and positive")
    if not math.isfinite(args.ovxr_desktop_mirror_fps) or args.ovxr_desktop_mirror_fps <= 0:
        parser.error("--ovxr_desktop_mirror_fps must be finite and positive")
