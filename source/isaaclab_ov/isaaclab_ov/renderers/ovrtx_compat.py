# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""OVRTX version compatibility with lazy imports of the optional native runtime."""

from __future__ import annotations

import importlib.metadata
import logging
from collections.abc import Iterator
from contextlib import contextmanager
from functools import cache
from typing import TYPE_CHECKING

from packaging.version import InvalidVersion, Version

from ..ovstage_compat import check_wheel_requirements, installed_version, require_1_0, usd_population

if TYPE_CHECKING:
    from ovrtx import RendererConfig

    from .ovrtx_renderer_cfg import OVRTXBackendCfg

logger = logging.getLogger(__name__)


def _detect_ovrtx_version() -> Version | None:
    """Return the installed ``ovrtx`` version from package metadata.

    Returns:
        The installed version, or ``None`` when ``ovrtx`` is absent or unparsable.
    """
    try:
        raw = importlib.metadata.version("ovrtx")
    except importlib.metadata.PackageNotFoundError:
        # Documentation and kitless environments without ovrtx do not install its distribution.
        return None
    try:
        return Version(raw)
    except InvalidVersion:
        logger.warning("Could not parse ovrtx version %r; assuming the OVRTX 0.7 lidar contract.", raw)
        return None


# Internal pre-1.0 builds report 0.8.0.dev versions; ovrtx 0.8 will not be published externally.
# TODO: Remove once pyproject.toml pins ovrtx >= 1.0.0.
OVRTX_VERSION: Version | None = _detect_ovrtx_version()
"""Installed ``ovrtx`` version, or ``None`` when absent or unparsable."""


def uses_ovrtx_08() -> bool:
    """Return whether :data:`OVRTX_VERSION` uses the post-0.7 lidar contract."""
    return OVRTX_VERSION is not None and OVRTX_VERSION.release[:2] >= (0, 8)


def requires_ovstage() -> bool:
    """Return whether OVRTX only renders from an attached OVStage."""
    return OVRTX_VERSION is not None and OVRTX_VERSION.major >= 1


@contextmanager
def ovrtx_1_0_renderer_config(cfg: OVRTXBackendCfg, active_cuda_gpus: str | None) -> Iterator[RendererConfig | None]:
    """Initialize process-wide OVRTX 1.0 settings while the caller creates a renderer.

    The renderer retains the runtime after the startup reference is released. Global
    settings are released when the last renderer is destroyed.

    Args:
        cfg: Configuration of the backend creating the renderer.
        active_cuda_gpus: Simulation CUDA ordinal as a string, or None for OVRTX's default.

    Yields:
        Per-renderer configuration for the initialized runtime, or None for the combined configuration API.
    """
    if not requires_ovstage():
        yield None
        return

    from ovrtx import GlobalConfig, RendererConfig, TextureStreamingMode, initialize, shutdown

    native_cfg = RendererConfig(motion_bvh=cfg.motion_bvh, suppress_deprecation_warnings=True)
    initialize(
        GlobalConfig(
            active_cuda_gpus=active_cuda_gpus,
            log_file_path=cfg.log_file_path,
            log_level=cfg.log_level,
            read_gpu_transforms=cfg.read_gpu_transforms,
            keep_system_alive=False,
            texture_streaming_mode=TextureStreamingMode.SYNCHRONOUS,
            enable_minimal=True,
            enable_realtimepathtracing=not cfg._minimal_only,
            enable_pathtracing=not cfg._minimal_only,
        )
    )
    try:
        yield native_cfg
    finally:
        shutdown()


def validate_ovrtx_stage_route(*, use_ovstage: bool, share_ovstage: bool = False) -> None:
    """Reject scene ownership modes that OVRTX 1.0 cannot use."""
    if requires_ovstage() and (share_ovstage or not use_ovstage):
        raise ValueError(
            "OVRTX 1.0 requires an independent OVStage. "
            "Set ISAAC_LAB_OVRTX_USE_OVSTAGE to 1 or leave it unset, and unset ISAAC_LAB_SHARE_OVSTAGE."
        )


@cache
def validate_ovrtx_installation() -> None:
    """Reject incompatible OV wheel versions before creating native resources."""
    if OVRTX_VERSION is None:
        return
    if requires_ovstage():
        require_1_0("ovrtx")
        require_1_0("ovstage")
        dependencies = {"ovfoundation", "ovstage"}
        if installed_version("ovstage-usd") is not None:
            dependencies.add("ovstage-usd")
        check_wheel_requirements("ovrtx", dependencies)
        usd_population()
        return
    stage_version = installed_version("ovstage")
    if stage_version is not None and stage_version.major >= 1:
        raise RuntimeError(
            f"ovrtx {OVRTX_VERSION} is incompatible with ovstage {stage_version}. "
            "Install matching OV 1.0 wheels or restore the pinned environment."
        )
