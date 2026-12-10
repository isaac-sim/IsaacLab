# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""OVRTX version compatibility without importing the optional native runtime."""

from __future__ import annotations

import importlib.metadata
import logging

from packaging.version import InvalidVersion, Version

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
