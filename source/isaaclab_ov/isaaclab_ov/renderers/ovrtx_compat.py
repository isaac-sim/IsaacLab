# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""OVRTX version compatibility without importing the optional native runtime."""

from __future__ import annotations

import functools
import importlib.metadata
import logging

from packaging.version import InvalidVersion, Version

logger = logging.getLogger(__name__)


@functools.cache
def detect_ovrtx_version() -> Version | None:
    """Return the installed ``ovrtx`` version from package metadata.

    Returns:
        The installed version, or ``None`` when ``ovrtx`` is absent or unparsable.
    """
    try:
        raw = importlib.metadata.version("ovrtx")
    except importlib.metadata.PackageNotFoundError:
        return None
    try:
        return Version(raw)
    except InvalidVersion:
        logger.warning("Could not parse ovrtx version %r; assuming the OVRTX 0.7 lidar contract.", raw)
        return None


# TODO: Remove once pyproject.toml pins ovrtx >= 0.8.0.
def uses_ovrtx_08() -> bool:
    """Return whether the installed ``ovrtx`` runtime uses the 0.8 lidar schema and layout."""
    ovrtx_version = detect_ovrtx_version()
    return ovrtx_version is not None and ovrtx_version.release[:2] >= (0, 8)
