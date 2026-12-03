# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""OVRTX version compatibility without importing the optional native runtime."""

from __future__ import annotations

import logging
from importlib.metadata import PackageNotFoundError, version

from packaging.version import InvalidVersion, Version

logger = logging.getLogger(__name__)


def detect_ovrtx_version() -> Version | None:
    """Return the installed ``ovrtx`` version from package metadata.

    Returns:
        The installed version, or ``None`` when ``ovrtx`` is absent or unparsable.
    """
    try:
        raw = version("ovrtx")
    except PackageNotFoundError:
        return None
    try:
        return Version(raw)
    except InvalidVersion:
        logger.warning("Could not parse ovrtx version %r; assuming the OVRTX 0.7 sensor schema.", raw)
        return None


def uses_harmonized_sensor_schema(ovrtx_version: Version | None) -> bool:
    """Return whether ``ovrtx_version`` uses the OVRTX 0.8 harmonized ``omni_sensors`` schema."""
    return ovrtx_version is not None and ovrtx_version.release[:2] >= (0, 8)


# TODO: Remove once pyproject.toml pins ovrtx >= 0.8.0.
OVRTX_VERSION: Version | None = detect_ovrtx_version()
"""Installed OVRTX version, or ``None`` when unavailable or unparsable."""

OVRTX_USES_HARMONIZED_SENSOR_SCHEMA: bool = uses_harmonized_sensor_schema(OVRTX_VERSION)
"""Whether the installed OVRTX runtime uses the OVRTX 0.8 harmonized sensor schema."""
