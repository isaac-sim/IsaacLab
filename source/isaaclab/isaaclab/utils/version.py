# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Utility functions for versioning."""

from __future__ import annotations

import importlib.machinery
from importlib import metadata

from packaging.version import Version


def standalone_importers_available() -> bool:
    """Check whether the standalone URDF/MJCF importers can be imported in this environment.

    Being installed is not enough: the ``isaacsim-asset-isolated`` wheel contributes
    ``isaacsim.asset`` as a PEP 420 namespace portion, and the Isaac Sim runtime ships
    ``isaacsim`` as a regular package, which discards every portion for that name. Resolving the
    spec detects that without importing ``isaacsim``, so this stays safe before a launch decision.

    Returns:
        Whether the standalone importers are installed and reachable.
    """
    try:
        metadata.distribution("isaacsim-asset-isolated")
    except metadata.PackageNotFoundError:
        return False
    found = importlib.machinery.PathFinder().find_spec("isaacsim")
    # ``origin`` is None only for a namespace package; a regular package reports its __init__.py
    return found is not None and found.origin is None


def compare_versions(v1: str, v2: str) -> int:
    """Compare two version strings and return the comparison result.

    The version strings are expected to be in the format "x.y.z" where x, y,
    and z are integers. The version strings are compared lexicographically.

    .. note::
        This function is provided for backward compatibility. For new code,
        prefer using :class:`packaging.version.Version` objects directly with
        comparison operators (``<``, ``<=``, ``>``, ``>=``, ``==``, ``!=``).

    Args:
        v1: The first version string.
        v2: The second version string.

    Returns:
        An integer indicating the comparison result:

        - :attr:`1` if v1 is greater
        - :attr:`-1` if v2 is greater
        - :attr:`0` if v1 and v2 are equal

    Example:
        >>> from isaaclab.utils import compare_versions
        >>> compare_versions("5.0.0", "4.5.0")
        1
        >>> compare_versions("4.5.0", "5.0.0")
        -1
        >>> compare_versions("5.0.0", "5.0.0")
        0
        >>>
        >>> # Better: use Version objects directly
        >>> from packaging.version import Version
        >>> Version("5.0.0") > Version("4.5.0")
        True
    """
    ver1 = Version(v1)
    ver2 = Version(v2)
    return (ver1 > ver2) - (ver1 < ver2)
