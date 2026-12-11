# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Utility functions for versioning."""

from __future__ import annotations

import importlib.machinery
import sys
from importlib import metadata

from packaging.version import Version


def has_kit() -> bool:
    """Check if Kit (Omniverse Kit) is available in the current environment.

    Returns True when running inside an Omniverse Kit application (e.g. Isaac Sim).
    Returns False in kitless mode (e.g. Newton physics backend without Kit).

    Not cached with ``lru_cache`` because this may be called before the Kit launcher
    finishes starting Kit, which would permanently lock in a ``False`` result.
    The underlying ``get_app()`` call is cheap once the module is loaded.

    This function deliberately avoids triggering a fresh ``import omni.kit.app``
    when called before Kit has started. If ``omni.kit.app`` is not already present
    in ``sys.modules``, Kit is not running and we return ``False`` immediately without
    performing any import (which would be a forbidden side-effect during cfg-only loading).
    """
    mod = sys.modules.get("omni.kit.app")
    if mod is None:
        return False
    try:
        return mod.get_app() is not None
    except Exception:
        return False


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
