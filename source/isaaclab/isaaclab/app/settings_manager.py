# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Settings manager for Isaac Lab.

This module provides a settings interface that stores settings in a Python dictionary.
"""

import sys
from typing import Any

# Key for storing singleton in sys.modules to survive module reloads (e.g., from Hydra)
_SINGLETON_KEY = "__isaaclab_settings_manager_singleton__"


class SettingsManager:
    """A settings manager that stores settings in a Python dictionary.

    This is implemented as a singleton to ensure only one instance exists across the application,
    even when used in different execution contexts (e.g., Hydra). The singleton is stored in
    sys.modules to survive module reloads.
    """

    def __new__(cls):
        """Singleton pattern - always return the same instance, stored in sys.modules to survive reloads."""
        # Check if instance exists in sys.modules (survives module reloads)
        instance = sys.modules.get(_SINGLETON_KEY)
        if instance is None:
            instance = super().__new__(cls)
            sys.modules[_SINGLETON_KEY] = instance
            # Mark that this instance needs initialization
            instance._needs_init = True

        return instance

    def __init__(self):
        """Initialize the settings manager (only runs once due to singleton pattern)."""
        # Check if this instance needs initialization
        needs_init = getattr(self, "_needs_init", False)

        if not needs_init:
            return

        self._standalone_settings: dict[str, Any] = {}
        self._needs_init = False

    def set(self, path: str, value: Any) -> None:
        """Set a setting value at the given path.

        Args:
            path: The settings path (e.g., "/isaaclab/render/offscreen")
            value: The value to set
        """
        self._standalone_settings[path] = value

    def get(self, path: str, default: Any = None) -> Any:
        """Get a setting value at the given path.

        Args:
            path: The settings path (e.g., "/isaaclab/render/offscreen")
            default: Default value to return if path doesn't exist

        Returns:
            The value at the path, or default if not found
        """
        return self._standalone_settings.get(path, default)


def get_settings_manager() -> SettingsManager:
    """Get the global settings manager instance.

    The SettingsManager is implemented as a singleton, so this function
    always returns the same instance. The singleton is stored in sys.modules
    to survive module reloads (e.g., from Hydra).

    Returns:
        The global SettingsManager instance
    """
    # Get instance from sys.modules (survives module reloads)
    instance = sys.modules.get(_SINGLETON_KEY)
    if instance is None:
        instance = SettingsManager()
    return instance
