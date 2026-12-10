# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Registry for visualization marker state."""

from __future__ import annotations

import weakref
from collections.abc import Callable
from typing import Any

from ..physics.physics_manager import WeakCallback


class VisMarkerRegistry:
    """Tracks visualization marker callbacks and active marker groups."""

    def __init__(self):
        self._callbacks: dict[str, Callable[[Any], None]] = {}
        self._debug_vis_callbacks: weakref.WeakKeyDictionary[Any, WeakCallback] = weakref.WeakKeyDictionary()
        self._groups: dict[str, Any] = {}
        self._consumers: set[object] = set()
        self.revision = 0

    @property
    def has_consumers(self) -> bool:
        """Whether a renderer outside the ordinary visualizers consumes registry-backed markers."""
        return bool(self._consumers)

    def register_consumer(self) -> object:
        """Request registry-backed marker state and return this consumer's retirement token.

        Renderers consuming :meth:`get_groups` use this to enable the existing native marker
        backend without creating an ordinary visualizer. Each owner must unregister its token
        after it stops consuming the groups; other consumers remain enabled independently.
        """
        token = object()
        self._consumers.add(token)
        return token

    def unregister_consumer(self, token: object) -> None:
        """Retire one consumer, leaving any other consumers registered."""
        self._consumers.discard(token)

    def add_callback(self, name: str, callback: Callable[[Any], None]) -> str:
        """Register a callback invoked before marker-capable visualizers step each render tick."""
        self._callbacks[name] = callback
        return name

    def add_debug_vis_callback(self, owner: Any) -> None:
        """Dispatch ``owner._debug_vis_callback(event)`` until the owner clears it or is freed."""
        self._debug_vis_callbacks[owner] = WeakCallback(owner._debug_vis_callback)

    def clear_debug_vis_callback(self, owner: Any) -> None:
        """Stop dispatching an owner's debug visualization callback."""
        self._debug_vis_callbacks.pop(owner, None)

    def remove_callback(self, callback_id: str) -> None:
        """Remove a visualization marker callback if it exists."""
        self._callbacks.pop(callback_id, None)

    def dispatch_callbacks(self, event: Any = None) -> None:
        """Invoke all registered visualization marker callbacks."""
        for callback in [*self._callbacks.values(), *self._debug_vis_callbacks.values()]:
            callback(event)

    def set_group(self, group_id: str, state: Any) -> None:
        """Set or replace one visualization marker group state."""
        self._groups[group_id] = state
        self.revision += 1

    def remove_group(self, group_id: str) -> None:
        """Remove one visualization marker group state if present."""
        self._groups.pop(group_id, None)
        self.revision += 1

    def get_groups(self) -> dict[str, Any]:
        """Return all active visualization marker groups."""
        return self._groups
