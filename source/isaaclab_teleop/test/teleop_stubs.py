# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Scoped ``sys.modules`` stubs for teleop tests that run without Isaac Teleop or Kit.

A :class:`ModuleSandbox` is a private set of ``sys.modules`` entries: the stubs plus every
``isaaclab_teleop`` module imported while the sandbox is active. Entering the sandbox swaps that set
in; leaving it swaps the process's own modules back. Modules imported under the stubs therefore never
leak into other test modules sharing the pytest process, and a test that patches
``isaaclab_teleop.session_lifecycle`` patches the same module object its test module imported.
"""

from __future__ import annotations

import contextlib
import sys
from collections.abc import Iterable, Iterator
from types import ModuleType
from unittest.mock import MagicMock

import pytest

TELEOP_AND_KIT_MODULES = (
    "isaacteleop",
    "isaacteleop.cloudxr",
    "isaacteleop.oxr",
    "isaacteleop.retargeting_engine",
    "isaacteleop.retargeting_engine.interface",
    "isaacteleop.retargeting_engine.interface.execution_events",
    "isaacteleop.retargeting_engine.interface.retargeter_core_types",
    "isaacteleop.retargeting_engine.interface.tensor_group_type",
    "isaacteleop.retargeting_engine.deviceio_source_nodes",
    "isaacteleop.retargeting_engine.deviceio_source_nodes.deviceio_tensor_types",
    "isaacteleop.retargeting_engine.tensor_types",
    "isaacteleop.retargeting_engine_ui",
    "isaacteleop.teleop_session_manager",
    "isaacteleop.teleop_session_manager.teleop_state_manager_retargeter",
    "isaacteleop.teleop_session_manager.teleop_state_manager_types",
    "isaacsim",
    "isaacsim.kit",
    "isaacsim.kit.xr",
    "isaacsim.kit.xr.teleop",
    "isaacsim.kit.xr.teleop.bridge",
    "carb",
    "carb.settings",
    "carb.eventdispatcher",
    "omni",
    "omni.kit",
    "omni.kit.app",
    "omni.kit.xr",
    "omni.kit.xr.system",
    "omni.kit.xr.system.openxr",
)
"""Isaac Teleop and Kit modules that ``isaaclab_teleop`` imports at module scope or lazily."""


class ModuleSandbox:
    """Private ``sys.modules`` entries for stubbed dependencies and the modules imported under them.

    Args:
        stub_names: Modules to replace with :class:`~unittest.mock.MagicMock` stubs. Each stub is set as an
            attribute of its stubbed parent, and every submodule of a stubbed name belongs to the sandbox.
        isolated_roots: Further top-level packages whose modules belong to the sandbox, so they are
            imported fresh against the stubs and dropped from the process afterwards.
    """

    def __init__(self, stub_names: Iterable[str], isolated_roots: Iterable[str] = ("isaaclab_teleop",)):
        self.stubs: dict[str, ModuleType | MagicMock] = {name: MagicMock() for name in stub_names}
        for name, stub in self.stubs.items():
            parent, _, child = name.rpartition(".")
            if parent in self.stubs:
                setattr(self.stubs[parent], child, stub)
        self._prefixes = tuple(self.stubs) + tuple(isolated_roots)
        self._modules: dict[str, ModuleType | MagicMock] = dict(self.stubs)

    def _owns(self, name: str) -> bool:
        return any(name == prefix or name.startswith(prefix + ".") for prefix in self._prefixes)

    @contextlib.contextmanager
    def active(self) -> Iterator[ModuleSandbox]:
        """Swap the sandbox's modules into ``sys.modules`` for the duration of the block."""
        saved = {name: module for name, module in sys.modules.items() if self._owns(name)}
        for name in saved:
            del sys.modules[name]
        sys.modules.update(self._modules)
        try:
            yield self
        finally:
            self._modules = {name: module for name, module in sys.modules.items() if self._owns(name)}
            for name in self._modules:
                del sys.modules[name]
            sys.modules.update(saved)

    def autouse_fixture(self):
        """Return an autouse fixture that keeps the sandbox active around each test of a module."""

        @pytest.fixture(autouse=True)
        def _module_sandbox():
            with self.active():
                yield self

        return _module_sandbox
