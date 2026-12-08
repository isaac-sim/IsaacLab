# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Newton GL selector for packaged demos and examples."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .programs import ProgramSpec
    from .sim import SimulationContext


class ProgramBrowser:
    """List packaged programs in Newton GL windows and remember the one the user picks.

    Picking a program or requesting a reset stops the current simulation. After the program
    cleans up, the launcher retains the window between Kitless programs or starts a fresh process for Kit.
    """

    def __init__(
        self, catalogs: dict[str, tuple[ProgramSpec, ...]], current: tuple[str, ProgramSpec] | None = None
    ) -> None:
        """Initialize the browser.

        Args:
            catalogs: Programs keyed by the CLI command that runs them, e.g. ``"demo"``. Programs
                that cannot run with Newton GL or are missing optional modules are left out.
            current: CLI command and program running in the viewer.
        """
        self.selected: tuple[str, ProgramSpec] | None = None
        """CLI command and program picked by the user, or None."""
        self.restart_requested = False
        """Whether the current program should restart after its simulation closes."""
        self._programs: dict[str, tuple[str, ProgramSpec]] = {}
        self._tree: dict[str, list[tuple[str, str]]] = {}
        for command, catalog in catalogs.items():
            category = f"Isaac Lab/{command.title()}s"
            for program in catalog:
                if program.newton_gl_args is None or program.missing_modules():
                    continue
                key = f"{command}:{program.name}"
                self._programs[key] = (command, program)
                self._tree.setdefault(category, []).append((program.name, key))
        self._current = f"{current[0]}:{current[1].name}" if current is not None else None
        self._attached: set[int] = set()

    def attach(self, sim: SimulationContext) -> None:
        """Add the program list to every Newton GL window of a simulation.

        Args:
            sim: Simulation whose visualizers receive the list. Windows that already show it are skipped.
        """
        for visualizer in sim.visualizers:
            if visualizer.cfg.backend.visualizer_type == "newton" and id(visualizer) not in self._attached:
                self._attached.add(id(visualizer))
                visualizer._configure_program_browser(
                    self._tree, self._select_callback(sim), self._restart_callback(sim), self._current
                )

    def _select_callback(self, sim: SimulationContext) -> Callable[[str], None]:
        def select(key: str) -> None:
            if key in self._programs and self.selected is None and not self.restart_requested:
                self.selected = self._programs[key]
                sim.stop()

        return select

    def _restart_callback(self, sim: SimulationContext) -> Callable[[], None]:
        def restart() -> None:
            if self.selected is None and not self.restart_requested:
                self.restart_requested = True
                sim.stop()

        return restart
