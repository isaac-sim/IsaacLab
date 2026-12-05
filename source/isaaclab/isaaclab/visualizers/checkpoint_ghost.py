# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Contract between a policy playback loop and a visualizer that shows Checkpoint Ghosts.

Checkpoint Ghosts overlay several checkpoints of the same task in one viewer. They are
:mod:`ghosts <isaaclab.visualizers.ghost>` whose slots are driven by policy checkpoints. The playback loop owns the
simulation and the policies; a visualizer only reads the controller to draw its HUD and tint the ghosts.
"""

from __future__ import annotations

from abc import abstractmethod
from dataclasses import dataclass

from .ghost import GhostController


@dataclass(frozen=True)
class CheckpointGhostCheckpoint:
    """A checkpoint that can be loaded into a ghost slot."""

    path: str
    """Absolute path to the checkpoint file."""

    run: str
    """Name of the training run directory that holds the checkpoint."""

    name: str
    """Checkpoint file name."""

    modified: float
    """Modification time of the checkpoint file, as seconds since the epoch."""


class CheckpointGhostController(GhostController):
    """Playback-loop side of Checkpoint Ghosts, read and driven by the visualizer HUD.

    Each slot's :attr:`~isaaclab.visualizers.ghost.GhostSlot.source` is a :class:`CheckpointGhostCheckpoint`.
    """

    @property
    @abstractmethod
    def checkpoint_root(self) -> str:
        """Directory searched for compatible checkpoints."""

    @abstractmethod
    def browse(self, directory: str) -> tuple[list[str], list[CheckpointGhostCheckpoint]]:
        """List a directory for the checkpoint window.

        Args:
            directory: Directory to list; it may be anywhere on the filesystem.

        Returns:
            The names of its subdirectories and the checkpoint files in it that can be loaded.

        Raises:
            OSError: If the directory cannot be read.
        """

    @abstractmethod
    def other_task(self, directory: str) -> str | None:
        """Return the task of the run saved in ``directory`` when it is not the running task, else None.

        The checkpoint window uses this to flag runs whose checkpoints cannot fit the running policy.
        """

    @abstractmethod
    def add_ghost(self, checkpoint: CheckpointGhostCheckpoint) -> str | None:
        """Load a checkpoint into the first empty ghost slot.

        Returns:
            None on success, otherwise a message explaining why the checkpoint could not be loaded.
        """

    @abstractmethod
    def remove_ghost(self, slot_index: int) -> None:
        """Empty a ghost slot; the reference slot cannot be removed."""

    @abstractmethod
    def replace_ghost(self, slot_index: int, checkpoint: CheckpointGhostCheckpoint) -> str | None:
        """Load a checkpoint into a given ghost slot, in place of the one it holds.

        Returns:
            None on success, otherwise a message explaining why the checkpoint could not be loaded.
        """
