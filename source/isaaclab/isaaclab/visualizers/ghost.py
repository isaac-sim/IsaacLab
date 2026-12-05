# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Contract between a loop that owns ghost environments and a visualizer that draws them.

A ghost is a tinted, translucent copy of the robots of one slot of environments, overlaid on the reference slot. The
loop that owns the simulation decides what drives each slot, such as another policy checkpoint (see
:mod:`~isaaclab.visualizers.checkpoint_ghost`) or a reference motion. A visualizer only reads the controller to
overlay the slots and tint them.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import numpy as np

GHOST_COLORS: tuple[tuple[float, float, float], ...] = (
    (1.0, 0.1, 0.1),
    (0.1, 1.0, 0.25),
    (1.0, 0.85, 0.05),
    (0.1, 0.9, 1.0),
    (1.0, 0.2, 0.9),
    (1.0, 0.5, 0.05),
    (0.55, 0.3, 1.0),
)
"""Tint colors of the ghost slots in order; the reference slot keeps its native colors."""


@dataclass
class GhostSlot:
    """One simulated slice of environments driven by a single source."""

    index: int
    """Slot index. Slot 0 is the reference; the others are ghosts."""

    source: Any | None = None
    """What drives this slot, such as a checkpoint, or None when the slot is empty."""

    opacity: float = 0.4
    """Opacity of the slot's robots in ``[0, 1]``. Ignored for the reference slot."""

    tint: float = 0.7
    """How strongly :attr:`color` replaces the robots' native colors, in ``[0, 1]``.

    At ``1.0`` the color replaces all native colors and textures. Ignored for the reference slot.
    """

    visible: bool = True
    """Whether the slot's robots are drawn. A hidden slot keeps its source and keeps running."""

    color: tuple[float, float, float] | None = None
    """Tint color of the slot's robots, or None to keep the native colors."""

    label: str = ""
    """Short label shown in the HUD."""

    @property
    def active(self) -> bool:
        """Whether a source drives the slot."""
        return self.source is not None

    @property
    def shown(self) -> bool:
        """Whether the slot has a source and is set to be drawn."""
        return self.source is not None and self.visible


@dataclass
class GhostLayout:
    """How environments map to slots.

    The simulated environments are split evenly among the slots that have a source, in slot order: the first active
    slot (the reference) owns the first ``slice_size`` environments, the next active slot the following
    ``slice_size``, and so on. Activating or emptying a slot therefore changes :attr:`slice_size`. Environments
    beyond the last active slot's share, when the split leaves a remainder, belong to no slot.
    """

    num_envs: int
    """Number of simulated environments."""

    num_slots: int
    """Largest number of slots, including the reference."""

    slots: list[GhostSlot] = field(default_factory=list)
    """Slot state, indexed by slot."""

    def __post_init__(self) -> None:
        if self.num_envs < 1 or self.num_slots < 2:
            raise ValueError("Ghosts need at least one environment and two slots.")
        if not self.slots:
            self.slots = [GhostSlot(index=s) for s in range(self.num_slots)]
            for slot in self.slots[1:]:
                slot.color = GHOST_COLORS[(slot.index - 1) % len(GHOST_COLORS)]

    @property
    def active_slots(self) -> list[GhostSlot]:
        """Slots that have a source, in slot order."""
        return [slot for slot in self.slots if slot.active]

    @property
    def slice_size(self) -> int:
        """Environments per active slot: the simulated environments split evenly among them."""
        return max(1, self.num_envs // max(1, len(self.active_slots)))

    def slot_start(self, slot_index: int) -> int:
        """Return the first environment of an active slot."""
        ranks = [slot.index for slot in self.active_slots]
        return ranks.index(slot_index) * self.slice_size

    def visible_env_ids(self, per_slot: int) -> list[int]:
        """Return the environments to show when each shown slot shows its first ``per_slot`` environments."""
        size = self.slice_size
        per_slot = max(0, min(int(per_slot), size))
        return [self.slot_start(slot.index) + i for slot in self.slots if slot.shown for i in range(per_slot)]

    def slot_of_env(self, env_ids: np.ndarray) -> np.ndarray:
        """Return the slot index of each environment id, or -1 for ids that belong to no active slot."""
        env_ids = np.asarray(env_ids)
        active = [slot.index for slot in self.active_slots]
        result = np.full(env_ids.shape, -1, dtype=np.int64)
        if active:
            rank = env_ids // self.slice_size
            valid = (env_ids >= 0) & (rank < len(active))
            result[valid] = np.asarray(active)[rank[valid]]
        return result


class GhostController(ABC):
    """Loop side of ghosts, read by the visualizer to overlay and tint the slots."""

    layout: GhostLayout
    """Environment-to-slot layout and slot state."""

    @abstractmethod
    def apply_pending_restart(self) -> None:
        """Reset the environments now when a slot change asked for a restart that the next step would apply.

        The viewer calls this while the simulation is paused, because no step runs then and a slot that was just
        filled would otherwise stay in whatever pose its idle slot ended in.
        """

    @abstractmethod
    def reference_env_ids(self) -> np.ndarray:
        """Return the reference environment of each environment, shape ``[num_envs]``; references map to themselves."""

    @abstractmethod
    def env_origin_offsets(self) -> np.ndarray:
        """Return per-environment offsets [m], shape ``[num_envs, 3]``, that move each ghost onto the reference."""
