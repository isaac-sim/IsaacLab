# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Per-world time series that a simulation reads at a per-world cursor: replayed data or a pre-generated bank.

Driving data, such as noise realizations, load and solar profiles, or prices, is a bank of ``P`` series of ``T``
samples and ``C`` channels on the simulator's device. At each reset, a world draws a series and a start from its key
(the MDP's scene stream), so that episodes are reproducible and, with episode streams, independent of the world that
runs them; its cursor then advances with the physics steps. Everything is tensor work on the bank's device, which CUDA
graphs capture.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch

from isaaclab_experimental import mdp2

from .batched import FieldSpec

_GOLDEN = 0x9E3779B97F4A7C15 - (1 << 64)  # 64-bit golden-ratio multiplier, as a signed int64


def _mix(x: torch.Tensor) -> torch.Tensor:
    """Hash int keys to non-negative int64 values (multiply-xorshift)."""
    x = (x.to(torch.int64) & 0xFFFFFFFF) * _GOLDEN
    x = x ^ (x >> 31)
    x = x * _GOLDEN
    return (x ^ (x >> 29)) & 0x7FFFFFFFFFFFFFFF


class Stream:
    """A bank of series ``[P, T, C]`` read per world at ``cursor`` (``now``) and ``horizon`` control steps ahead
    (``window``), for forecasts.

    Args:
        name: Prefix of the stream's fields.
        channels: Names of the ``C`` channels.
        bank: The series, ``[P, T, C]``, on the simulator's device.
        num_worlds: Number of worlds.
        step_samples: Samples per control step: the spacing of the window, and the default advance.
        horizon: Control steps of the window, 0 for none.
        wrap: Whether a series wraps around at its end, as periodic series such as FFT noise do. Otherwise reads
            are clamped to its last sample and ``exhausted`` turns true at the step after which the next step's reads
            would pass its end.
        random_start: Whether a world starts at a random sample (within the range that leaves an episode some steps
            without wrapping), rather than at 0.
    """

    def __init__(
        self,
        name: str,
        channels: Sequence[str],
        bank: torch.Tensor,
        num_worlds: int,
        step_samples: int,
        horizon: int = 0,
        wrap: bool = True,
        random_start: bool = True,
    ):
        if bank.ndim != 3 or bank.shape[2] != len(channels):
            raise ValueError(f"Stream '{name}': bank must be [P, T, {len(channels)}], got {tuple(bank.shape)}.")
        self.name, self.channels, self.bank = name, tuple(channels), bank
        self.P, self.T, self.C = bank.shape
        self.step_samples, self.horizon, self.wrap, self.random_start = step_samples, horizon, wrap, random_start
        device = bank.device
        self.series = torch.zeros(num_worlds, dtype=torch.int64, device=device)
        self.cursor = torch.zeros(num_worlds, dtype=torch.int64, device=device)
        self.exhausted = torch.zeros(num_worlds, dtype=torch.bool, device=device)
        self._now = torch.zeros(num_worlds, self.C, dtype=bank.dtype, device=device)
        self._window = torch.zeros(num_worlds, self.C, max(horizon, 1), dtype=bank.dtype, device=device)
        self._exhausted = torch.zeros(num_worlds, 1, dtype=torch.float32, device=device)
        self._offsets = torch.arange(0, horizon + 1, device=device) * step_samples
        # Starts that leave every read of the first step in the series, without wrapping
        self._starts = self.T if wrap else max(1, self.T - (horizon + 1) * step_samples)

    def _times(self) -> torch.Tensor:
        """Sample indices of now and the window, (worlds, horizon + 1)."""
        times = self.cursor[:, None] + self._offsets[None, :]
        return times % self.T if self.wrap else times.clamp(max=self.T - 1)

    def _refresh(self) -> None:
        times = self._times()
        values = self.bank[self.series[:, None], times]  # (worlds, horizon + 1, C)
        self._now.copy_(values[:, 0])
        if self.horizon:
            self._window.copy_(values[:, 1:].transpose(1, 2))
        if not self.wrap:
            self.exhausted.copy_(self.cursor + (self.horizon + 1) * self.step_samples > self.T - 1)
        self._exhausted.copy_(self.exhausted[:, None])

    def reset(self, mask: torch.Tensor, keys: torch.Tensor | None) -> None:
        """Draw a series and a start for the worlds of ``mask`` from their ``keys`` (world indices without keys)."""
        keys = torch.arange(mask.shape[0], device=mask.device) if keys is None else keys
        hashed = _mix(keys)
        self.series.copy_(torch.where(mask, hashed % self.P, self.series))
        start = _mix(hashed) % self._starts if self.random_start else torch.zeros_like(hashed)
        self.cursor.copy_(torch.where(mask, start, self.cursor))
        self.exhausted.masked_fill_(mask, False)
        self._refresh()

    def advance(self, samples: int | None = None) -> None:
        """Move every world's cursor by ``samples`` (``step_samples`` by default)."""
        self.cursor.add_(self.step_samples if samples is None else samples)
        if self.wrap:
            self.cursor.remainder_(self.T)
        self._refresh()

    def now(self) -> torch.Tensor:
        """Each world's current sample, (worlds, C)."""
        return self._now

    def window(self) -> torch.Tensor:
        """Each world's samples 1 to ``horizon`` control steps ahead, (worlds, C, horizon)."""
        return self._window

    def field_specs(self) -> dict[str, FieldSpec]:
        """Fields that expose the stream to the MDP, for a simulator's ``declare``: ``<name>_now``, ``<name>_window``
        (with a horizon), and ``<name>_exhausted`` (1.0 once exhausted), with dimensions ``channels`` and
        ``horizon``."""
        specs = {f"{self.name}_now": FieldSpec(self._now, mdp2.FieldSchema(("channels",)))}
        if self.horizon:
            specs[f"{self.name}_window"] = FieldSpec(self._window, mdp2.FieldSchema(("channels", "horizon")))
        specs[f"{self.name}_exhausted"] = FieldSpec(self._exhausted, mdp2.FieldSchema(("flag",)))
        return specs

    def names(self) -> dict[str, tuple[str, ...]]:
        """Element names of the stream's dimensions, for a simulator's ``declare``."""
        return {
            "channels": self.channels,
            "horizon": tuple(f"+{k}" for k in range(1, self.horizon + 1)),
            "flag": ("exhausted",),
        }
