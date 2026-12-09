# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Success-guided sampling of how an episode starts.

Starts are sorted into bins. Each bin keeps how its last episodes ended, and a bin is drawn the more often the nearer
its success rate is to a target rate: starts the policy always solves and starts it never solves both teach little.
After "success guided sampling" in https://arxiv.org/abs/2610.12465, section 3.2 and appendix B.2.
"""

from __future__ import annotations

import torch


class SuccessHistory:
    """How the last episodes that started in each of a set of bins ended.

    Args:
        bins: Number of bins.
        device: Where the histories are kept.
        history: Episodes of a bin its success rate is taken over.
    """

    def __init__(self, bins: int, device: str | torch.device = "cpu", history: int = 100):
        if history <= 0:
            raise ValueError("A history holds at least one episode.")
        self.outcomes = torch.zeros(bins, history, device=device)
        """Whether each bin's last episodes succeeded, as a ring; shape (bins, history)."""
        self.episodes = torch.zeros(bins, dtype=torch.long, device=device)
        """Episodes that have ended in each bin, shape (bins,)."""

    @property
    def counts(self) -> torch.Tensor:
        """Episodes each bin's success rate is taken over, shape (bins,)."""
        return self.episodes.clamp(max=self.outcomes.shape[1])

    @property
    def rates(self) -> torch.Tensor:
        """Success rate of each bin over its last episodes, zero for a bin with none; shape (bins,)."""
        return self.outcomes.sum(dim=-1) / self.counts.clamp(min=1)

    def update(self, bins: torch.Tensor, succeeded: torch.Tensor) -> None:
        """Record how episodes ended.

        Args:
            bins: The bin each episode started in, shape (count,).
            succeeded: Whether each episode succeeded, shape (count,).
        """
        if len(bins) == 0:
            return
        # Episodes that end in one bin at once take that bin's next places in the order they are given.
        order = bins.argsort(stable=True)
        bins, succeeded = bins[order], succeeded[order]
        ended = torch.bincount(bins, minlength=len(self.episodes))
        rank = torch.arange(len(bins), device=bins.device) - (ended.cumsum(dim=0) - ended)[bins]
        size = self.outcomes.shape[1]
        # Of more episodes than a ring holds, the last ones stay.
        kept = rank >= ended[bins] - size
        place = (self.episodes[bins] + rank) % size
        self.outcomes[bins[kept], place[kept]] = succeeded[kept].float()
        self.episodes += ended


class SuccessGuidedSampler(SuccessHistory):
    """Draws bins by how often the episodes that started in them have succeeded lately.

    Args:
        bins: Number of bins.
        device: Where the histories are kept.
        history: Episodes of a bin its success rate is taken over.
        target: Success rate at which a bin is drawn most often.
        concentration: How sharply a bin's weight falls away from ``target``; zero draws every bin alike.
        temperature: Flattens the weights: probabilities go as the weights to the power ``1 / temperature``.
        epsilon: Floor of a weight, which keeps a bin that never or always succeeds in the draw.
    """

    def __init__(
        self,
        bins: int,
        device: str | torch.device = "cpu",
        history: int = 100,
        target: float = 0.5,
        concentration: float = 1.0,
        temperature: float = 2.0,
        epsilon: float = 1.0e-4,
    ):
        super().__init__(bins, device, history)
        if not 0.0 <= target <= 1.0 or concentration < 0.0 or temperature < 1.0:
            raise ValueError("Sampling needs target in [0, 1], concentration >= 0 and temperature >= 1.")
        if not 0.0 < epsilon < 1.0:
            raise ValueError("Sampling needs epsilon in (0, 1).")
        self.target, self.concentration, self.temperature, self.epsilon = target, concentration, temperature, epsilon

    def probabilities(self) -> torch.Tensor:
        """Probability of drawing each bin, shape (bins,)."""
        rates = self.rates
        power = self.concentration * self.target
        weight = (rates + self.epsilon).pow(power) * (1.0 - rates + self.epsilon).pow(self.concentration - power)
        return (weight.clamp(min=self.epsilon).log() / self.temperature).softmax(dim=0)

    def sample(self, count: int) -> torch.Tensor:
        """Draw ``count`` bins, shape (count,)."""
        return torch.multinomial(self.probabilities(), count, replacement=True)
