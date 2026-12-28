# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Configuration for native reset-state scoring."""

from dataclasses import MISSING

from isaaclab.utils import configclass


@configclass
class SamplingScoreCfg:
    """Configure a scorer accepting this config and implementing ``score(metrics, out)``."""

    class_type: type | str = MISSING
    """Runtime scorer class."""
    weight: float = 1.0
    """Non-negative contribution before normalization."""


@configclass
class BetaSamplingScoreCfg(SamplingScoreCfg):
    """Configure a Beta kernel score with a peak of one at the target metric value."""

    class_type: type | str = "{DIR}.sampling_scores:BetaSamplingScore"
    metric: str = "success_rate"
    """Name of the per-entry metric, with values in [0, 1]."""
    target: float = 0.5
    """Metric value where the score is one."""
    kappa: float = 2.0
    """Concentration; zero gives a constant score, larger values narrow its unit-height peak."""


@configclass
class BalancedStrataScoreCfg(SamplingScoreCfg):
    """Configure a score that balances the weighted draws over the axes of the entries' strata.

    Use it with one catalog group and the sampler's ``uniform_weight`` at zero, so that the draws keep the balance.
    """

    class_type: type | str = "{DIR}.sampling_scores:BalancedStrataScore"
    metric: str = "strata"
    """Name of the per-entry integer metric holding each entry's stratum, the flat index of its categories on the axes
    of ``strata_shape``, such as ``strategy * num_objects + object``. Read once, at the first score."""
    strata_shape: tuple[int, ...] = MISSING
    """Number of categories on each axis of the strata."""
    iterations: int = 4
    """Iterations of marginal balancing: each draws the strata of each axis, such as the reset strategy and the
    object, equally often, while the weights of the entries within a stratum, and the ratios of the strata where the
    axes cross, keep the scores'. Zero keeps the scores' distribution."""
    scores: list[SamplingScoreCfg] = [BetaSamplingScoreCfg(weight=0.25)]
    """Weighted scores to balance, as in :class:`~isaaclab.envs.reset.ResetStateSamplerCfg`."""
    uniform_weight: float = 0.0501
    """Weight added to every entry before balancing."""
