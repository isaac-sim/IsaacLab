# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Warp-native scores for selecting reset states from caller-owned metrics."""

from __future__ import annotations

import functools
import math
from collections.abc import Mapping
from typing import Any, Protocol

import numpy as np
import warp as wp

from isaaclab.utils import instantiate
from isaaclab.utils.warp import ProxyArray

from .sampling_scores_cfg import BalancedStrataScoreCfg, BetaSamplingScoreCfg


@wp.func
def beta_sampling_score(rate: float, target: float, kappa: float) -> float:
    """Evaluate a Beta kernel scaled to one at its mode, ``target``."""
    if kappa == 0.0:
        return 1.0
    rate = wp.clamp(rate, 0.0, 1.0)
    if target == 0.0:
        return wp.pow(1.0 - rate, kappa)
    if target == 1.0:
        return wp.pow(rate, kappa)
    if rate == 0.0 or rate == 1.0:
        return 0.0
    log_score = target * wp.log(rate / target)
    log_score += (1.0 - target) * wp.log((1.0 - rate) / (1.0 - target))
    return wp.exp(wp.min(0.0, kappa * log_score))


@wp.kernel
def _beta_sampling_score(metric: wp.array(dtype=Any), target: float, kappa: float, out: wp.array(dtype=float)):
    i = wp.tid()
    out[i] = beta_sampling_score(float(metric[i]), target, kappa)


class SamplingScore(Protocol):
    """Write finite non-negative scores into caller-owned Warp storage without mutating metrics."""

    def score(self, metrics: Mapping[str, wp.array], out: wp.array) -> None:
        """Write one score per catalog entry; all storage is allocated before capture."""
        ...


class BetaSamplingScore:
    """Score the configured metric through :func:`beta_sampling_score`."""

    def __init__(self, cfg: BetaSamplingScoreCfg) -> None:
        if not math.isfinite(cfg.target) or not 0.0 <= cfg.target <= 1.0:
            raise ValueError("target must be finite and in [0, 1].")
        if not math.isfinite(cfg.kappa) or cfg.kappa < 0.0:
            raise ValueError("kappa must be finite and non-negative.")
        self.cfg = cfg

    def score(self, metrics: Mapping[str, wp.array], out: wp.array) -> None:
        """Write scores using the current metric values, without device allocation or synchronization."""
        wp.launch(
            _beta_sampling_score,
            out.shape,
            [metrics[self.cfg.metric], self.cfg.target, self.cfg.kappa, out],
            device=out.device,
        )


class BalancedStrataScore:
    """Balance the configured weighted scores over the axes of the strata, the N-axis form of NIST's balancing of
    reset labels by assembly variants.

    The first score reads the strata from the metric and allocates, so make it before CUDA graph capture; the sampler
    does at construction. Later scores sum each stratum's weights in catalog order, so that they do not depend on
    thread timing.

    Attributes:
        stratum_probabilities: Borrowed probabilities of drawing each stratum, shape [prod(strata_shape)], None
            before the first score.
    """

    def __init__(self, cfg: BalancedStrataScoreCfg) -> None:
        if not cfg.strata_shape or any(type(size) is not int or size < 1 for size in cfg.strata_shape):
            raise ValueError("strata_shape must hold one positive category count per axis.")
        if cfg.iterations < 0:
            raise ValueError("iterations must be non-negative.")
        weights = [float(score.weight) for score in cfg.scores]
        if any(not math.isfinite(weight) or weight < 0 for weight in [cfg.uniform_weight, *weights]):
            raise ValueError("uniform_weight and score weights must be finite and non-negative.")
        self.cfg = cfg
        self._scores: list[SamplingScore] = [instantiate(score) for score in cfg.scores]
        self._weights_of_scores = weights
        self.stratum_probabilities: ProxyArray | None = None

    def score(self, metrics: Mapping[str, wp.array], out: wp.array) -> None:
        """Write the balanced probability of each entry, without device allocation or synchronization after the
        first score."""
        if self.stratum_probabilities is None:
            self._init_strata(metrics[self.cfg.metric], out)
        for i, score in enumerate(self._scores):
            score.score(metrics, self._score_values[i])
        wp.launch(
            _combine_scores,
            out.shape,
            [self._score_values, self._score_weights, self.cfg.uniform_weight, self._weights],
            device=out.device,
        )
        num_strata = self._stratum_weights.shape[0]
        wp.launch(
            _sum_strata,
            num_strata,
            [self._weights, self._stratum_order, self._stratum_start, self._stratum_end, self._stratum_weights],
            device=out.device,
        )
        wp.launch(
            _balance_strata,
            1,
            [
                self._stratum_weights,
                self._axis_sizes,
                self._axis_strides,
                self.cfg.iterations,
                self._marginals,
                self._stratum_scales,
                self.stratum_probabilities.warp,
            ],
            device=out.device,
        )
        wp.launch(
            _scale_by_stratum, out.shape, [self._strata, self._stratum_scales, self._weights, out], device=out.device
        )

    def _init_strata(self, strata: wp.array, out: wp.array) -> None:
        """Order the entries by stratum and allocate the balancing's storage."""
        shape = tuple(self.cfg.strata_shape)
        num_strata = math.prod(shape)
        labels = strata.numpy().astype(np.int64)
        if (
            strata.dtype not in (wp.int32, wp.int64)
            or strata.shape != out.shape
            or np.any((labels < 0) | (labels >= num_strata))
        ):
            raise ValueError(f"strata must be integer stratum indices in [0, {num_strata}), one per entry.")
        order = np.argsort(labels, kind="stable")
        bounds = np.searchsorted(labels[order], np.arange(num_strata + 1))
        strides = [math.prod(shape[axis + 1 :]) for axis in range(len(shape))]
        array = functools.partial(wp.array, device=out.device)
        self._strata = array(labels, dtype=wp.int32)
        self._stratum_order = array(order, dtype=wp.int32)
        self._stratum_start = array(bounds[:-1], dtype=wp.int32)
        self._stratum_end = array(bounds[1:], dtype=wp.int32)
        self._axis_sizes, self._axis_strides = array(shape, dtype=wp.int32), array(strides, dtype=wp.int32)
        self._score_weights = array(self._weights_of_scores, dtype=wp.float64)
        self._score_values = wp.empty((len(self._scores), out.shape[0]), dtype=float, device=out.device)
        self._weights = wp.empty(out.shape[0], dtype=wp.float64, device=out.device)
        self._stratum_weights = wp.zeros(num_strata, dtype=wp.float64, device=out.device)
        self._stratum_scales = wp.zeros_like(self._stratum_weights)
        self._marginals = wp.zeros(max(shape), dtype=wp.float64, device=out.device)
        self.stratum_probabilities = ProxyArray(wp.zeros(num_strata, dtype=float, device=out.device))


@wp.kernel
def _combine_scores(
    scores: wp.array2d(dtype=float),
    weights: wp.array(dtype=wp.float64),
    uniform_weight: wp.float64,
    out: wp.array(dtype=wp.float64),
):
    state_index = wp.tid()
    value = uniform_weight
    for term in range(weights.shape[0]):
        value += weights[term] * wp.float64(scores[term, state_index])
    out[state_index] = value


@wp.kernel
def _sum_strata(
    weights: wp.array(dtype=wp.float64),
    order: wp.array(dtype=wp.int32),
    start: wp.array(dtype=wp.int32),
    end: wp.array(dtype=wp.int32),
    stratum_weights: wp.array(dtype=wp.float64),
):
    """Sum the weights of each stratum in catalog order, so that the sums do not depend on thread timing."""
    stratum = wp.tid()
    total = wp.float64(0.0)
    for i in range(start[stratum], end[stratum]):
        total += weights[order[i]]
    stratum_weights[stratum] = total


@wp.kernel
def _balance_strata(
    stratum_weights: wp.array(dtype=wp.float64),
    axis_sizes: wp.array(dtype=wp.int32),
    axis_strides: wp.array(dtype=wp.int32),
    iterations: int,
    marginals: wp.array(dtype=wp.float64),
    scales: wp.array(dtype=wp.float64),
    probabilities: wp.array(dtype=float),
):
    """Fit the strata's weights to equal marginals on every axis by iterative proportional fitting, then write each
    stratum's probability and the factor that scales its entries' weights. One thread: the strata are few."""
    tiny = wp.float64(1.1754943508222875e-38)  # The smallest normal float32, as in MDP1's balancing
    num_strata = stratum_weights.shape[0]
    for stratum in range(num_strata):
        scales[stratum] = stratum_weights[stratum]
    for _ in range(iterations):
        for axis in range(axis_sizes.shape[0]):
            size, stride = axis_sizes[axis], axis_strides[axis]
            for category in range(size):
                marginals[category] = wp.float64(0.0)
            for stratum in range(num_strata):
                category = (stratum // stride) % size
                marginals[category] += scales[stratum]
            for stratum in range(num_strata):
                category = (stratum // stride) % size
                scales[stratum] /= wp.max(marginals[category], tiny) * wp.float64(size)
    total = wp.float64(0.0)
    for stratum in range(num_strata):
        total += scales[stratum]
    for stratum in range(num_strata):
        balanced = scales[stratum] / wp.max(total, tiny)
        probabilities[stratum] = float(balanced)
        scales[stratum] = balanced / wp.max(stratum_weights[stratum], tiny)


@wp.kernel
def _scale_by_stratum(
    strata: wp.array(dtype=wp.int32),
    scales: wp.array(dtype=wp.float64),
    weights: wp.array(dtype=wp.float64),
    out: wp.array(dtype=float),
):
    state_index = wp.tid()
    out[state_index] = float(weights[state_index] * scales[strata[state_index]])
