# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

# Copyright (c) 2024-2026 Robotics and AI Institute LLC dba RAI Institute. All rights reserved.

"""Roll and deformation terms of a trail.

Roll terms map the trail path, shape (N, 3), to roll angles [rad], shape (N,). Deformation terms map points,
shape (N, 3), to their displacements [m], shape (N, 3); they are evaluated once over all points of the terrain.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from . import trail_terrains_cfg as cfgs
    from .trail_terrains import Sampler


def constant_roll(cfg: cfgs.TrailConstantRollCfg, path: np.ndarray, sample: Sampler) -> np.ndarray:
    return np.full(len(path), sample.sign() * sample(cfg.angle))


def sine_roll(cfg: cfgs.TrailSineRollCfg, path: np.ndarray, sample: Sampler) -> np.ndarray:
    amplitude, period = sample(cfg.amplitude), sample(cfg.period)
    return amplitude * np.sin(2.0 * np.pi * path[:, 0] / period + sample((0.0, np.pi)))


def sine(cfg: cfgs.TrailSineDeformationCfg, points: np.ndarray, sample: Sampler) -> np.ndarray:
    phase = 2.0 * np.pi * (points[:, 0] - points[:, 0].min())
    delta = np.zeros_like(points)
    for _ in range(sample.integer(cfg.count)):
        amplitude, period = sample(cfg.amplitude), sample(cfg.period)
        delta[:, cfg.axis] += amplitude * np.sin(phase / period + sample((0.0, np.pi)))
    return delta


def ripple(cfg: cfgs.TrailRippleDeformationCfg, points: np.ndarray, sample: Sampler) -> np.ndarray:
    x = points[:, 0] - points[:, 0].min()
    length = x.max()
    envelope = sample(cfg.amplitude) * np.sin(2.0 * np.pi * x / length * round(length / sample(cfg.period_x)))
    delta = np.zeros_like(points)
    for _ in range(sample.integer(cfg.count)):
        delta[:, 2] += envelope * np.sin(2.0 * np.pi * points[:, 1] / sample(cfg.period_y) + sample((0.0, np.pi)))
    return delta


def slope(cfg: cfgs.TrailSlopeDeformationCfg, points: np.ndarray, sample: Sampler) -> np.ndarray:
    delta = np.zeros_like(points)
    delta[:, 2] = (points[:, 0] - points[:, 0].min()) * sample(cfg.slope)
    return delta


def noise(cfg: cfgs.TrailNoiseDeformationCfg, points: np.ndarray, sample: Sampler) -> np.ndarray:
    delta = np.zeros_like(points)
    for _ in range(sample.integer(cfg.count)):
        delta[:, 2] += sample.rng.uniform(-1.0, 1.0, len(points)) * sample(cfg.amplitude)
    return delta
