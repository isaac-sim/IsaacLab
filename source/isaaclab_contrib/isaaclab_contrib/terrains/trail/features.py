# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

# Copyright (c) 2024-2026 Robotics and AI Institute LLC dba RAI Institute. All rights reserved.

"""Features repeated along a trail.

Each feature is built in a local frame whose x axis follows the trail from the feature start, with y to the left
and z up. Profiles are 2D polygons swept by :func:`~.trail_terrains.sweep`: a profile swept along +x maps its
first coordinate to -y and its second to -z, so profiles are drawn with heights negative.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

import numpy as np
import trimesh

from .trail_terrains import sweep

if TYPE_CHECKING:
    from . import features_cfg
    from .trail_terrains import Sampler


class TrailSegment(NamedTuple):
    """Geometry of one feature in its local frame."""

    path: np.ndarray | None = None
    """Ground path under the feature [m], shape (N, 3). None follows the feature's extent at constant height."""

    mesh: trimesh.Trimesh | None = None
    """Geometry placed on the trail."""

    bump: np.ndarray | None = None
    """Height added to the trail surface at each path point [m], shape (N,)."""


def waves(cfg: features_cfg.TrailWavesCfg, sample: Sampler, length: float, width: float, wall_width: float):
    x = np.linspace(0.0, length, cfg.resolution)
    return TrailSegment(path=_along_x(x), bump=0.5 * sample(cfg.height) * (1.0 - np.cos(2.0 * np.pi * x / length)))


def jumps(cfg: features_cfg.TrailJumpsCfg, sample: Sampler, length: float, width: float, wall_width: float):
    height = sample(cfg.height)
    plateau = sample(cfg.plateau) * length
    ramp = 0.5 * (length - plateau)
    x = np.linspace(0.0, length, cfg.resolution)
    bump = height * (1.0 - np.cos(0.5 * np.pi * np.clip(np.minimum(x, length - x) / ramp, 0.0, 1.0)))
    if cfg.gap and plateau > 0.0:
        floor = sample((0.05, 0.2))
        s = (x - ramp) / plateau
        dip = floor + (1.0 - floor) * (0.5 * (np.cos(2.0 * np.pi * s) + 1.0)) ** sample.integer(cfg.sharpness)
        bump = np.where((s > 0.0) & (s < 1.0), height * dip, bump)
    return TrailSegment(path=_along_x(x), bump=bump)


def stones(cfg: features_cfg.TrailStonesCfg, sample: Sampler, length: float, width: float, wall_width: float):
    height = sample(cfg.height)
    s = np.linspace(0.0, 1.0, cfg.resolution)
    rows = [np.zeros((0, 3))]
    while rows[-1].size == 0 or rows[-1][-1, 1] < width - 0.5 * length:
        start = rows[-1][-1, 1] + sample(cfg.spacing) if rows[-1].size else 0.0
        depth = -height * (1.0 - np.sin(np.pi * s)) ** sample.integer(cfg.sharpness)
        rows.append(np.stack([0.0 * s, start + s * length, depth], 1))
    path = np.vstack(rows)
    path[:, 1] -= 0.5 * path[-1, 1]
    return TrailSegment(mesh=sweep(_bump_profile(length, height, s, sample.integer(cfg.sharpness)), path))


def roots(cfg: features_cfg.TrailRootsCfg, sample: Sampler, length: float, width: float, wall_width: float):
    s = np.linspace(0.0, 1.0, int((wall_width + width) * cfg.resolution * 2.0))

    def meander(amplitude):
        return sample(amplitude) * np.sin(2.0 * np.pi * s / sample(cfg.period) + sample((0.0, np.pi)))

    path = np.stack([meander(cfg.amplitude_x), (s - 0.5) * (width + 2.0 * wall_width), meander(cfg.amplitude_z)], 1)
    profile = _bump_profile(
        length, sample(cfg.height), np.linspace(0.0, 1.0, cfg.resolution), sample.integer(cfg.sharpness)
    )
    return TrailSegment(mesh=sweep(profile, path))


def ramps(cfg: features_cfg.TrailRampsCfg, sample: Sampler, length: float, width: float, wall_width: float):
    profile = _ramp_profile(length, sample(cfg.height), cfg.resolution, sample(cfg.elevation))
    return TrailSegment(mesh=sweep(profile, _across(sample(cfg.relative_width) * width, cfg.resolution)))


def parallel_ramps(
    cfg: features_cfg.TrailParallelRampsCfg, sample: Sampler, length: float, width: float, wall_width: float
):
    count = sample.integer(cfg.count)
    lane = width / count
    heights = np.array([sample(cfg.relative_height) for _ in range(count)])
    heights[np.argmax(heights)] = 1.0
    lanes = []
    for i, relative_height in enumerate(heights):
        path = _across(lane, cfg.resolution)
        path[:, 1] += (i + 0.5) * lane - 0.5 * width
        profile = _ramp_profile(length, relative_height * sample(cfg.height), cfg.resolution, sample(cfg.elevation))
        lanes.append(sweep(profile, path))
    return TrailSegment(mesh=trimesh.util.concatenate(lanes))


def sine_curves(cfg: features_cfg.TrailSineCurvesCfg, sample: Sampler, length: float, width: float, wall_width: float):
    count = sample.integer(cfg.count)
    s = np.linspace(0.0, 1.0, 2 * cfg.resolution * count)
    y = 0.5 * (1.0 - np.cos(2.0 * count * np.pi * s)) * sample.sign() * sample(cfg.amplitude)
    return TrailSegment(path=np.stack([s * length, y, 0.0 * s], 1))


def drops(cfg: features_cfg.TrailDropsCfg, sample: Sampler, length: float, width: float, wall_width: float):
    return TrailSegment(path=_cosine_drop(length, sample(cfg.amplitude), sample.integer(cfg.count), cfg.resolution))


def wings(cfg: features_cfg.TrailWingsCfg, sample: Sampler, length: float, width: float, wall_width: float):
    radius = sample(cfg.radius) + wall_width + 0.5 * width
    angle = 0.5 * np.pi * sample(cfg.angle)
    slope = sample(cfg.slope)
    max_wing_length = sample(cfg.max_wing_length)
    side = sample.sign()
    if not 0.0 <= angle <= 0.5 * np.pi:
        raise ValueError(f"Wing angle must be a fraction of 90 degrees in [0, 1], got {angle / (0.5 * np.pi)}.")
    if 2.0 * radius > max_wing_length:
        raise ValueError(f"Wing radius {radius} exceeds half the maximum wing length {max_wing_length}.")

    s = angle * np.linspace(0.0, 1.0, cfg.resolution)
    x1, y1 = radius * np.sin(s), radius * (1.0 - np.cos(s))
    center = np.array([x1[-1] + radius * np.sin(angle), y1[-1] - radius * np.cos(angle)])
    straight = 0.5 * length - 2.0 * x1[-1]
    if straight < 0.0:
        raise ValueError("Wing arcs exceed the feature length; reduce the radius or increase the length.")
    center += straight * np.array([1.0, np.tan(angle)])
    overshoot = center[1] - (max_wing_length - radius)
    if overshoot > 0.0:
        center[1] -= overshoot
        center[0] = center[0] - overshoot / np.tan(angle) if angle < 0.5 * np.pi else 2.0 * radius
    phase = 0.5 * np.pi - angle + s
    x = np.concatenate([x1, center[0] - radius * np.cos(phase)])
    y = np.concatenate([y1, center[1] + radius * np.sin(phase)])
    x, y = np.concatenate([x, x + x[-1]]), side * np.concatenate([y, y[::-1]])
    return TrailSegment(path=np.stack([x, y, (x - x[0]) * slope], 1))


def skinny(cfg: features_cfg.TrailSkinnyCfg, sample: Sampler, length: float, width: float, wall_width: float):
    beam_width, thickness, knot = sample(cfg.beam_width), sample(cfg.beam_thickness), sample(cfg.knot)
    if not 0.0 <= knot <= 0.5:
        raise ValueError(f"Skinny knot must be in [0, 0.5], got {knot}.")
    zig_zag = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.05 * length, 0.0, 0.0],
            [knot * length, sample(cfg.amplitude_y), sample(cfg.amplitude_z)],
            [(1.0 - knot) * length, sample(cfg.amplitude_y), sample(cfg.amplitude_z)],
            [0.95 * length, 0.0, 0.0],
            [length, 0.0, 0.0],
        ]
    )
    beam = sweep(_box_profile(beam_width, thickness), zig_zag)
    offset = sample((-0.5, 0.5)) * abs(width - beam_width)
    beam.apply_translation([0.0, 0.5 * beam_width + offset, cfg.lift * thickness])

    flat = sample(cfg.flat_fraction) * length
    half = _cosine_drop(0.5 * (length - flat), -sample(cfg.depth), 1, cfg.resolution)
    rise = half[::-1] * [-1.0, 1.0, 1.0] + [length, 0.0, 0.0]
    return TrailSegment(path=np.vstack([half, rise]), mesh=beam)


def loops(cfg: features_cfg.TrailLoopsCfg, sample: Sampler, length: float, width: float, wall_width: float):
    loop_width = sample(cfg.loop_width)
    rise = sample.sign() * loop_width
    s = np.linspace(0.0, 1.0, cfg.resolution)
    radius = 0.5 * length
    path = np.stack([-radius * np.sin(2.0 * np.pi * s), radius * (1.0 - np.cos(2.0 * np.pi * s)), rise * (s - 0.5)], 1)
    loop = sweep(_box_profile(cfg.thickness, loop_width), path)
    loop.apply_transform(trimesh.transformations.rotation_matrix(0.5 * np.pi, [1.0, 0.0, 0.0]))
    loop.apply_translation([0.0, 0.5 * loop_width, -cfg.thickness])
    return TrailSegment(mesh=loop)


def stairs(cfg: features_cfg.TrailStairsCfg, sample: Sampler, length: float, width: float, wall_width: float):
    height = sample(cfg.height)
    steps = max(int(length // sample(cfg.step_width)), 1)
    x = np.repeat(np.linspace(0.0, length, steps + 1), 2)[1:-1]
    z = -np.repeat(np.linspace(0.0, height, steps + 1)[1:], 2)
    profile = np.vstack([[0.0, 0.0], np.stack([x, z], 1), [length, 0.0]])
    stair = sweep(profile, _across(width, cfg.resolution))
    return TrailSegment(path=np.array([[0.0, 0.0, 0.0], [length, 0.0, height]]), mesh=stair)


def slalom(cfg: features_cfg.TrailSlalomCfg, sample: Sampler, length: float, width: float, wall_width: float):
    radius, height = sample(cfg.radius), sample(cfg.height)
    pole = trimesh.creation.cylinder(radius=radius, height=1.2 * height, sections=sample.integer(cfg.edges))
    bounds = cfg.noise * np.array([radius, radius, height])
    pole.vertices += sample.rng.uniform(-bounds, bounds, pole.vertices.shape)
    offset = 0.5 * (width + wall_width) * sample(cfg.offset) * sample.sign()
    pole.apply_translation([0.5 * length, offset, 0.4 * height])
    return TrailSegment(mesh=pole)


def _along_x(x: np.ndarray) -> np.ndarray:
    return np.stack([x, 0.0 * x, 0.0 * x], 1)


def _across(width: float, resolution: int) -> np.ndarray:
    """Straight path across the trail, centered on it."""
    y = np.linspace(-0.5 * width, 0.5 * width, resolution)
    return np.stack([0.0 * y, y, 0.0 * y], 1)


def _cosine_drop(length: float, amplitude: float, count: int, resolution: int) -> np.ndarray:
    s = np.linspace(0.0, 1.0, resolution * count)
    return np.stack([s * length, 0.0 * s, 0.5 * (1.0 - np.cos(count * np.pi * s)) * amplitude], 1)


def _bump_profile(length: float, height: float, s: np.ndarray, sharpness: float) -> np.ndarray:
    return np.stack([s * length, ((1.0 - np.sin(np.pi * s)) ** sharpness - 1.0) * height], 1)


def _ramp_profile(length: float, height: float, resolution: int, elevation: float) -> np.ndarray:
    s = np.linspace(0.0, 1.0, resolution)
    ramp = np.stack([s * length, (s - 1.0) * height - elevation], 1)
    floor = np.stack([s[::-1] * length, 0.0 * s], 1)
    return np.vstack([ramp, floor if elevation > 0.0 else floor[1:]])


def _box_profile(length: float, height: float) -> np.ndarray:
    return np.array([[0.0, 0.0], [0.0, -height], [length, -height], [length, 0.0]])
