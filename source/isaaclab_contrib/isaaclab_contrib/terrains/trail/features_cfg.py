# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

# Copyright (c) 2024-2026 Robotics and AI Institute LLC dba RAI Institute. All rights reserved.

"""Configurations of the features repeated along a trail."""

from dataclasses import MISSING

from isaaclab.utils import configclass

from .trail_terrains_cfg import BROWN, GREEN, Range, TrailColorCfg, TrailFeatureCfg, Value


@configclass
class TrailWavesCfg(TrailFeatureCfg):
    """Pump-track waves raising the trail surface, one cosine period per feature."""

    function: str = "{DIR}.features:waves"
    height: Value = MISSING
    """Wave height [m]."""
    resolution: int = 14


@configclass
class TrailJumpsCfg(TrailFeatureCfg):
    """Jumps raising the trail surface: a ramp up, a plateau, and a ramp down."""

    function: str = "{DIR}.features:jumps"
    height: Value = MISSING
    """Jump height [m]."""
    plateau: Value = MISSING
    """Fraction of the jump length taken by the plateau."""
    gap: bool = True
    """Whether the plateau dips into a gap between the two ramps."""
    sharpness: int | Range = (4, 10)
    """Exponent of the gap profile; larger values give steeper gap walls."""
    resolution: int = 50


@configclass
class TrailStonesCfg(TrailFeatureCfg):
    """Rows of stones across the trail."""

    function: str = "{DIR}.features:stones"
    height: Value = MISSING
    """Stone height [m]."""
    sharpness: int | Range = (1, 5)
    """Exponent of the stone profile; 1 is sinusoidal, larger values approach a box."""
    color: TrailColorCfg = TrailColorCfg(hsv=BROWN.hsv, uniform=True)


@configclass
class TrailRootsCfg(TrailFeatureCfg):
    """Roots crossing the trail and its walls, meandering in x and z."""

    function: str = "{DIR}.features:roots"
    height: Value = MISSING
    """Root height [m]."""
    amplitude_x: Value = MISSING
    """Meander along the trail [m]."""
    amplitude_z: Value = MISSING
    """Meander in height [m]."""
    period: Value = MISSING
    """Meander period relative to the root length."""
    sharpness: int | Range = (1, 4)
    """Exponent of the root profile; 1 is sinusoidal, larger values approach a box."""
    color: TrailColorCfg = TrailColorCfg(hsv=BROWN.hsv, uniform=True)


@configclass
class TrailRampsCfg(TrailFeatureCfg):
    """Ramps dropping along the trail, optionally raised on a box."""

    function: str = "{DIR}.features:ramps"
    height: Value = MISSING
    """Ramp height [m]."""
    relative_width: Value = (0.7, 0.9)
    """Ramp width relative to the trail width."""
    elevation: Value = (0.0, 0.1)
    """Height of the box below the ramp [m]."""


@configclass
class TrailParallelRampsCfg(TrailFeatureCfg):
    """Ramps of different heights side by side across the trail."""

    function: str = "{DIR}.features:parallel_ramps"
    height: Value = MISSING
    """Height of the tallest ramp [m]."""
    relative_height: Value = (0.5, 1.0)
    """Height of the other ramps relative to the tallest one."""
    count: int | Range = (2, 3)
    """Number of ramps."""
    elevation: Value = (0.0, 0.1)
    """Height of the box below each ramp [m]."""


@configclass
class TrailSineCurvesCfg(TrailFeatureCfg):
    """S-bends of the trail in the horizontal plane, of random direction."""

    function: str = "{DIR}.features:sine_curves"
    amplitude: Value = MISSING
    """Lateral amplitude [m]."""
    count: int | Range = 1
    """Number of periods per feature."""
    resolution: int = 20


@configclass
class TrailDropsCfg(TrailFeatureCfg):
    """Height changes of the trail along a half cosine; negative amplitudes form pits when repeated."""

    function: str = "{DIR}.features:drops"
    amplitude: Value = MISSING
    """Height change [m]."""
    count: int | Range = 1
    """Number of half periods per feature."""


@configclass
class TrailWingsCfg(TrailFeatureCfg):
    """Wing-shaped turns: three circular arcs joined by straights, of random direction.

    The feature may end up shorter than :attr:`length` so that it stays within :attr:`max_wing_length`.
    """

    function: str = "{DIR}.features:wings"
    radius: Value = MISSING
    """Radius of the arcs, beyond the trail half-width and walls [m]."""
    angle: Value = MISSING
    """Turn angle as a fraction of 90 degrees, in [0, 1]."""
    slope: Value = MISSING
    """Height gained per meter along the feature."""
    max_wing_length: Value = 10.0
    """Largest lateral excursion from the trail center [m]."""


@configclass
class TrailSkinnyCfg(TrailFeatureCfg):
    """Narrow beams zig-zagging along the trail, optionally over a valley."""

    function: str = "{DIR}.features:skinny"
    beam_width: Value = MISSING
    """Beam width [m]."""
    beam_thickness: Value = MISSING
    """Beam thickness [m]."""
    amplitude_y: Value = MISSING
    """Lateral excursion of the zig-zag [m]."""
    amplitude_z: Value = MISSING
    """Height of the zig-zag turns [m]."""
    knot: Value = MISSING
    """Position of the first turn as a fraction of the length, in [0, 0.5]."""
    depth: Value = 0.0
    """Depth of the valley below the beam [m]."""
    flat_fraction: Value = (0.0, 0.4)
    """Flat fraction of the valley floor; 0 is a cosine valley, 1 has vertical walls."""
    lift: float = 0.0
    """Height of the beam above the ground, relative to its thickness."""


@configclass
class TrailLoopsCfg(TrailFeatureCfg):
    """Vertical 360-degree loops."""

    function: str = "{DIR}.features:loops"
    loop_width: Value = MISSING
    """Width of the loop track [m]."""
    thickness: float = 0.2
    """Thickness of the loop track [m]."""
    color: TrailColorCfg = TrailColorCfg(hsv=BROWN.hsv, uniform=True)


@configclass
class TrailStairsCfg(TrailFeatureCfg):
    """Stair cases climbing along the trail."""

    function: str = "{DIR}.features:stairs"
    height: Value = MISSING
    """Height climbed per feature [m]."""
    step_width: Value = MISSING
    """Step depth along the trail [m]."""


@configclass
class TrailSlalomCfg(TrailFeatureCfg):
    """Upright poles alternating around the trail center, labeled as floor."""

    function: str = "{DIR}.features:slalom"
    radius: Value = MISSING
    """Pole radius [m]."""
    height: Value = MISSING
    """Pole height [m]."""
    offset: Value = MISSING
    """Lateral pole offset relative to the half-width of the trail and its walls."""
    edges: int | Range = (4, 8)
    """Number of pole edges."""
    noise: float = 0.2
    """Vertex noise relative to the pole radius and height."""
    color: TrailColorCfg = TrailColorCfg(hsv=GREEN.hsv, uniform=True)
