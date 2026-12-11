# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

# Copyright (c) 2024-2026 Robotics and AI Institute LLC dba RAI Institute. All rights reserved.

from __future__ import annotations

from collections.abc import Callable
from dataclasses import MISSING

from isaaclab.sim import PreviewSurfaceCfg
from isaaclab.terrains import SubTerrainBaseCfg
from isaaclab.utils import configclass
from isaaclab.utils.assets import ISAACLAB_NUCLEUS_DIR

Range = tuple[float, float]
"""Interval ``(low, high)`` sampled uniformly; integer bounds sample integers, both inclusive."""


@configclass
class Curriculum:
    """Parameter interpolated linearly from :attr:`easy` at difficulty 0 to :attr:`hard` at difficulty 1.

    Either end may be a value or a :data:`Range`; the interpolated range is sampled uniformly.
    """

    easy: float | Range = MISSING
    hard: float | Range = MISSING


Value = float | Range | Curriculum
"""A trail parameter: a constant, a uniformly sampled :data:`Range`, or a :class:`Curriculum`."""


@configclass
class TrailColorCfg:
    """Color of a semantic region in HSV space, with each channel in [0, 1].

    Each range is spanned by a field that varies smoothly over a few meters, shared by all regions of a terrain.
    """

    hsv: tuple[float | Range, float | Range, float | Range] = MISSING

    uniform: bool = False
    """Whether to draw one color for the whole region rather than vary it across the region."""


BROWN = TrailColorCfg(hsv=((0.05, 0.1), (0.4, 0.7), (0.1, 0.2)))
GREEN = TrailColorCfg(hsv=((0.25, 0.3), (0.6, 0.75), (0.07, 0.13)))
GRAVEL = TrailColorCfg(hsv=(0.09, 0.4, 0.22))


@configclass
class TrailColorsCfg:
    """Vertex colors that label the semantic regions of a trail.

    The defaults are for display: the start shares the trail's brown, and the goal is gravel. To decode regions
    from the mesh, for example with a color-sensitive ray caster, give each region a distinct uniform color, including
    :attr:`TrailFeatureCfg.color` and :attr:`TrailDecorationsCfg.color`, and set :attr:`verge` to zero.
    """

    trail: TrailColorCfg = BROWN
    floor: TrailColorCfg = GREEN
    start: TrailColorCfg = BROWN
    goal: TrailColorCfg = GRAVEL

    verge: float = 0.5
    """Width beyond the walls across which the trail fades into the floor [m]. Zero colors each region distinctly."""


@configclass
class TrailMaterialCfg(PreviewSurfaceCfg):
    """Matte material that renders the vertex colors of trails, for
    :attr:`~isaaclab.terrains.TerrainImporterCfg.visual_material`."""

    func: Callable | str = "{DIR}.trail_terrains:spawn_trail_material"

    roughness: float = 1.0


@configclass
class TrailFeatureCfg:
    """Base configuration of the features repeated along a trail.

    :attr:`function` builds one feature as ``function(cfg, sample, length, width, wall_width)`` and returns a
    :class:`~isaaclab_contrib.terrains.trail.features.TrailSegment`. ``sample`` draws parameter values, ``length``
    is the drawn :attr:`length`, ``width`` the trail width, and ``wall_width`` the largest wall width.
    """

    function: Callable | str = MISSING

    length: Value = 1.0
    """Length of each feature along the trail [m]."""

    spacing: Value = 0.0
    """Gap after each feature [m]."""

    proportion: float = 1.0
    """Weight of the feature when drawing each feature of a trail from several."""

    resolution: int = 8
    """Number of vertices along curved feature outlines."""

    color: TrailColorCfg = BROWN


@configclass
class TrailWallsCfg:
    """Walls joining the trail to the surrounding floor, sampled independently for each side."""

    shapes: dict[str, float] = {
        "none": 0.2,
        "linear": 0.5,
        "half_cosine": 1.0,
        "cosine": 1.5,
        "circular": 0.0,
        "rough": 0.5,
    }
    """Sampling weights of the wall shapes. Rough walls are labeled as floor."""

    directions: dict[str, float] = {"up": 1.0, "down": 0.1, "up_down": 0.1}
    """Sampling weights of the wall directions: both up, both down, or one each."""

    width: Value = (0.2, 0.7)
    """Lateral extent of each wall [m]."""

    height: Value = (0.1, 0.4)
    """Height of each wall above or below the trail [m]."""

    resolution: int | Range = 8
    """Number of vertices along each wall."""

    floor_resolution: int = 8
    """Number of vertices across the trail surface."""


@configclass
class TrailConstantRollCfg:
    """Roll of the whole trail by one angle of random sign."""

    function: Callable | str = "{DIR}.deformations:constant_roll"
    angle: Value = Curriculum(0.0, (0.0, 0.1))
    """Roll angle [rad]."""


@configclass
class TrailSineRollCfg:
    """Roll varying sinusoidally along the trail."""

    function: Callable | str = "{DIR}.deformations:sine_roll"
    amplitude: Value = MISSING
    """Roll amplitude [rad]."""
    period: Value = MISSING
    """Period along the trail [m]."""


@configclass
class TrailSineDeformationCfg:
    """Sum of sinusoids along x displacing one axis, with random phases."""

    function: Callable | str = "{DIR}.deformations:sine"
    axis: int = MISSING
    """Displaced axis: 0 (x), 1 (y), or 2 (z)."""
    amplitude: Value = MISSING
    """Amplitude [m]."""
    period: Value = MISSING
    """Period along x [m]."""
    count: int | Range = 1
    """Number of summed sinusoids."""


@configclass
class TrailRippleDeformationCfg:
    """Lateral height waves whose amplitude varies sinusoidally along x."""

    function: Callable | str = "{DIR}.deformations:ripple"
    amplitude: Value = MISSING
    """Height amplitude [m]."""
    period_x: Value = MISSING
    """Period of the amplitude along x [m]."""
    period_y: Value = MISSING
    """Period of the waves along y [m]."""
    count: int | Range = 1
    """Number of summed waves."""


@configclass
class TrailSlopeDeformationCfg:
    """Linear incline along x."""

    function: Callable | str = "{DIR}.deformations:slope"
    slope: Value = MISSING
    """Height gained per meter along x."""


@configclass
class TrailNoiseDeformationCfg:
    """Uniform height noise per vertex."""

    function: Callable | str = "{DIR}.deformations:noise"
    amplitude: Value = MISSING
    """Noise bound [m]."""
    count: int | Range = 1
    """Number of summed noise layers."""


@configclass
class TrailDecorationsCfg:
    """Trees, roots, and rocks placed beside the trail."""

    asset_dir: str = f"{ISAACLAB_NUCLEUS_DIR}/Contrib/Trails"
    """Directory holding ``decorations.glb`` and ``decorations_detailed.glb``.

    Each file holds one mesh per decoration, named ``<category>/<name>``.
    """

    detailed: bool = False
    """Whether to load the detailed decoration meshes, for rendering, instead of the simplified ones."""

    palettes: list[dict[str, float]] = [
        {"evergreen": 0.9, "roots": 0.05, "rocks": 0.05},
        {"summer": 0.9, "roots": 0.05, "rocks": 0.05},
        {"evergreen": 0.2, "winter": 0.7, "roots": 0.05, "rocks": 0.05},
        {"evergreen": 0.45, "summer": 0.45, "roots": 0.05, "rocks": 0.05},
        {"evergreen": 0.05, "rocks": 0.95},
    ]
    """Category weights of each palette; one palette is drawn per terrain."""

    palette_weights: list[float] = [4.0, 1.0, 1.0, 1.0, 1.0]
    """Sampling weights of :attr:`palettes`."""

    probability: float = 1.0
    """Probability that a terrain is decorated."""

    spacing: Value = (1.5, 5.0)
    """Minimum distance between decorations, drawn per terrain [m]."""

    clearance: Value = (-0.1, 0.2)
    """Distance kept between the outer edge of the walls and the decorations [m]."""

    layers: int = 1
    """Number of decoration rows on each side of the trail."""

    overhang_clearance: float = 2.5
    """Height above the ground below which decorations do not overhang the trail [m]."""

    max_height: float | None = 2.0
    """Height above which decoration faces are dropped to save vertices [m]. None keeps them all."""

    convex: bool = False
    """Whether to replace each decoration by its convex hull."""

    color: TrailColorCfg | None = None
    """Color of the decorations, to label them as a region. None keeps their asset colors."""


@configclass
class TrailTerrainCfg(SubTerrainBaseCfg):
    """A mountain-bike trail between a start and a goal platform.

    Along x, the terrain holds a border, the start platform, the trail with its features, the goal platform,
    and another border. Spawning is on the start platform, :attr:`spawn_offset` from its center towards the trail.
    The mesh labels its semantic regions with :attr:`colors`.
    """

    function: Callable | str = "{DIR}.trail_terrains:trail_terrain"

    features: dict[str, TrailFeatureCfg | None] = {}
    """Features along the trail, such as waves or roots, each drawn by its proportion. Empty leaves the trail clear."""

    platform_spacing: Value = 0.5
    """Gap between the platforms and the nearest feature [m]."""

    width: Value = 1.0
    """Width of the trail surface [m]."""

    platform_length: float = 10.0
    """Length of the start and goal platforms [m]."""

    platform_width: float = 3.0
    """Width of the platform surfaces, narrowing to the trail over their first meter [m]."""

    border_width: float = 0.0
    """Margin around the terrain, filled by the ground [m]. Zero lets neighboring terrains meet edge to edge."""

    ground_height: float = -3.0
    """Height of the ground that the terrain stands on and that fills its border [m]. Keep it below the trail, and
    equal across terrains, so that terrains with a border meet on level ground."""

    path_resolution: float = 0.5
    """Maximum horizontal distance between consecutive cross-sections [m]."""

    spawn_offset: float = 2.5
    """Distance of the spawn point from the start platform center towards the trail [m]."""

    downhill: bool = True
    """Whether the start is at the far end of the trail, so that slopes are ridden downhill.

    Features are built riding from the near end, so a downhill trail rides them in reverse: stairs and wings descend.
    """

    walls: TrailWallsCfg = TrailWallsCfg()

    roll: dict[str, TrailConstantRollCfg | TrailSineRollCfg | None] = {"constant": TrailConstantRollCfg()}
    """Roll terms summed into the trail's roll about its heading. None disables a term."""

    deformations: dict[
        str,
        TrailSineDeformationCfg
        | TrailRippleDeformationCfg
        | TrailSlopeDeformationCfg
        | TrailNoiseDeformationCfg
        | None,
    ] = {
        "sway_x": TrailSineDeformationCfg(axis=0, amplitude=(0.0, 0.1), period=(6.0, 16.0), count=(1, 2)),
        "sway_y": TrailSineDeformationCfg(axis=1, amplitude=(0.1, 0.3), period=(8.0, 16.0), count=(1, 2)),
        "sway_z": TrailSineDeformationCfg(axis=2, amplitude=0.1, period=(6.0, 16.0), count=(1, 2)),
        "ripple": TrailRippleDeformationCfg(amplitude=(0.0, 0.1), period_x=(6.0, 30.0), period_y=(2.0, 6.0)),
        "slope": TrailSlopeDeformationCfg(slope=(0.0, 0.15)),
        "noise": TrailNoiseDeformationCfg(amplitude=(0.0, 0.02)),
    }
    """Displacements applied in order to the whole terrain. None disables a term."""

    decorations: TrailDecorationsCfg | None = None
    """Decorations beside the trail. None leaves the floor bare."""

    colors: TrailColorsCfg = TrailColorsCfg()

    seed: int | None = None
    """Seed of the terrain, set by the terrain generator. None draws it from NumPy's global random state."""
