# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

# Copyright (c) 2024-2026 Robotics and AI Institute LLC dba RAI Institute. All rights reserved.

"""Procedural mountain-bike trail terrains."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

import numpy as np
import trimesh
from matplotlib.colors import hsv_to_rgb
from scipy.ndimage import gaussian_filter

from .decorations import decorate
from .trail_terrains_cfg import Curriculum

if TYPE_CHECKING:
    from pxr import Usd

    from .trail_terrains_cfg import TrailColorCfg, TrailMaterialCfg, TrailTerrainCfg, TrailWallsCfg, Value

_EPS = 0.01
"""Smallest resolved distance [m]."""

_COLOR_WAVELENGTH = 4.0
"""Typical wavelength of the color variation across a terrain [m]."""


class Sampler:
    """Draws the parameter values of one terrain at its difficulty."""

    def __init__(self, rng: np.random.Generator, difficulty: float):
        self.rng = rng
        self.difficulty = difficulty

    def __call__(self, value: Value, size: int | None = None):
        """Draw a real value, or ``size`` values as an array."""
        value = self._at_difficulty(value)
        if not isinstance(value, (tuple, list)):
            return value if size is None else np.full(size, value, dtype=float)
        low, high = value
        return low + (high - low) * self.rng.random(size)

    def integer(self, value: Value) -> int:
        """Draw a whole number, such as a count, uniformly from the integers of a range."""
        value = self._at_difficulty(value)
        if not isinstance(value, (tuple, list)):
            return round(value)
        return int(self.rng.integers(round(value[0]), round(value[1]), endpoint=True))

    def _at_difficulty(self, value: Value) -> float | tuple:
        return _lerp(value.easy, value.hard, self.difficulty) if isinstance(value, Curriculum) else value

    def sign(self) -> float:
        return self.rng.choice((-1.0, 1.0))

    def choice(self, weights: dict[str, float]) -> str:
        """Draw a key with probability proportional to its weight."""
        p = np.fromiter(weights.values(), float)
        return list(weights)[self.rng.choice(len(p), p=p / p.sum())]


def trail_terrain(difficulty: float, cfg: TrailTerrainCfg) -> tuple[list[trimesh.Trimesh], np.ndarray]:
    """Generate a trail terrain.

    The trail is built along +x from x = 0 to its length, centered on y = 0: its cross-section is swept along a
    path through the features, between the start and goal platforms. The floor beside it is stretched to the
    terrain border, then the roll and deformation terms are applied, the terrain is stood on the ground, and the
    decorations are placed.

    Args:
        difficulty: Difficulty in [0, 1] at which :class:`Curriculum` parameters are drawn.
        cfg: The terrain configuration.

    Returns:
        The terrain mesh, with semantic vertex colors, and the spawn origin [m], shape (3,).
    """
    seed = cfg.seed if cfg.seed is not None else np.random.randint(2**31)
    sample = Sampler(np.random.default_rng([seed, int(np.float64(difficulty).view(np.uint64))]), difficulty)
    field = _color_field(sample)
    width = sample(cfg.width)
    wall_width = _upper(cfg.walls.width)
    length = cfg.size[0] - 2.0 * (cfg.platform_length + cfg.border_width)
    if length <= 0.0:
        raise ValueError(
            f"Trail terrain size {cfg.size[0]} m leaves no room for the trail: it must exceed twice the sum of"
            f" platform_length ({cfg.platform_length} m) and border_width ({cfg.border_width} m)."
        )
    half_width = 0.5 * cfg.size[1] - cfg.border_width

    path, features = _layout(cfg, sample, field, length, width, wall_width)
    platform = [cfg.platform_length, 0.0, 0.0, 0.0]
    path = _resample(np.vstack([path[0] - platform, path, path[-1] + platform]), cfg.path_resolution)
    x, bump, path = path[:, 0], path[:, 3], path[:, :3]

    on_trail = path.copy()
    on_trail[:, 0] = np.clip(x, 0.0, length)
    # Blend from the trail to level, wide platforms over their first meter.
    on_platform = 1.0 - np.clip(1.0 + np.minimum(x, length - x), 0.0, 1.0)
    roll = np.zeros(len(path))
    for term in filter(None, cfg.roll.values()):
        roll += term.function(term, on_trail, sample)
    roll *= 1.0 - on_platform

    profile, grass, borders, surface = _cross_section(width, -cfg.ground_height, cfg.walls, cfg.colors.verge, sample)
    profiles = np.repeat(profile[None], len(path), axis=0)
    profiles[:, :surface, 1] -= bump[:, None]
    widening = 0.5 * max(cfg.platform_width - width, 0.0) * on_platform[:, None]
    profiles[:, :surface, 0] *= 1.0 + 2.0 * widening / width
    profiles[:, surface:, 0] += np.sign(profile[surface:, 0]) * widening
    trail = sweep(profiles, path, roll, cap=False)
    slices = np.arange(len(path))[:, None] * len(profile)
    trail.vertices[(slices + borders[:2]).ravel(), 1] -= cfg.size[1]
    trail.vertices[(slices + borders[2:]).ravel(), 1] += cfg.size[1]

    # Fade each slice's region into the floor across the walls and the verge beyond them.
    start, goal = (x > length, x < 0.0) if cfg.downhill else (x < 0.0, x > length)
    values = field(trail.vertices)
    regions = [_paint(color, values, sample) for color in (cfg.colors.trail, cfg.colors.start, cfg.colors.goal)]
    region = np.choose(np.select([start, goal], [1, 2], 0).repeat(len(profile))[:, None], regions)
    floor = _paint(cfg.colors.floor, values, sample)
    grass = np.tile(grass if cfg.colors.verge > 0.0 else grass >= 0.5, len(path))[:, None]
    trail.visual.vertex_colors = (region + grass * (floor - region.astype(float))).astype(np.uint8)

    for mesh, anchor in features:
        pivot = [anchor, np.interp(anchor, x, path[:, 1]), np.interp(anchor, x, path[:, 2])]
        mesh.apply_transform(trimesh.transformations.rotation_matrix(-np.interp(anchor, x, roll), [1, 0, 0], pivot))

    terrain = trimesh.util.concatenate([trail, *(mesh for mesh, _ in features)])
    spawns = [-0.5 * cfg.platform_length + cfg.spawn_offset, length + 0.5 * cfg.platform_length - cfg.spawn_offset]
    spawns = np.column_stack([spawns, np.interp(spawns, x, path[:, 1]), np.interp(spawns, x, path[:, 2])])
    points = np.vstack([terrain.vertices, path, spawns])
    for term in filter(None, cfg.deformations.values()):
        points += term.function(term, points, sample)
    terrain.vertices = points[: len(terrain.vertices)]
    path, spawns = points[len(terrain.vertices) : -2], points[-2:]
    # Keep the deformed terrain within its tile, and its ends on the tile's, so that without a border it meets the
    # neighboring terrains.
    end = cfg.platform_length + cfg.border_width
    terrain.vertices[:, 0] = np.clip(terrain.vertices[:, 0], -end, length + end)
    terrain.vertices[slices[0, 0] + np.arange(len(profile)), 0] = -end
    terrain.vertices[slices[-1, 0] + np.arange(len(profile)), 0] = length + end
    terrain.vertices[:, 1] = np.clip(terrain.vertices[:, 1], -half_width, half_width)
    # Stand the trail on the ground as a solid block, closing its ends, and fill the border with ground.
    terrain.vertices[(slices + borders[1:3]).ravel(), 2] = cfg.ground_height
    caps = []
    for ring, flip in ((0, True), (slices[-1, 0], False)):
        vertices = terrain.vertices[ring + np.arange(len(profile))]
        faces = _triangulate(vertices[:, 1:])
        caps.append(trimesh.Trimesh(vertices, faces[:, ::-1] if flip else faces, process=False))
        caps[-1].visual.vertex_colors = _paint(cfg.colors.floor, field(vertices), sample)
    ground = _ground(cfg, length)
    ground.visual.vertex_colors = _paint(cfg.colors.floor, field(ground.vertices), sample)
    terrain = trimesh.util.concatenate([terrain, *caps, ground])

    if cfg.decorations is not None and sample.rng.random() < cfg.decorations.probability:
        trail_path = path[(x >= 0.0) & (x <= length)]
        bounds = np.array([[0.0, -half_width], [length, half_width]])
        decorations = decorate(cfg.decorations, sample, terrain, trail_path, wall_width + 0.5 * width, bounds)
        if cfg.decorations.color is not None:
            for decoration in decorations:
                decoration.visual.vertex_colors = _paint(cfg.decorations.color, field(decoration.vertices), sample)
        terrain = trimesh.util.concatenate([terrain, *decorations])

    origin = spawns[0]
    if cfg.downhill:
        turn = trimesh.transformations.rotation_matrix(np.pi, [0, 0, 1], [0.5 * length, 0.0, 0.0])
        terrain.apply_transform(turn)
        origin = trimesh.transform_points(spawns[1:], turn)[0]
    offset = np.array([cfg.border_width + cfg.platform_length, 0.5 * cfg.size[1], 0.0])
    terrain.apply_translation(offset)
    return [terrain], origin + offset


def sweep(profile: np.ndarray, path: np.ndarray, angles: np.ndarray | None = None, cap: bool = True) -> trimesh.Trimesh:
    """Sweep a polygon along a path, with the frames of :func:`trimesh.creation.sweep_polygon`.

    Args:
        profile: Polygon vertices [m], shape (P, 2), or one polygon per path point, shape (N, P, 2).
        path: Path points [m], shape (N, 3).
        angles: Roll of each cross-section about the path [rad], shape (N,). Defaults to no roll.
        cap: Whether to close both ends.

    Returns:
        The swept mesh. Vertex ``i * P + k`` is polygon vertex ``k`` at path point ``i``.
    """
    profiles = np.broadcast_to(profile, (len(path), *np.shape(profile)[-2:]))
    count = profiles.shape[1]
    direction = trimesh.util.unitize(np.diff(path, axis=0))
    normal = np.vstack([direction[:1], trimesh.util.unitize(direction[1:] + direction[:-1]), direction[-1:]])
    theta, phi = trimesh.util.vector_to_spherical(normal).T
    roll = np.zeros(len(path)) if angles is None else angles
    ct, st, cp, sp, cr, sr = np.cos(theta), np.sin(theta), np.cos(phi), np.sin(phi), np.cos(roll), np.sin(roll)
    u = np.stack([st * cr - sr * cp * ct, -cr * ct - sr * st * cp, sp * sr], axis=1)
    v = np.stack([sr * st + cr * cp * ct, st * cp * cr - sr * ct, -sp * cr], axis=1)
    vertices = path[:, None] + profiles[..., :1] * u[:, None] + profiles[..., 1:] * v[:, None]

    a = np.arange(count)
    b = np.roll(a, -1)
    if _signed_area(profiles[0]) < 0.0:
        a, b = b, a
    quads = np.stack([a, b, a + count, b + count, a + count, b], axis=1).reshape(-1, 3)
    faces = [(quads + offset).reshape(-1, 3) for offset in count * np.arange(len(path) - 1)]
    if cap:
        triangles = _triangulate(profiles[0])
        faces += [triangles[:, ::-1], triangles + count * (len(path) - 1)]
    return trimesh.Trimesh(vertices.reshape(-1, 3), np.vstack(faces), process=False)


def _layout(
    cfg: TrailTerrainCfg, sample: Sampler, field: Callable, length: float, width: float, wall_width: float
) -> tuple[np.ndarray, list[tuple[trimesh.Trimesh, float]]]:
    """Lay features along the trail, drawing each by its proportion.

    Returns:
        The trail path from x = 0 to ``length`` with the surface bump at each point [m], shape (N, 4), and each
        feature mesh with the x coordinate of its center [m].
    """
    knots, meshes = [np.zeros((1, 4))], []
    features = {name: feature for name, feature in cfg.features.items() if feature is not None}
    x = margin = sample(cfg.platform_spacing)
    y = z = 0.0
    while features:
        feature = features[sample.choice({name: feature.proportion for name, feature in features.items()})]
        feature_length = sample(feature.length)
        if x + feature_length + margin > length:
            break
        segment = feature.function(feature, sample, feature_length, width, wall_width)
        offset = np.array([x, y, z])
        if segment.path is not None:
            local = segment.path
            if np.any(np.diff(local[:, 0]) < 0.0):
                raise ValueError(f"{type(feature).__name__} drew a path that turns back along the trail.")
        else:
            extent = segment.mesh.bounds[:, 0] if segment.mesh is not None else [0.0, feature_length]
            local = np.array([[extent[0], 0.0, 0.0], [extent[1], 0.0, 0.0]])
        if segment.mesh is not None:
            segment.mesh.apply_translation(offset)
            segment.mesh.visual.vertex_colors = _paint(feature.color, field(segment.mesh.vertices), sample)
            meshes.append((segment.mesh, x + 0.5 * feature_length))
        bump = segment.bump if segment.bump is not None else np.zeros(len(local))
        points = np.column_stack([local + offset, bump])
        previous = np.concatenate([[knots[-1][-1, 0]], points[:-1, 0]])
        knots.append(points[(points[:, 0] - previous >= _EPS) & (points[:, 0] <= length - _EPS)])
        x += feature_length + max(sample(feature.spacing), _EPS)
        y, z = y + local[-1, 1], z + local[-1, 2] - local[0, 2]
    return np.vstack([*knots, [length, y, z, 0.0]]), meshes


def _ground(cfg: TrailTerrainCfg, length: float) -> trimesh.Trimesh:
    """The ground under the whole terrain, borders included, level with that of neighboring terrains."""
    (x0, x1), y = np.array([-1.0, 1.0]) * (cfg.platform_length + cfg.border_width) + [0.0, length], 0.5 * cfg.size[1]
    z = cfg.ground_height
    corners = [[x0, -y, z], [x1, -y, z], [x1, y, z], [x0, y, z]]
    return trimesh.Trimesh(corners, [[0, 1, 2], [0, 2, 3]], process=False)


def _resample(path: np.ndarray, resolution: float) -> np.ndarray:
    """Subdivide the path so that consecutive points are at most ``resolution`` apart in the horizontal plane."""
    delta = np.diff(path, axis=0)
    counts = np.maximum(np.ceil(np.linalg.norm(delta[:, :2], axis=1) / resolution).astype(int), 1)
    segment = np.repeat(np.arange(len(delta)), counts)
    t = (np.arange(counts.sum()) - np.repeat(np.cumsum(counts) - counts, counts)) / counts[segment]
    return np.vstack([path[segment] + t[:, None] * delta[segment], path[-1:]])


def _cross_section(
    width: float, depth: float, walls: TrailWallsCfg, verge: float, sample: Sampler
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Build the trail cross-section, with heights negative.

    Returns:
        The polygon [m], shape (P, 2), the floor weight of its vertices, the indices of its left and right border
        vertices, and the number of vertices on the trail surface, which come first. The floor weight is 0 on the
        trail, rises to 0.5 up smooth upward walls, is 0.5 on other walls, and is 1 from ``verge`` beyond the walls.
    """
    direction = sample.choice(walls.directions)
    if direction == "up_down":
        signs = (side := sample.sign(), -side)
    else:
        signs = (1.0, 1.0) if direction == "up" else (-1.0, -1.0)
    (left_y, left_z, left_smooth), (right_y, right_z, right_smooth) = _wall(walls, sample), _wall(walls, sample)
    left_y, left_z = left_y[1:], signs[0] * left_z[1:]
    right_y, right_z = right_y[1:], signs[1] * right_z[1:]

    surface = np.linspace(0.0, width, walls.floor_resolution)
    left_verge, right_verge = width + left_y[-1] + verge + _EPS, -right_y[-1] - verge - _EPS
    left_border, right_border = left_verge + _EPS, right_verge - _EPS
    y = np.concatenate(
        [
            surface,
            width + left_y,
            [left_verge, left_border, left_border, right_border, right_border, right_verge],
            -right_y[::-1],
        ]
    )
    z = np.concatenate(
        [
            0.0 * surface,
            -left_z,
            [-left_z[-1], -left_z[-1], depth, depth, -right_z[-1], -right_z[-1]],
            -right_z[::-1],
        ]
    )

    left = 0.5 * left_y / left_y[-1] if signs[0] > 0.0 and left_smooth else np.full(len(left_y), 0.5)
    right = 0.5 * right_y / right_y[-1] if signs[1] > 0.0 and right_smooth else np.full(len(right_y), 0.5)
    grass = np.concatenate([0.0 * surface, left, np.ones(6), right[::-1]])
    return np.column_stack([y - 0.5 * width, z]), grass, len(surface) + len(left_y) + 1 + np.arange(4), len(surface)


def _wall(walls: TrailWallsCfg, sample: Sampler) -> tuple[np.ndarray, np.ndarray, bool]:
    """Draw a wall profile rising from the trail edge: lateral and vertical coordinates [m], and its smoothness."""
    shape = sample.choice(walls.shapes)
    wall_width, wall_height = sample(walls.width), sample(walls.height)
    s = np.linspace(0.0, 1.0, sample.integer(walls.resolution))
    if shape == "none":
        return np.array([0.0, 0.1]), np.zeros(2), True
    if shape == "circular":
        return wall_width * np.sin(0.5 * np.pi * s), wall_height * (1.0 - np.cos(0.5 * np.pi * s)), True
    if shape == "rough":
        rise = np.zeros(1)
        while rise[-1] == 0.0:
            rise = s + sample.rng.normal(0.0, 0.2, len(s))
            for _ in s:
                rise = gaussian_filter(rise, sigma=0.5)
            rise -= rise[0]
        return wall_width * s, wall_height * rise / rise[-1], False
    rise = {"linear": s, "half_cosine": 1.0 - np.cos(0.5 * np.pi * s), "cosine": 0.5 * (1.0 - np.cos(np.pi * s))}
    return wall_width * s, wall_height * rise[shape], True


def spawn_trail_material(prim_path: str, cfg: TrailMaterialCfg, **kwargs) -> Usd.Prim:
    """Create a preview surface whose diffuse color reads the mesh's ``displayColor``, its vertex colors."""
    from pxr import Sdf, UsdShade

    from isaaclab.sim import spawn_preview_surface

    prim = spawn_preview_surface(prim_path, cfg)
    reader = UsdShade.Shader.Define(prim.GetStage(), f"{prim_path}/DisplayColor")
    reader.CreateIdAttr("UsdPrimvarReader_float3")
    reader.CreateInput("varname", Sdf.ValueTypeNames.String).Set("displayColor")
    shader = UsdShade.Shader(prim.GetStage().GetPrimAtPath(f"{prim_path}/Shader"))
    color = shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f)
    color.ConnectToSource(reader.CreateOutput("result", Sdf.ValueTypeNames.Float3))
    return prim


def _color_field(sample: Sampler) -> Callable[[np.ndarray], np.ndarray]:
    """Draw a smooth random field over a terrain, from points [m], shape (N, 3), to values in [0, 1], shape (N, 3)."""
    waves = sample.rng.normal(size=(3, 4, 2)) * 2.0 * np.pi / _COLOR_WAVELENGTH
    phases = sample.rng.uniform(0.0, 2.0 * np.pi, (3, 4))
    return lambda points: np.clip(
        0.5 + 0.25 * np.sin(np.einsum("np,cwp->ncw", points[:, :2], waves) + phases).sum(axis=2), 0.0, 1.0
    )


def _paint(color: TrailColorCfg, values: np.ndarray, sample: Sampler) -> np.ndarray:
    """RGB vertex colors of a region, shape (N, 3), placing field values, shape (N, 3), across its HSV ranges."""
    if color.uniform:
        values = np.broadcast_to(sample.rng.random(3), values.shape)
    low, high = np.array([np.broadcast_to(channel, 2) for channel in color.hsv], dtype=float).T
    return (hsv_to_rgb(low + (high - low) * values) * 255.0).astype(np.uint8)


def _lerp(easy: float | tuple, hard: float | tuple, t: float) -> float | tuple:
    if isinstance(easy, (tuple, list)) or isinstance(hard, (tuple, list)):
        return tuple(float(e + (h - e) * t) for e, h in zip(np.broadcast_to(easy, 2), np.broadcast_to(hard, 2)))
    return easy + (hard - easy) * t


def _upper(value: Value) -> float:
    """Largest value a parameter can take."""
    if isinstance(value, Curriculum):
        return max(_upper(value.easy), _upper(value.hard))
    return max(value) if isinstance(value, (tuple, list)) else value


def _triangulate(polygon: np.ndarray) -> np.ndarray:
    """Triangulate a simple polygon into counter-clockwise triangles by ear clipping, shape (P - 2, 3)."""
    ring = np.arange(len(polygon)) if _signed_area(polygon) > 0.0 else np.arange(len(polygon))[::-1]
    if np.all(_cross(*(polygon[np.roll(ring, k)] for k in (1, 0, -1))) > -1e-12):
        return np.stack([np.full(len(ring) - 2, ring[0]), ring[1:-1], ring[2:]], 1)
    triangles = []
    while len(ring) > 3:
        corners = np.stack([np.roll(ring, 1), ring, np.roll(ring, -1)], 1)
        a, b, c = polygon[corners[:, :, None]].transpose(1, 0, 2, 3)
        p = polygon[ring]
        inside = np.minimum(np.minimum(_cross(a, b, p), _cross(b, c, p)), _cross(c, a, p)) > -1e-12
        inside &= ~(corners[:, :, None] == ring).any(1)
        ears = np.flatnonzero((_cross(a, b, c)[:, 0] > 1e-12) & ~inside.any(1))
        i = ears[0] if len(ears) else 0
        triangles.append(corners[i])
        ring = np.delete(ring, i)
    return np.array([*triangles, ring])


def _cross(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    return (b[..., 0] - a[..., 0]) * (c[..., 1] - a[..., 1]) - (b[..., 1] - a[..., 1]) * (c[..., 0] - a[..., 0])


def _signed_area(polygon: np.ndarray) -> float:
    x, y = polygon.T
    return 0.5 * float(x @ np.roll(y, -1) - np.roll(x, -1) @ y)
