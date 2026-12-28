# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import numpy as np
import pytest
import trimesh
from matplotlib.colors import hsv_to_rgb

from isaaclab.terrains import TerrainGenerator
from isaaclab.utils import replace

from isaaclab_contrib.terrains import (
    Curriculum,
    Sampler,
    TrailColorCfg,
    TrailColorsCfg,
    TrailConstantRollCfg,
    TrailDecorationsCfg,
    TrailParallelRampsCfg,
    TrailRootsCfg,
    TrailSlalomCfg,
    TrailStairsCfg,
    TrailTerrainCfg,
    TrailWingsCfg,
    sweep,
)
from isaaclab_contrib.terrains.config import TRAIL_TERRAINS_CFG

pytestmark = pytest.mark.unit

SIZE = (50.0, 40.0)
GOAL = (hsv_to_rgb(TrailColorsCfg().goal.hsv) * 255.0).astype(np.uint8)


@pytest.fixture
def decorations(tmp_path) -> TrailDecorationsCfg:
    """Decorations from a small library with one mesh per category."""
    scene = trimesh.Scene()
    for category in ("evergreen", "summer", "winter", "roots", "rocks"):
        mesh = trimesh.creation.cone(radius=0.5, height=3.0)
        mesh.visual.vertex_colors = (40, 120, 40, 255)
        scene.add_geometry(mesh, geom_name=f"{category}/mesh")
    scene.export(tmp_path / "decorations.glb")
    return TrailDecorationsCfg(asset_dir=str(tmp_path))


def _terrains(decorations: TrailDecorationsCfg) -> dict[str, TrailTerrainCfg]:
    """The trail presets, plus the features they do not use and a trail mixing features."""
    terrains = {
        name: replace(cfg, decorations=replace(cfg.decorations, asset_dir=decorations.asset_dir))
        for name, cfg in TRAIL_TERRAINS_CFG.sub_terrains.items()
    }
    terrains["stairs"] = TrailTerrainCfg(
        features={"stairs": TrailStairsCfg(length=(2.0, 3.0), height=Curriculum(0.0, 0.5), step_width=0.3)},
        decorations=decorations,
    )
    terrains["mixed"] = TrailTerrainCfg(
        features={
            "wings": TrailWingsCfg(length=10.0, radius=0.5, angle=0.8, slope=0.2, max_wing_length=6.0),
            "roots": TrailRootsCfg(
                length=0.2, spacing=1.0, height=0.05, amplitude_x=0.1, amplitude_z=0.0, period=1.0, proportion=3.0
            ),
            "slalom": TrailSlalomCfg(length=0.8, radius=0.3, height=1.0, offset=0.8),
        },
        decorations=decorations,
    )
    return terrains


def test_generation_is_reproducible_through_the_cache(decorations, tmp_path):
    """A seeded generator rebuilds, or loads from its cache, the same terrains and semantic colors."""
    cfg = replace(
        TRAIL_TERRAINS_CFG,
        sub_terrains=_terrains(decorations),
        seed=3,
        num_rows=2,
        num_cols=len(_terrains(decorations)),
        curriculum=True,
        use_cache=True,
        cache_dir=str(tmp_path / "cache"),
    )
    generated = TerrainGenerator(cfg)
    for other in (TerrainGenerator(cfg), TerrainGenerator(replace(cfg, use_cache=False))):
        np.testing.assert_allclose(other.terrain_mesh.vertices, generated.terrain_mesh.vertices, atol=1e-5)
        np.testing.assert_array_equal(
            other.terrain_mesh.visual.vertex_colors, generated.terrain_mesh.visual.vertex_colors
        )
        np.testing.assert_allclose(other.terrain_origins, generated.terrain_origins, atol=1e-5)
    reseeded = TerrainGenerator(replace(cfg, seed=4, use_cache=False))
    assert not np.allclose(reseeded.terrain_origins, generated.terrain_origins)


@pytest.mark.parametrize("downhill", [True, False])
@pytest.mark.parametrize("difficulty", [0.0, 1.0])
def test_trail_leads_from_spawn_to_goal(decorations, difficulty, downhill):
    """Each terrain fills its tile, spawns on the ground of the start platform, and leads along +x to the goal."""
    for name, cfg in _terrains(decorations).items():
        cfg = replace(cfg, size=SIZE, seed=0, downhill=downhill)
        (mesh,), origin = cfg.function(difficulty, cfg)

        # The block above the ground fills the tile inside its border, leaving an even gap to its neighbors.
        block = mesh.vertices[mesh.vertices[:, 2] > cfg.ground_height + 1e-6]
        inset = np.array([[1.0, 1.0], [-1.0, -1.0]]) * cfg.border_width + [[0.0, 0.0], SIZE]
        np.testing.assert_allclose([block.min(0)[:2], block.max(0)[:2]], inset, atol=1e-6, err_msg=name)
        ground = mesh.ray.intersects_location([origin + [0.0, 0.0, 50.0]], [[0.0, 0.0, -1.0]])[0][:, 2]
        assert np.min(np.abs(ground - origin[2])) < 0.1, name
        goal = mesh.vertices[np.all(mesh.visual.vertex_colors[:, :3] == GOAL, axis=1)]
        trail_length = SIZE[0] - 2.0 * (cfg.platform_length + cfg.border_width)
        assert len(goal) > 0 and np.all(goal[:, 0] > origin[0] + trail_length), name


def test_decorations_keep_clear_of_the_trail(decorations):
    """Decorations rest beside the trail, outside its walls, without overhanging it near the ground."""
    cfg = TrailTerrainCfg(size=SIZE, seed=0, width=1.0, downhill=False, roll={}, deformations={})
    (bare,), _ = cfg.function(0.5, replace(cfg, decorations=None))
    (decorated,), _ = cfg.function(0.5, replace(cfg, decorations=decorations))

    np.testing.assert_allclose(decorated.vertices[: len(bare.vertices)], bare.vertices)
    added = decorated.vertices[len(bare.vertices) :]
    assert len(added) > 0
    near_ground = added[added[:, 2] < decorations.overhang_clearance - 0.5]
    lateral = np.abs(near_ground[:, 1] - 0.5 * SIZE[1])
    min_clearance = 0.5 * cfg.width + max(cfg.walls.width) + decorations.clearance[0]
    assert np.all(lateral > min_clearance - 1e-3)


def test_platforms_are_level_and_wide_on_a_rolled_trail():
    """A narrow, rolled trail widens to level platforms over their first meter, so robots spawn on flat ground."""
    roll = {"constant": TrailConstantRollCfg(angle=0.3)}
    cfg = TrailTerrainCfg(size=SIZE, seed=0, width=0.5, downhill=False, roll=roll, deformations={})
    (mesh,), origin = cfg.function(0.5, cfg)
    trail_end = SIZE[0] - cfg.platform_length - cfg.border_width
    lateral = (-1.4, 0.0, 1.4)
    for x in (origin[0], trail_end + 1.5):
        rays = [[x, origin[1] + y, 50.0] for y in lateral]
        hits = mesh.ray.intersects_location(rays, [[0.0, 0.0, -1.0]] * len(rays), multiple_hits=False)[0]
        assert len(hits) == len(rays) and np.ptp(hits[:, 2]) < 1e-3


def test_decorations_stay_within_the_terrain(decorations):
    """Decorations fit inside the terrain rather than being flattened against its edges."""
    decorations = replace(decorations, layers=30, spacing=1.0, color=TrailColorCfg(hsv=(0.6, 1.0, 1.0)))
    cfg = TrailTerrainCfg(size=SIZE, seed=0, downhill=False, decorations=decorations)
    (bare,), _ = cfg.function(0.5, replace(cfg, decorations=None))
    (decorated,), _ = cfg.function(0.5, cfg)
    added = slice(len(bare.vertices), None)
    half_width = 0.5 * SIZE[1] - cfg.border_width
    assert np.all(np.abs(decorated.vertices[added, 1] - 0.5 * SIZE[1]) < half_width - 1e-3)
    np.testing.assert_array_equal(np.unique(decorated.visual.vertex_colors[added, :3], axis=0), [[0, 102, 255]])


def test_presets_all_appear_in_the_terrain_grid(monkeypatch):
    """The preset layout gives every trail preset its own column."""
    columns = {}
    monkeypatch.setattr(TerrainGenerator, "_get_terrain_mesh", lambda self, difficulty, cfg: (None, np.zeros(3)))
    monkeypatch.setattr(
        TerrainGenerator, "_add_sub_terrain", lambda self, mesh, origin, row, col, cfg: columns.setdefault(id(cfg), col)
    )
    generator = TerrainGenerator(replace(TRAIL_TERRAINS_CFG, seed=0))
    presets = {id(cfg) for cfg in generator.cfg.sub_terrains.values()}
    assert set(columns) == presets and len(set(columns.values())) == len(presets)


def test_terrain_too_short_for_a_trail_is_rejected():
    """A terrain no longer than its platforms and borders raises instead of building a trail without features."""
    cfg = TrailTerrainCfg(size=(20.0, 40.0))
    with pytest.raises(ValueError, match="platform_length"):
        cfg.function(0.5, cfg)


@pytest.mark.parametrize("winding", [1, -1])
def test_sweep_closes_the_profile(winding):
    """Sweeping a polygon of either winding along a straight path yields an outward-facing closed prism."""
    profile = np.array([[0.0, 0.0], [0.0, -0.1], [0.3, -0.1], [0.3, -0.2], [0.6, -0.2], [0.6, 0.0]])[::winding]
    path = np.stack([np.linspace(0.0, 2.0, 5), np.zeros(5), np.zeros(5)], axis=1)
    mesh = sweep(profile, path)
    assert mesh.is_watertight and mesh.is_winding_consistent
    assert mesh.volume == pytest.approx(0.09 * 2.0)


def test_sampler_draws_values_at_the_difficulty():
    """Constants pass through, ranges are sampled within their bounds, and curricula interpolate with difficulty."""
    sample = Sampler(np.random.default_rng(0), difficulty=0.25)
    assert sample(0.3) == 0.3
    assert sample(Curriculum(1.0, 3.0)) == pytest.approx(1.5)
    assert 1.5 <= sample(Curriculum((1.0, 2.0), (3.0, 4.0))) <= 2.5
    assert np.all(((values := sample((-0.5, -1.0), 100)) >= -1.0) & (values <= -0.5))
    unit = sample((0, 1), 100)
    assert not np.all(unit == np.round(unit))


def test_sampler_draws_whole_numbers_on_request():
    """Counts are drawn from the integers of a range, and a curriculum on a count rounds to a whole number."""
    sample = Sampler(np.random.default_rng(0), difficulty=0.3)
    assert {sample.integer((2, 3)) for _ in range(100)} == {2, 3}
    assert sample.integer(Curriculum(1, 5)) == 2
    assert isinstance(sample.integer(4.0), int)


@pytest.mark.parametrize("relative_height, bounds", [((0.5, 0.8), (0.5, 0.8)), (1, (1.0, 1.0))])
def test_parallel_ramps_keep_their_relative_heights(
    relative_height: tuple[float, float] | int, bounds: tuple[float, float]
) -> None:
    """Ramps drawn from a height range stay within the relative height range of the tallest one."""
    cfg = TrailParallelRampsCfg(height=(0.1, 0.5), relative_height=relative_height, count=3, elevation=0.0)
    sample = Sampler(np.random.default_rng(0), difficulty=0.5)
    ramps = cfg.function(cfg, sample, 1.0, 3.0, 0.5).mesh.split(only_watertight=False)
    heights = np.sort([np.ptp(ramp.vertices[:, 2]) for ramp in ramps])
    relative_heights = heights[:-1] / heights[-1]
    assert len(ramps) == 3
    assert np.all((relative_heights >= bounds[0] - 1e-6) & (relative_heights <= bounds[1] + 1e-6))
