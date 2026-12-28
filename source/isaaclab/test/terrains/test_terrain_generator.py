# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import os
import shutil

import numpy as np
import pytest
import torch
import trimesh

from isaaclab.terrains import (
    FlatPatchSamplingCfg,
    MeshFileTerrainCfg,
    MeshRepeatedBoxesTerrainCfg,
    MeshStarTerrainCfg,
    TerrainGenerator,
    TerrainGeneratorCfg,
)
from isaaclab.terrains.config.rough import ROUGH_TERRAINS_CFG
from isaaclab.terrains.height_field import (
    HfDiscreteObstaclesTerrainCfg,
    HfInvertedPyramidSlopedTerrainCfg,
    HfInvertedPyramidStairsTerrainCfg,
    HfPyramidSlopedTerrainCfg,
    HfPyramidStairsTerrainCfg,
    HfRandomUniformTerrainCfg,
    HfSteppingStonesTerrainCfg,
    HfWaveTerrainCfg,
)
from isaaclab.terrains.height_field.utils import height_field_to_mesh
from isaaclab.terrains.trimesh.utils import make_box, make_cone, make_cylinder
from isaaclab.utils.seed import configure_seed

pytestmark = pytest.mark.integration


@pytest.fixture
def output_dir():
    """Create directory to dump results."""
    test_dir = os.path.dirname(os.path.abspath(__file__))
    output_dir = os.path.join(test_dir, "output", "generator")
    yield output_dir
    # Cleanup
    if os.path.exists(output_dir):
        shutil.rmtree(output_dir)


def test_generation_star_terrain():
    """Generates a star sub-terrain and tests that the resulting mesh has the expected size.

    The star sub-terrain is not part of :obj:`ROUGH_TERRAINS_CFG`, so it needs its own coverage.
    """
    # create terrain generator with only the star sub-terrain
    cfg = TerrainGeneratorCfg(
        seed=0,
        size=(8.0, 8.0),
        num_rows=1,
        num_cols=1,
        use_cache=False,
        sub_terrains={
            # the number of bars is chosen so that all the branches of the bar-length computation are covered
            "star": MeshStarTerrainCfg(
                proportion=1.0,
                platform_width=1.5,
                num_bars=5,
                bar_width_range=(0.5, 1.0),
                bar_height_range=(0.05, 0.2),
            )
        },
    )
    terrain_generator = TerrainGenerator(cfg=cfg)

    # get size from mesh bounds
    bounds = terrain_generator.terrain_mesh.bounds
    actual_size = abs(bounds[1] - bounds[0])

    # check if the size is as expected
    assert actual_size[0] == pytest.approx(cfg.size[0] * cfg.num_rows + 2 * cfg.border_width)
    assert actual_size[1] == pytest.approx(cfg.size[1] * cfg.num_cols + 2 * cfg.border_width)
    # check the sub-terrain origin is at the center of the terrain
    assert terrain_generator.terrain_origins.shape == (cfg.num_rows, cfg.num_cols, 3)


@pytest.mark.parametrize(
    "make_object, object_kwargs",
    [
        (make_box, {"length": 1.0, "width": 1.0}),
        (make_cylinder, {"radius": 0.5}),
        (make_cone, {"radius": 0.5}),
    ],
)
def test_object_max_yx_angle_units(make_object, object_kwargs):
    """``max_yx_angle`` limits the object tilt the same way whether it is given in degrees or radians."""
    np.random.seed(0)
    mesh_deg = make_object(height=1.0, center=(0.0, 0.0, 0.0), max_yx_angle=30.0, degrees=True, **object_kwargs)
    np.random.seed(0)
    mesh_rad = make_object(
        height=1.0, center=(0.0, 0.0, 0.0), max_yx_angle=np.deg2rad(30.0), degrees=False, **object_kwargs
    )

    np.testing.assert_allclose(mesh_rad.vertices, mesh_deg.vertices, atol=1e-6)


def test_repeated_objects_default_object_type():
    """The default resolvable ``object_type`` of the repeated-object configs is called, not looked up by name."""
    object_cfg = MeshRepeatedBoxesTerrainCfg.ObjectCfg(num_objects=3, height=0.2, size=(0.3, 0.3))
    cfg = MeshRepeatedBoxesTerrainCfg(
        size=(4.0, 4.0), platform_width=1.0, object_params_start=object_cfg, object_params_end=object_cfg
    )
    np.random.seed(0)
    meshes, origin = cfg.function(0.5, cfg)
    # three objects, ground plane and platform
    assert len(meshes) == 5
    assert origin.shape == (3,)


def test_repeated_objects_stay_inside_terrain_and_off_platform():
    """Object footprints stay inside the terrain and clear of the platform grown by its 10% clearance."""
    object_cfg = MeshRepeatedBoxesTerrainCfg.ObjectCfg(num_objects=40, height=0.1, size=(0.6, 0.6), max_yx_angle=30.0)
    cfg = MeshRepeatedBoxesTerrainCfg(
        size=(8.0, 4.0), platform_width=1.0, object_params_start=object_cfg, object_params_end=object_cfg
    )
    np.random.seed(0)
    meshes, origin = cfg.function(0.5, cfg)
    # the last two meshes are the ground plane and the platform
    low, high = np.stack([mesh.bounds[:, :2] for mesh in meshes[:-2]]).transpose(1, 0, 2)
    assert np.all(low >= -1e-6) and np.all(high <= np.asarray(cfg.size) + 1e-6)
    on_platform = np.all(high > origin[:2] - 0.55 + 1e-6, axis=1) & np.all(low < origin[:2] + 0.55 - 1e-6, axis=1)
    assert not np.any(on_platform)


def test_repeated_objects_not_fitting_beside_platform_raises():
    """An object that fits the terrain but not beside the platform raises instead of sampling forever."""
    object_cfg = MeshRepeatedBoxesTerrainCfg.ObjectCfg(num_objects=1, height=0.1, size=(3.6, 3.6))
    cfg = MeshRepeatedBoxesTerrainCfg(
        size=(8.0, 8.0), platform_width=1.0, object_params_start=object_cfg, object_params_end=object_cfg
    )
    with pytest.raises(ValueError, match="does not fit"):
        cfg.function(0.0, cfg)


def test_mesh_file_terrain(tmp_path):
    """A mesh file is centered on the sub-terrain with its height kept and the origin on its top surface."""
    mesh_path = tmp_path / "terrain.obj"
    trimesh.creation.box(
        extents=(2.0, 3.0, 0.5), transform=trimesh.transformations.translation_matrix((10.0, -5.0, 0.3))
    ).export(mesh_path)
    cfg = MeshFileTerrainCfg(size=(4.0, 6.0), mesh_path=str(mesh_path))
    meshes, origin = cfg.function(0.0, cfg)

    assert len(meshes) == 1
    np.testing.assert_allclose(meshes[0].bounds, [[1.0, 1.5, 0.05], [3.0, 4.5, 0.55]], atol=1e-6)
    np.testing.assert_allclose(origin, [2.0, 3.0, 0.55], atol=1e-6)


@pytest.mark.parametrize("platform_width,border_width", [(0.5, 0.0), (1.0, 0.0), (1.5, 0.2)])
def test_inverted_pyramid_origin_matches_platform(platform_width: float, border_width: float):
    cfg = HfInvertedPyramidSlopedTerrainCfg(
        size=(8.0, 8.0),
        horizontal_scale=0.1,
        vertical_scale=0.005,
        border_width=border_width,
        slope_range=(0.4, 0.4),
        platform_width=platform_width,
    )
    meshes, origin = cfg.function(1.0, cfg)
    center_vertices = meshes[0].vertices[
        np.isclose(meshes[0].vertices[:, 0], 4.0) & np.isclose(meshes[0].vertices[:, 1], 4.0)
    ]

    np.testing.assert_allclose(origin[:2], (4.0, 4.0))
    assert len(center_vertices) == 1
    assert origin[2] == pytest.approx(center_vertices[0, 2])


@pytest.mark.parametrize(
    "cfg_class, cfg_kwargs",
    [
        (HfRandomUniformTerrainCfg, {"noise_range": (0.02, 0.1), "noise_step": 0.02}),
        (HfPyramidSlopedTerrainCfg, {"slope_range": (0.2, 0.2)}),
        (HfPyramidStairsTerrainCfg, {"step_height_range": (0.1, 0.1), "step_width": 0.3}),
        (
            HfDiscreteObstaclesTerrainCfg,
            {"obstacle_width_range": (0.5, 1.0), "obstacle_height_range": (0.05, 0.2), "num_obstacles": 5},
        ),
        (HfWaveTerrainCfg, {"amplitude_range": (0.1, 0.1), "num_waves": 2}),
        (
            HfSteppingStonesTerrainCfg,
            {"stone_height_max": 0.1, "stone_width_range": (0.5, 1.0), "stone_distance_range": (0.1, 0.3)},
        ),
    ],
)
def test_height_field_terrain_spans_size_with_border(cfg_class, cfg_kwargs):
    """Height-field terrains span their full size when the area inside the border is not a float-exact multiple."""
    # A 10 m terrain with a 0.4 m border leaves 91 inner vertices per side, handed to the generator as 91 * 0.1 m,
    # which divided back by the 0.1 m horizontal scale evaluates to 90.99999999999999.
    cfg = cfg_class(size=(10.0, 10.0), horizontal_scale=0.1, border_width=0.4, **cfg_kwargs)
    meshes, _ = cfg.function(0.5, cfg)

    np.testing.assert_allclose(meshes[0].bounds[:, :2], [[0.0, 0.0], [10.0, 10.0]], atol=1e-6)


def test_random_uniform_terrain_samples_every_pixel_with_border():
    """Without a downsampled scale, random uniform terrain samples every pixel and keeps heights on noise steps."""
    # The 0.4 m border hands the generator 91 * 0.1 m; resampling one sample short would interpolate between steps.
    cfg = HfRandomUniformTerrainCfg(
        size=(10.0, 10.0), horizontal_scale=0.1, border_width=0.4, noise_range=(0.02, 0.11), noise_step=0.02
    )
    meshes, _ = cfg.function(0.5, cfg)

    np.testing.assert_allclose(np.unique(meshes[0].vertices[:, 2].round(6)), [0.0, 0.02, 0.04, 0.06, 0.08, 0.1])


@pytest.mark.parametrize("size, maximum", [((4.0, 8.0), 0.0), ((8.0, 4.0), 0.01)])
def test_stepping_stone_heights(size, maximum):
    """The stone tops span the symmetric vertical grid, including a flat course at zero maximum."""
    cfg = HfSteppingStonesTerrainCfg(
        size=size,
        horizontal_scale=0.1,
        vertical_scale=0.005,
        stone_height_max=maximum,
        stone_width_range=(0.3, 0.3),
        stone_distance_range=(0.1, 0.1),
        platform_width=0.0,
    )
    np.random.seed(42)
    meshes, _ = cfg.function(0.5, cfg)
    heights = meshes[0].vertices[:, 2]
    np.testing.assert_allclose(
        np.unique(heights[heights > cfg.holes_depth]),
        [-0.01, -0.005, 0.0, 0.005, 0.01] if maximum else [0.0],
        atol=1e-7,
    )


@pytest.mark.parametrize("maximum", [3, 5])
def test_obstacle_side_lengths(maximum):
    """Both sides can take every pixel width, including a fixed width."""
    cfg = HfDiscreteObstaclesTerrainCfg(
        size=(2.0, 2.0),
        horizontal_scale=0.1,
        obstacle_height_mode="fixed",
        obstacle_width_range=(0.3, maximum / 10),
        obstacle_height_range=(0.1, 0.1),
        num_obstacles=1,
        platform_width=0.0,
    )
    widths, lengths = set(), set()
    np.random.seed(42)
    for _ in range(24):
        meshes, _ = cfg.function(0.5, cfg)
        vertices = meshes[0].vertices
        raised = vertices[vertices[:, 2] > 0]
        widths.add(len(np.unique(raised[:, 0])))
        lengths.add(len(np.unique(raised[:, 1])))
    assert widths == lengths == set(range(3, maximum + 1))


def test_height_field_generator_without_origin_raises_type_error():
    """A height-field generator that returns no origin raises a TypeError and leaves the terrain size unchanged."""

    @height_field_to_mesh
    def flat_terrain(difficulty: float, cfg: HfRandomUniformTerrainCfg) -> np.ndarray:
        return np.zeros((1, 1), dtype=np.int16)

    cfg = HfRandomUniformTerrainCfg(
        size=(2.0, 2.0), horizontal_scale=0.1, border_width=0.2, noise_range=(0.0, 0.0), noise_step=0.02
    )

    with pytest.raises(TypeError, match=r"'flat_terrain' must return \(height_field, origin\)"):
        flat_terrain(0.5, cfg)

    assert cfg.size == (2.0, 2.0)


@pytest.mark.parametrize("size, border_width", [(4.6, 0.3), (4.67, 0.37)])
def test_height_field_terrain_keeps_size_and_border_width(size, border_width):
    """The terrain and its flat border span every whole pixel of the configured size and border width."""
    # 4.6 / 0.1 and 0.3 / 0.1 evaluate just below 46 and 3, which would drop a pixel from the size and the border.
    # 4.67 and 0.37 are not multiples of the scale, so they truncate to the same pixels.
    cfg = HfRandomUniformTerrainCfg(
        size=(size, size), horizontal_scale=0.1, border_width=border_width, noise_range=(0.1, 0.1), noise_step=0.02
    )
    meshes, _ = cfg.function(0.5, cfg)
    vertices = meshes[0].vertices
    center_row = vertices[np.isclose(vertices[:, 1], 2.3) & (vertices[:, 0] < 2.3)]

    np.testing.assert_allclose(meshes[0].bounds[:, :2], [[0.0, 0.0], [4.6, 4.6]], atol=1e-6)
    assert center_row[np.isclose(center_row[:, 2], 0.0), 0].max() == pytest.approx(0.3, abs=1e-6)


@pytest.mark.parametrize("step_width, step_height", [(0.3, 0.145), (0.37, 0.148)])
def test_inverted_pyramid_stairs_keep_step_width_and_height(step_width, step_height):
    """Inverted stairs drop by the step height every step width, each truncated to whole steps of its scale."""
    # 0.3 / 0.1 and -0.145 / 0.005 evaluate just short of 3 and -29 (toward zero), which would drop a pixel and a step.
    # 0.37 and -0.148 are not multiples of the scales, so they truncate toward zero to the same steps.
    cfg = HfInvertedPyramidStairsTerrainCfg(
        size=(4.0, 4.0),
        horizontal_scale=0.1,
        step_height_range=(step_height, step_height),
        step_width=step_width,
        platform_width=1.0,
    )
    meshes, origin = cfg.function(0.0, cfg)
    vertices = meshes[0].vertices
    center_row = vertices[np.isclose(vertices[:, 1], 2.0)]
    center_row = center_row[np.argsort(center_row[:, 0])]
    drops = np.flatnonzero(np.diff(center_row[:, 2]) < 0) + 1

    assert origin[2] < 0.0
    assert len(drops) > 2
    np.testing.assert_allclose(np.diff(center_row[drops, 0]), 0.3, atol=1e-6)
    np.testing.assert_allclose(center_row[drops, 2] - center_row[drops - 1, 2], -0.145, atol=1e-6)


@pytest.mark.parametrize("parent_slope_threshold", [0.75, None])
def test_height_field_sub_terrains_keep_individual_settings(parent_slope_threshold):
    """Children retain numeric settings and inherit parent values only for None fields."""
    cfg = TerrainGeneratorCfg(
        size=(2.0, 2.0),
        num_rows=1,
        num_cols=3,
        curriculum=True,
        seed=0,
        horizontal_scale=0.2,
        vertical_scale=0.02,
        slope_threshold=parent_slope_threshold,
        sub_terrains={
            "fine": HfInvertedPyramidSlopedTerrainCfg(
                proportion=1 / 3,
                slope_range=(0.1, 0.1),
                horizontal_scale=0.05,
                vertical_scale=0.01,
                slope_threshold=None,
            ),
            "coarse": HfInvertedPyramidSlopedTerrainCfg(
                proportion=1 / 3,
                slope_range=(0.1, 0.1),
                horizontal_scale=None,
                vertical_scale=None,
                slope_threshold=0.0,
            ),
            "default": HfInvertedPyramidSlopedTerrainCfg(
                proportion=1 / 3,
                slope_range=(0.1, 0.1),
            ),
        },
    )

    generator = TerrainGenerator(cfg)

    fine, coarse, default = generator.cfg.sub_terrains.values()
    assert (fine.horizontal_scale, fine.vertical_scale, fine.slope_threshold) == (0.05, 0.01, parent_slope_threshold)
    assert (coarse.horizontal_scale, coarse.vertical_scale, coarse.slope_threshold) == (0.2, 0.02, 0.0)
    assert (default.horizontal_scale, default.vertical_scale, default.slope_threshold) == (
        0.1,
        0.005,
        parent_slope_threshold,
    )
    assert len(generator.terrain_meshes[0].vertices) > len(generator.terrain_meshes[1].vertices)


@pytest.mark.parametrize("use_global_seed", [True, False])
def test_generation_reproducibility(use_global_seed):
    """Generates assorted terrains and tests that the resulting mesh is reproducible.

    We check both scenarios where the seed is set globally only and when it is set both globally and locally.
    Setting only locally is not tested as it is not supported.
    """
    seed = 20
    # set initial seed
    configure_seed(seed)

    # create terrain generator
    cfg = ROUGH_TERRAINS_CFG.copy()
    cfg.use_cache = False
    cfg.seed = seed if use_global_seed else None
    terrain_generator = TerrainGenerator(cfg=cfg)

    # keep a copy of the generated terrain mesh
    terrain_mesh_1 = terrain_generator.terrain_mesh.copy()

    # set seed again
    configure_seed(seed)

    # create terrain generator
    terrain_generator = TerrainGenerator(cfg=cfg)

    # keep a copy of the generated terrain mesh
    terrain_mesh_2 = terrain_generator.terrain_mesh.copy()

    # check if the meshes are equal
    np.testing.assert_allclose(
        terrain_mesh_1.vertices, terrain_mesh_2.vertices, atol=1e-5, err_msg="Vertices are not equal"
    )
    np.testing.assert_allclose(terrain_mesh_1.faces, terrain_mesh_2.faces, atol=1e-5, err_msg="Faces are not equal")


@pytest.mark.parametrize("curriculum", [True, False])
def test_generation_cache(output_dir, curriculum):
    """Generate the terrain and check that caching works.

    When caching is enabled, the terrain should be generated only once and the same terrain should be returned
    when the terrain generator is created again.
    """
    # create terrain generator with cache enabled
    cfg: TerrainGeneratorCfg = ROUGH_TERRAINS_CFG.copy()
    cfg.use_cache = True
    cfg.seed = 0
    cfg.cache_dir = output_dir
    cfg.curriculum = curriculum
    terrain_generator = TerrainGenerator(cfg=cfg)
    # keep a copy of the generated terrain mesh
    terrain_mesh_1 = terrain_generator.terrain_mesh.copy()

    # check cache exists and is equal to the number of terrains
    # with curriculum, all sub-terrains are uniquely generated
    hash_ids_1 = set(os.listdir(cfg.cache_dir))
    assert os.listdir(cfg.cache_dir)

    # set a random seed to disturb the process
    # this is to ensure that the seed inside the terrain generator makes deterministic results
    configure_seed(12456)

    # create terrain generator with cache enabled
    terrain_generator = TerrainGenerator(cfg=cfg)
    # keep a copy of the generated terrain mesh
    terrain_mesh_2 = terrain_generator.terrain_mesh.copy()

    # check no new terrain is generated
    hash_ids_2 = set(os.listdir(cfg.cache_dir))
    assert len(hash_ids_1) == len(hash_ids_2)
    assert hash_ids_1 == hash_ids_2

    # check if the mesh is the same
    # check they don't point to the same object
    assert terrain_mesh_1 is not terrain_mesh_2

    # check if the meshes are equal
    np.testing.assert_allclose(
        terrain_mesh_1.vertices, terrain_mesh_2.vertices, atol=1e-5, err_msg="Vertices are not equal"
    )
    np.testing.assert_allclose(terrain_mesh_1.faces, terrain_mesh_2.faces, atol=1e-5, err_msg="Faces are not equal")


def test_terrain_flat_patches():
    """Test the terrain size and the flat patches generation."""
    # create terrain generator
    cfg = ROUGH_TERRAINS_CFG.copy()
    # add flat patch configuration
    for _, sub_terrain_cfg in cfg.sub_terrains.items():
        sub_terrain_cfg.flat_patch_sampling = {
            "root_spawn": FlatPatchSamplingCfg(num_patches=8, patch_radius=0.5, max_height_diff=0.05),
            "target_spawn": FlatPatchSamplingCfg(num_patches=5, patch_radius=0.35, max_height_diff=0.05),
        }
    # generate terrain
    terrain_generator = TerrainGenerator(cfg=cfg)

    # check the mesh spans every sub-terrain plus the border
    actual_size = abs(terrain_generator.terrain_mesh.bounds[1] - terrain_generator.terrain_mesh.bounds[0])
    assert actual_size[0] == pytest.approx(cfg.size[0] * cfg.num_rows + 2 * cfg.border_width)
    assert actual_size[1] == pytest.approx(cfg.size[1] * cfg.num_cols + 2 * cfg.border_width)

    # check if flat patches are generated
    assert terrain_generator.flat_patches
    # check the size of the flat patches
    assert terrain_generator.flat_patches["root_spawn"].shape == (cfg.num_rows, cfg.num_cols, 8, 3)
    assert terrain_generator.flat_patches["target_spawn"].shape == (cfg.num_rows, cfg.num_cols, 5, 3)
    # check that no flat patches are zero
    for _, flat_patches in terrain_generator.flat_patches.items():
        assert not torch.allclose(flat_patches, torch.zeros_like(flat_patches))
