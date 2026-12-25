# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import numpy as np
from isaaclab_newton.assets import MPMObjectCfg, ParticleCacheCfg, StreamingCfg
from isaaclab_newton.sensors import MultiSolverContactSensorCfg
from isaaclab_newton.sim.spawners.mpm import (
    MPMGridCfg,
    MPMParticleMaterialCfg,
    ParticleSurfaceCfg,
    StreamingMPMGridCfg,
)

import isaaclab.sim as sim_utils
import isaaclab.terrains as terrain_gen
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.cloner import CloneCfg, InclusionSet
from isaaclab.cloner.cloner_strategies import sequential
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import RayCasterCfg, patterns
from isaaclab.terrains import TerrainGeneratorCfg, TerrainImporterCfg
from isaaclab.utils import configclass
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR

from isaaclab_tasks.utils import PresetCfg, preset

from ..assets import UNITREE_G1_29DOF_BOX_FOOT_CFG

VOXEL_SIZE = 0.04
"""Size of the MPM grid cells [m]."""

PARTICLE_DEPTH = 0.25
"""Depth of the particle layer over the firm ground [m]."""

PATCH_SIZE = (1.2, 1.2)
"""Size of the simulated particle patch around each robot under the ``streaming`` preset [m]."""

PATCH_MARGIN = 0.2
"""Width of the ring of particles that is held in place around the patch [m]."""

TILE_SIZE = 0.2
"""Side of the ground tiles by which the patch moves and the cache saves the particles [m]."""

CACHE_SLOT_MULTIPLIER = 1.5
"""Simulation slots of a cached pool, divided by the particles of its footprint."""

BED_SIZE = (4.0, 4.0)
"""Size of the particle bed of each environment under the ``full`` preset [m]."""

_POOL_HALF_EXTENT = (0.5 * PATCH_SIZE[0] + PATCH_MARGIN, 0.5 * PATCH_SIZE[1] + PATCH_MARGIN)


@configclass
class ParticleCfg(PresetCfg):
    """How much of the particle layer is simulated."""

    # streaming MPM
    streaming = MPMObjectCfg(
        prim_path="{ENV_REGEX_NS}/Particle",
        spawn=StreamingMPMGridCfg(
            lower=(-_POOL_HALF_EXTENT[0], -_POOL_HALF_EXTENT[1], 0.0),
            upper=(_POOL_HALF_EXTENT[0], _POOL_HALF_EXTENT[1], PARTICLE_DEPTH),
            voxel_size=VOXEL_SIZE,
            # about two particles in every grid cell
            particles_per_cell=1.25,
            particle_placement="cell_center",
            jitter=0.05,
            # loosely packed poppy seeds
            material=MPMParticleMaterialCfg(density=640.0, friction=0.73, yield_pressure=1.0e15),
            # drawn as a surface, not as single particles; the environment configuration sets the grid's capacity
            visual_surface=ParticleSurfaceCfg(
                voxel_size=0.5 * VOXEL_SIZE,
                color=(0.45, 0.30, 0.16),
                roughness=0.9,
            ),
            tile_size=TILE_SIZE,
            simulation_capacity_multiplier=CACHE_SLOT_MULTIPLIER,
        ),
        streaming=StreamingCfg(
            tracked_body_names="pelvis",
            surface_prim_path="/World/ground/.*",
            patch_size=PATCH_SIZE,
            tile_size=TILE_SIZE,
            patch_margin=PATCH_MARGIN,
            particle_cache=ParticleCacheCfg(simulation_capacity_multiplier=CACHE_SLOT_MULTIPLIER),
        ),
    )
    # full MPM
    full = MPMObjectCfg(
        prim_path="{ENV_REGEX_NS}/Particle",
        spawn=MPMGridCfg(
            lower=(-0.5 * BED_SIZE[0], -0.5 * BED_SIZE[1], 0.0),
            upper=(0.5 * BED_SIZE[0], 0.5 * BED_SIZE[1], PARTICLE_DEPTH),
            voxel_size=VOXEL_SIZE,
            # about two particles in every grid cell
            particles_per_cell=1.25,
            particle_placement="cell_center",
            jitter=0.05,
            # loosely packed poppy seeds
            material=MPMParticleMaterialCfg(density=640.0, friction=0.73, yield_pressure=1.0e15),
            # drawn as a surface, not as single particles; the environment configuration sets the grid's capacity
            visual_surface=ParticleSurfaceCfg(
                voxel_size=0.5 * VOXEL_SIZE,
                color=(0.45, 0.30, 0.16),
                roughness=0.9,
            ),
        ),
    )
    default = streaming


def _mixed_worlds(weights: np.ndarray, num_clones: int) -> np.ndarray:
    """Balance both groups, then shuffle so the terrain columns do not determine the contact model."""
    return np.random.permutation(sequential(weights, num_clones))


@configclass
class SceneCfg(InteractiveSceneCfg):
    """A G1 with box feet on rough terrain under a layer of particles.

    The flat task replaces the terrain by a plane.
    """

    # Put sand second so an odd batch, including a single environment, gets the extra particle world.
    clone_cfg = preset(
        default=CloneCfg(),
        mixed=CloneCfg(
            clone_strategy=_mixed_worlds,
            clone_combinations=[InclusionSet(assets=[]), InclusionSet(assets=["particle"])],
        ),
    )

    # the firm ground; the particles lie on it
    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="generator",
        terrain_generator=TerrainGeneratorCfg(
            seed=42,
            size=(8.0, 8.0),
            border_width=5.0,
            num_rows=10,
            num_cols=10,
            horizontal_scale=0.1,
            vertical_scale=0.005,
            slope_threshold=0.75,
            use_cache=False,
            sub_terrains={
                "wave": terrain_gen.HfWaveTerrainCfg(
                    proportion=0.2, amplitude_range=(0.1, 0.4), num_waves=4, border_width=0.25
                ),
                "random_rough": terrain_gen.HfRandomUniformTerrainCfg(
                    proportion=0.2, noise_range=(0.02, 0.08), noise_step=0.02, border_width=0.25
                ),
                "hf_pyramid_slope": terrain_gen.HfPyramidSlopedTerrainCfg(
                    proportion=0.2, slope_range=(0.0, 0.4), platform_width=2.0, border_width=0.25
                ),
                "hf_pyramid_slope_inv": terrain_gen.HfInvertedPyramidSlopedTerrainCfg(
                    proportion=0.2, slope_range=(0.0, 0.4), platform_width=2.0, border_width=0.25
                ),
                "flat": terrain_gen.MeshPlaneTerrainCfg(proportion=0.2),
            },
        ),
        max_init_terrain_level=0,
        physics_material=sim_utils.RigidBodyMaterialBaseCfg(static_friction=0.9, dynamic_friction=0.8),
        debug_vis=False,
    )

    particle: MPMObjectCfg = ParticleCfg()

    robot: ArticulationCfg = UNITREE_G1_29DOF_BOX_FOOT_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
    robot.init_state.pos = (0.0, 0.0, 0.76)

    # the force on each foot from the robot's solver and from the particles' solver
    contact_sensor = MultiSolverContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/.*_ankle_roll_link", track_air_time=True, force_threshold=5.0
    )

    # the height of the firm ground under the pelvis; the rays do not see the particles
    height_scanner = RayCasterCfg(
        prim_path="{ENV_REGEX_NS}/Robot/Geometry/pelvis",
        ray_alignment="yaw",
        pattern_cfg=patterns.GridPatternCfg(resolution=0.1, size=(0.2, 0.2)),
        mesh_prim_paths=["/World/ground"],
        global_world_only=True,
    )
    # one ray straight down from each ankle
    left_foot_scanner = RayCasterCfg(
        prim_path="{ENV_REGEX_NS}/Robot/Geometry/.*/left_ankle_pitch_link/left_ankle_roll_link",
        ray_alignment="yaw",
        pattern_cfg=patterns.GridPatternCfg(resolution=0.1, size=(0.0, 0.0)),
        mesh_prim_paths=["/World/ground"],
        global_world_only=True,
    )
    right_foot_scanner = RayCasterCfg(
        prim_path="{ENV_REGEX_NS}/Robot/Geometry/.*/right_ankle_pitch_link/right_ankle_roll_link",
        ray_alignment="yaw",
        pattern_cfg=patterns.GridPatternCfg(resolution=0.1, size=(0.0, 0.0)),
        mesh_prim_paths=["/World/ground"],
        global_world_only=True,
    )

    sky_light = AssetBaseCfg(
        prim_path="/World/skyLight",
        spawn=sim_utils.DomeLightCfg(
            intensity=750.0,
            texture_file=f"{ISAAC_NUCLEUS_DIR}/Materials/Textures/Skies/PolyHaven/kloofendal_43d_clear_puresky_4k.hdr",
        ),
    )
