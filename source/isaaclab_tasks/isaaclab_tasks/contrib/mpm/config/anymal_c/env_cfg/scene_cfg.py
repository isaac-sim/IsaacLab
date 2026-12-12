# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from isaaclab_newton.assets import MPMObjectCfg, ParticleCacheCfg, StreamingCfg
from isaaclab_newton.sim.schemas import MPMCollisionCfg, NewtonCollisionCfg
from isaaclab_newton.sim.spawners.mpm import (
    MPMGridCfg,
    MPMParticleMaterialCfg,
    ParticleSurfaceCfg,
    StreamingMPMGridCfg,
)

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass, replace
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR

from isaaclab_tasks.utils import preset

from isaaclab_assets.robots.anymal import ANYMAL_C_CFG  # isort: skip

VOXEL_SIZE = 0.04
"""Size of the MPM grid cells [m]."""
SNOW_DEPTH = 0.08
"""Depth of the snow layer over the firm ground [m]."""
PATCH_SIZE = (1.6, 1.6)
"""Size of the simulated snow around each robot [m]."""
PATCH_MARGIN = 0.2
"""Width of the ring of snow that is held in place around the patch [m]."""
TILE_SIZE = 0.2
"""Side of the ground tiles by which the patch moves and the cache saves the snow [m]."""
CACHE_SLOT_MULTIPLIER = 1.5
"""Simulation slots of a cached pool, divided by the particles of its footprint."""
FOOT_MARGIN = 0.02
"""Distance the snow keeps from the feet [m]."""
TEST_BED_SIZE = (6.0, 6.0, 0.02)
"""Size of the test bed that carries the snow of one environment under ``presets=testbed`` [m]."""
SURFACE_CELLS_PER_ENV = 1 << 19
"""Cells of the grid on which the snow surface of one environment is reconstructed for drawing."""
SNOW_COLOR = (0.55, 0.62, 0.72)
"""RGB color of the drawn snow."""

_POOL_HALF_EXTENT = (0.5 * PATCH_SIZE[0] + PATCH_MARGIN, 0.5 * PATCH_SIZE[1] + PATCH_MARGIN)
_SNOW_GRID = {
    # the layer rests on the ground: its box starts at zero height
    "lower": (-_POOL_HALF_EXTENT[0], -_POOL_HALF_EXTENT[1], 0.0),
    "upper": (_POOL_HALF_EXTENT[0], _POOL_HALF_EXTENT[1], SNOW_DEPTH),
    "voxel_size": VOXEL_SIZE,
    # about two particles in every grid cell
    "particles_per_cell": 1.25,
    "particle_placement": "cell_center",
    # light, loose snow: the feet go through it and stand on the ground
    "material": MPMParticleMaterialCfg(density=200.0, friction=0.5),
    # the snow is drawn as a surface, not as particles; the environment configuration scales the grid's capacity
    "visual_surface": ParticleSurfaceCfg(
        voxel_size=0.5 * VOXEL_SIZE, max_grid_cells=SURFACE_CELLS_PER_ENV, color=SNOW_COLOR
    ),
}


@configclass
class AnymalCMPMSceneCfg(InteractiveSceneCfg):
    """An ANYmal C on flat ground under a layer of snow that is simulated only around the robot.

    The snow lies on the ground plane that all environments share, or with ``presets=testbed`` on a test bed in
    every environment.
    """

    # the firm ground of the rigid flat task; the snow lies on it
    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="plane",
        physics_material=sim_utils.PhysxRigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
        ),
        debug_vis=False,
    )
    # a test bed in every environment, 2 cm above the ground
    test_bed: AssetBaseCfg | None = preset(
        default=None,
        testbed=AssetBaseCfg(
            prim_path="{ENV_REGEX_NS}/TestBed",
            spawn=sim_utils.CuboidCfg(
                size=TEST_BED_SIZE,
                collision_props=[
                    sim_utils.UsdPhysicsCollisionCfg(collision_enabled=True),
                    NewtonCollisionCfg(contact_margin=0.0),
                ],
            ),
            init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, 0.5 * TEST_BED_SIZE[2])),
        ),
    )
    # the snow: a pool of particles that follows the robot's trunk over its surface
    snow = MPMObjectCfg(
        prim_path="{ENV_REGEX_NS}/Snow",
        spawn=preset(
            # a cached pool also reserves the spare slots its tiles need
            default=StreamingMPMGridCfg(
                tile_size=TILE_SIZE, simulation_capacity_multiplier=CACHE_SLOT_MULTIPLIER, **_SNOW_GRID
            ),
            no_cache=MPMGridCfg(**_SNOW_GRID),
        ),
        # the layer starts on top of its surface
        init_state=MPMObjectCfg.InitialStateCfg(
            pos=preset(default=(0.0, 0.0, 0.0), testbed=(0.0, 0.0, TEST_BED_SIZE[2]))
        ),
        streaming=StreamingCfg(
            tracked_body_names="base",
            # Shapes outside the environments give one surface shared by all of them: the ground plane. Shapes
            # that belong to the environments give each environment its own surface: its test bed.
            surface_prim_path=preset(default="/World/ground/.*", testbed="/World/envs/env_.*/TestBed.*"),
            patch_size=PATCH_SIZE,
            tile_size=TILE_SIZE,
            patch_margin=PATCH_MARGIN,
            # The tile cache keeps the snow the pool leaves, so the tracks are there when the robot comes back.
            # Without it the pool reuses its particles as fresh snow.
            particle_cache=preset(
                default=ParticleCacheCfg(simulation_capacity_multiplier=CACHE_SLOT_MULTIPLIER), no_cache=None
            ),
        ),
    )
    # the robot of the rigid flat task; the snow keeps a margin from its feet
    robot: ArticulationCfg = replace(
        ANYMAL_C_CFG,
        prim_path="{ENV_REGEX_NS}/Robot",
        spawn=replace(
            ANYMAL_C_CFG.spawn,
            # the foot colliders are inside instances, which cannot take the collider settings
            make_uninstanceable=True,
            collision_props={"/.*FOOT/collisions/.*": [MPMCollisionCfg(margin=FOOT_MARGIN)]},
        ),
    )
    sky_light = AssetBaseCfg(
        prim_path="/World/skyLight",
        spawn=sim_utils.DomeLightCfg(
            intensity=750.0,
            texture_file=f"{ISAAC_NUCLEUS_DIR}/Materials/Textures/Skies/PolyHaven/kloofendal_43d_clear_puresky_4k.hdr",
        ),
    )
