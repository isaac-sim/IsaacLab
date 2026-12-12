# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from isaaclab_newton.assets import MPMObjectCfg, ParticleCacheCfg, StreamingCfg
from isaaclab_newton.sim.schemas import MPMCollisionCfg
from isaaclab_newton.sim.spawners.mpm import MPMGridCfg, MPMParticleMaterialCfg, StreamingMPMGridCfg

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
}
_STREAMING = StreamingCfg(
    tracked_body_names="base",
    surface_prim_path="/World/ground/.*",
    patch_size=PATCH_SIZE,
    tile_size=TILE_SIZE,
    patch_margin=PATCH_MARGIN,
)


@configclass
class AnymalCMPMSceneCfg(InteractiveSceneCfg):
    """An ANYmal C on flat ground under a layer of snow that is simulated only around the robot."""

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
    # the snow: a pool of particles that follows the robot's trunk over the ground
    snow: MPMObjectCfg = preset(
        # the tile cache keeps the snow the pool leaves, so the tracks are there when the robot comes back
        default=MPMObjectCfg(
            prim_path="{ENV_REGEX_NS}/Snow",
            spawn=StreamingMPMGridCfg(
                tile_size=TILE_SIZE, simulation_capacity_multiplier=CACHE_SLOT_MULTIPLIER, **_SNOW_GRID
            ),
            streaming=replace(
                _STREAMING, particle_cache=ParticleCacheCfg(simulation_capacity_multiplier=CACHE_SLOT_MULTIPLIER)
            ),
        ),
        # without the cache the pool reuses its particles as fresh snow
        no_cache=MPMObjectCfg(prim_path="{ENV_REGEX_NS}/Snow", spawn=MPMGridCfg(**_SNOW_GRID), streaming=_STREAMING),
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
