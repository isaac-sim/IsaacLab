# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import math

from isaaclab_newton.assets import MPMObjectCfg, ParticleCacheCfg, StreamingCfg
from isaaclab_newton.sim.schemas import NewtonArticulationCfg
from isaaclab_newton.sim.spawners.mpm import MPMParticleMaterialCfg, ParticleSurfaceCfg, StreamingMPMGridCfg

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass

from ..util.rover import ARM_JOINTS, DRUM_JOINTS, WHEEL_JOINTS, BucketDrumRoverCfg

VOXEL_SIZE = 0.025
"""Size of the MPM grid cells [m]."""
SOIL_DEPTH = 0.20
"""Depth of the soil layer over the firm ground [m]."""
PATCH_SIZE = (2.8, 1.2)
"""Size of the simulated soil around the rover, along and across its driving direction [m].

The patch is as long as the rover with its two arms and does not turn with it: the rover drives along X.
"""
PATCH_MARGIN = 0.2
"""Width of the ring of soil that is held in place around the patch [m]."""
TILE_SIZE = 0.2
"""Side of the ground tiles by which the patch moves and the cache saves the soil [m]."""
CACHE_SLOT_MULTIPLIER = 1.5
"""Simulation slots of the pool, divided by the particles of its footprint."""
SURFACE_CELLS_PER_ENV = 1 << 21
"""Cells of the grid on which the soil surface of one environment is reconstructed for drawing."""
SOIL_COLOR = (0.50, 0.37, 0.22)
"""RGB color of the drawn soil."""
SUN_ELEVATION = math.radians(28.0)
"""Height of the sun over the horizon [rad]; a low sun shows the ruts and the trench by their shadows."""
SUN_AZIMUTH = math.radians(150.0)
"""Direction of the sun's light around the vertical axis [rad]; it shines across the rover's track."""
ROVER = BucketDrumRoverCfg(articulation_props=NewtonArticulationCfg(self_collision_enabled=False))
"""The rover's dimensions."""

_POOL_HALF_EXTENT = (0.5 * PATCH_SIZE[0] + PATCH_MARGIN, 0.5 * PATCH_SIZE[1] + PATCH_MARGIN)


@configclass
class BucketDrumRoverSceneCfg(InteractiveSceneCfg):
    """A bucket drum rover on flat ground under a layer of soil that is simulated only around the rover."""

    # the firm ground; the soil lies on it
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
    # the soil: a pool of particles that follows the rover's chassis, with a tile cache that keeps the ruts,
    # the trench and the dumped heap
    soil = MPMObjectCfg(
        prim_path="{ENV_REGEX_NS}/Soil",
        spawn=StreamingMPMGridCfg(
            # the layer rests on the ground: its box starts at zero height
            lower=(-_POOL_HALF_EXTENT[0], -_POOL_HALF_EXTENT[1], 0.0),
            upper=(_POOL_HALF_EXTENT[0], _POOL_HALF_EXTENT[1], SOIL_DEPTH),
            voxel_size=VOXEL_SIZE,
            # about two particles in every grid cell
            particles_per_cell=1.25,
            particle_placement="cell_center",
            # dry sand
            material=MPMParticleMaterialCfg(density=1500.0, friction=0.7),
            # the soil is drawn as a surface; the environment configuration scales the grid's capacity
            visual_surface=ParticleSurfaceCfg(
                voxel_size=0.5 * VOXEL_SIZE, max_grid_cells=SURFACE_CELLS_PER_ENV, color=SOIL_COLOR
            ),
            tile_size=TILE_SIZE,
            simulation_capacity_multiplier=CACHE_SLOT_MULTIPLIER,
        ),
        streaming=StreamingCfg(
            tracked_body_names="chassis",
            surface_prim_path="/World/ground/.*",
            patch_size=PATCH_SIZE,
            tile_size=TILE_SIZE,
            patch_margin=PATCH_MARGIN,
            particle_cache=ParticleCacheCfg(simulation_capacity_multiplier=CACHE_SLOT_MULTIPLIER),
        ),
    )
    robot = ArticulationCfg(
        prim_path="{ENV_REGEX_NS}/Rover",
        spawn=ROVER,
        init_state=ArticulationCfg.InitialStateCfg(
            # the wheels start on top of the soil, with the drums held clear of it
            pos=(0.0, 0.0, SOIL_DEPTH + ROVER.wheel_radius - ROVER.axle_height + 0.01),
            joint_pos={"arm_.*": -math.radians(20.0), "wheel_.*": 0.0, "drum_.*": 0.0},
        ),
        actuators={
            # Speed-controlled drives. The wheel drives are soft: stiffer ones spin the wheels at once, and the
            # wheels then dig themselves into the soil instead of driving off.
            "wheels": ImplicitActuatorCfg(
                joint_names_expr=WHEEL_JOINTS, stiffness=0.0, damping=40.0, joint_effort_limit=80.0
            ),
            "drums": ImplicitActuatorCfg(
                joint_names_expr=DRUM_JOINTS, stiffness=0.0, damping=40.0, joint_effort_limit=120.0
            ),
            # Position-controlled drives, too weak to lift the rover on its drums.
            "arms": ImplicitActuatorCfg(
                joint_names_expr=ARM_JOINTS, stiffness=4000.0, damping=400.0, joint_effort_limit=90.0
            ),
        },
    )
    sky_light = AssetBaseCfg(
        prim_path="/World/skyLight", spawn=sim_utils.DomeLightCfg(intensity=500.0, color=(0.75, 0.85, 1.0))
    )
    sun = AssetBaseCfg(
        prim_path="/World/sun",
        spawn=sim_utils.DistantLightCfg(intensity=2500.0, angle=1.0, color=(1.0, 0.95, 0.85)),
        init_state=AssetBaseCfg.InitialStateCfg(
            # a distant light shines along its -Z axis: tilt it from straight down, then turn it about Z
            rot=(
                math.cos(0.5 * SUN_AZIMUTH) * math.sin(0.5 * (0.5 * math.pi - SUN_ELEVATION)),
                math.sin(0.5 * SUN_AZIMUTH) * math.sin(0.5 * (0.5 * math.pi - SUN_ELEVATION)),
                math.sin(0.5 * SUN_AZIMUTH) * math.cos(0.5 * (0.5 * math.pi - SUN_ELEVATION)),
                math.cos(0.5 * SUN_AZIMUTH) * math.cos(0.5 * (0.5 * math.pi - SUN_ELEVATION)),
            )
        ),
    )
