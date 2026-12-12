# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from isaaclab_newton.physics import MJWarpSolverCfg, MPMSolverCfg, NewtonCfg, NewtonCollisionPipelineCfg, NewtonShapeCfg
from isaaclab_newton.physics.coupling import CouplerEntryCfg, CouplerProxyCfg, CouplerProxyMappingCfg

from isaaclab.utils import configclass

from .scene_cfg import VOXEL_SIZE

ROVER_ENTRY = "rover"
"""Name of the coupled solver's entry that steps the rover."""
SOIL_ENTRY = "soil"
"""Name of the coupled solver's entry that steps the soil."""
ACTIVE_CELLS_PER_ENV = 1 << 17
"""MPM grid cells reserved for the soil pool of one environment. Memory and step time grow with it."""


@configclass
class BucketDrumRoverPhysicsCfg(NewtonCfg):
    """MJWarp for the rover and implicit MPM for the soil, coupled through the wheels and the drums."""

    solver_cfg: CouplerProxyCfg = CouplerProxyCfg(
        entries=[
            CouplerEntryCfg(
                name=ROVER_ENTRY,
                solver_cfg=MJWarpSolverCfg(
                    njmax=600,
                    nconmax=200,
                    cone="pyramidal",
                    impratio=1.0,
                    integrator="implicitfast",
                    use_mujoco_contacts=False,
                ),
                bodies=["{ENV_REGEX_NS}/Rover"],
                include_static_shapes=True,
                # the rover is stepped twice for every step of the soil
                substeps=2,
            ),
            CouplerEntryCfg(
                name=SOIL_ENTRY,
                solver_cfg=MPMSolverCfg(
                    voxel_size=VOXEL_SIZE,
                    max_iterations=25,
                    # A bounded sparse grid lets the step, with the pool's update in it, be captured as a CUDA
                    # graph. The environment configuration scales the bound with the number of environments.
                    grid_type="sparse",
                    max_active_cell_count=ACTIVE_CELLS_PER_ENV,
                    separate_worlds=True,
                ),
                all_particles=True,
                in_place=True,
            ),
        ],
        proxies=[
            CouplerProxyMappingCfg(
                source=ROVER_ENTRY,
                destination=SOIL_ENTRY,
                bodies=["{ENV_REGEX_NS}/Rover/wheel_.*", "{ENV_REGEX_NS}/Rover/drum_.*"],
                mode="lagged",
                # The soil's force is fed back at full strength. Under-relaxing it delays it, and the rover then
                # bounces higher on the soil with every landing.
                proxy_relaxation=1.0,
                collision_pipeline=None,
            )
        ],
        iterations=1,
    )
    # the soil presses on the rover through the coupled solver, not through particle contacts
    collision_cfg: NewtonCollisionPipelineCfg = NewtonCollisionPipelineCfg(soft_contact_max=0)
    default_shape_cfg: NewtonShapeCfg = NewtonShapeCfg(margin=0.0, ke=160000.0, kd=1100.0)
    num_substeps: int = 1
