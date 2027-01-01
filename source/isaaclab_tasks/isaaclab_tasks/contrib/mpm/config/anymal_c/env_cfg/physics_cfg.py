# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from isaaclab_newton.physics import MJWarpSolverCfg, MPMSolverCfg, NewtonCfg, NewtonCollisionPipelineCfg, NewtonShapeCfg
from isaaclab_newton.physics.coupling import CouplerEntryCfg, CouplerProxyCfg, CouplerProxyMappingCfg

from isaaclab.utils import configclass

from .scene_cfg import VOXEL_SIZE

ROBOT_ENTRY = "robot"
"""Name of the coupled solver's entry that steps the robot."""
SNOW_ENTRY = "snow"
"""Name of the coupled solver's entry that steps the snow."""
ACTIVE_CELLS_PER_ENV = 10240
"""MPM grid cells reserved for the snow pool of one environment. Memory and step time grow with it."""
LOWER_NODES_PER_ENV = 32
"""Lower nodes of the sparse grid reserved for one environment. A lower node spans about 5 m, and the snow of a
pool on rough terrain, with what the floor under the terrain has caught, spans a few of them."""
UPPER_NODES_PER_ENV = 4
"""Upper nodes of the sparse grid reserved for one environment."""


@configclass
class AnymalCMPMPhysicsCfg(NewtonCfg):
    """MJWarp for the robot and implicit MPM for the snow, coupled through the robot's feet."""

    solver_cfg: CouplerProxyCfg = CouplerProxyCfg(
        entries=[
            CouplerEntryCfg(
                name=ROBOT_ENTRY,
                # the settings of the rigid rough task; the flat task changes them to those of the rigid flat task
                solver_cfg=MJWarpSolverCfg(
                    njmax=1000,
                    nconmax=300,
                    cone="pyramidal",
                    impratio=1.0,
                    integrator="implicitfast",
                    use_mujoco_contacts=False,
                ),
                bodies=["{ENV_REGEX_NS}/Robot"],
                include_static_shapes=True,
                # the robot is stepped twice for every step of the snow, at the rate of the rigid tasks
                substeps=2,
            ),
            CouplerEntryCfg(
                name=SNOW_ENTRY,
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
                source=ROBOT_ENTRY,
                destination=SNOW_ENTRY,
                bodies=["{ENV_REGEX_NS}/Robot/.*FOOT"],
                mode="lagged",
                # the force of the snow on the feet is under-relaxed; at full strength the robot falls
                proxy_relaxation=0.1,
                collision_pipeline=None,
            )
        ],
        iterations=1,
    )
    # the snow presses on the feet through the coupled solver, not through particle contacts
    collision_cfg: NewtonCollisionPipelineCfg = NewtonCollisionPipelineCfg(
        max_triangle_pairs=2_500_000, soft_contact_max=0
    )
    default_shape_cfg: NewtonShapeCfg = NewtonShapeCfg(margin=0.0, ke=160000.0, kd=1100.0)
    num_substeps: int = 1
