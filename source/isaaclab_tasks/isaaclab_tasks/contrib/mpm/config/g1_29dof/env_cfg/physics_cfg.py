# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from isaaclab_newton.physics import MJWarpSolverCfg, MPMSolverCfg, NewtonCfg, NewtonCollisionPipelineCfg, NewtonShapeCfg
from isaaclab_newton.physics.coupling import CouplerEntryCfg, CouplerProxyCfg, CouplerProxyMappingCfg

from isaaclab.utils import configclass

from isaaclab_tasks.utils import preset

from .scene_cfg import VOXEL_SIZE

ROBOT_ENTRY = "robot"
"""Name of the coupled solver's entry that steps the robot."""

PARTICLE_ENTRY = "particle"
"""Name of the coupled solver's entry that steps the sand."""


@configclass
class PhysicsCfg(NewtonCfg):
    """MJWarp for the robot and implicit MPM for the sand, coupled through the robot's feet."""

    solver_cfg: CouplerProxyCfg = CouplerProxyCfg(
        entries=[
            CouplerEntryCfg(
                name=ROBOT_ENTRY,
                solver_cfg=MJWarpSolverCfg(
                    njmax=1000,
                    nconmax=300,
                    iterations=100,
                    cone="pyramidal",
                    impratio=1.0,
                    integrator="implicitfast",
                    use_mujoco_contacts=False,
                ),
                bodies=["{ENV_REGEX_NS}/Robot"],
                include_static_shapes=True,
                # the robot is stepped twice for every step of the sand
                substeps=2,
            ),
            CouplerEntryCfg(
                name=PARTICLE_ENTRY,
                solver_cfg=MPMSolverCfg(
                    voxel_size=VOXEL_SIZE,
                    max_iterations=25,
                    # The streaming helper requires a grid contact basis.
                    collider_basis=preset(default="S2", full="pic27"),
                    # A bounded sparse grid lets the step be captured as a CUDA graph. The environment
                    # configuration sets the bound from the particle box and the number of environments.
                    grid_type="sparse",
                    separate_worlds=True,
                ),
                all_particles=True,
                in_place=True,
            ),
        ],
        proxies=[
            CouplerProxyMappingCfg(
                source=ROBOT_ENTRY,
                destination=PARTICLE_ENTRY,
                bodies=["{ENV_REGEX_NS}/Robot/.*_ankle_roll_link"],
                mode="lagged",
                # the force of the sand on the feet is fed back at full strength
                proxy_relaxation=1.0,
                collision_pipeline=None,
            )
        ],
        iterations=1,
    )
    # the sand presses on the feet through the coupled solver, not through particle contacts
    collision_cfg: NewtonCollisionPipelineCfg = NewtonCollisionPipelineCfg(soft_contact_max=0)
    default_shape_cfg: NewtonShapeCfg = NewtonShapeCfg(margin=0.0, ke=160000.0, kd=1100.0)
    num_substeps: int = 1
