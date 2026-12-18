# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Simulation and collision shapes for Newton contact sensor tests."""

from enum import Enum
from functools import partial

import pytest
from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg
from isaaclab_ov.sim.schemas import PhysxRigidBodyCfg

import isaaclab.sim as sim_utils
from isaaclab.assets import RigidObjectCfg
from isaaclab.sim import SimulationCfg

##
# Newton Configuration
##


def make_sim_cfg(
    use_mujoco_contacts: bool = False, device: str = "cuda:0", gravity: tuple = (0.0, 0.0, -9.81)
) -> SimulationCfg:
    """Create simulation configuration with specified collision pipeline.

    Args:
        use_mujoco_contacts: If True, use MuJoCo contact pipeline. If False, use Newton contact pipeline.
        device: Device to run simulation on ("cuda:0" or "cpu").
        gravity: Gravity vector (x, y, z).

    Returns:
        SimulationCfg configured for the specified collision pipeline.
    """
    solver_cfg = MJWarpSolverCfg(
        njmax=200,
        ls_iterations=20,
        cone="elliptic",
        integrator="implicitfast",
        use_mujoco_contacts=use_mujoco_contacts,
    )

    newton_cfg = NewtonCfg(
        solver_cfg=solver_cfg,
        num_substeps=1,
        use_cuda_graph=False,
    )

    return SimulationCfg(
        dt=1.0 / 120.0,
        device=device,
        gravity=gravity,
        create_stage_in_memory=False,
        physics=newton_cfg,
    )


COLLISION_PIPELINES = [
    pytest.param(False, id="newton_contacts"),
    pytest.param(True, id="mujoco_contacts"),
]


##
# Shape Types
##


class ShapeType(Enum):
    """Spawner, horizontal half-extent and total height for each contact test shape."""

    SPHERE = partial(sim_utils.SphereCfg, radius=0.25), 0.25, 0.5
    BOX = partial(sim_utils.CuboidCfg, size=(0.5, 0.5, 0.5)), 0.25, 0.5
    CAPSULE = partial(sim_utils.CapsuleCfg, radius=0.15, height=0.3, axis="Z"), 0.15, 0.6
    CYLINDER = partial(sim_utils.CylinderCfg, radius=0.2, height=0.4, axis="Z"), 0.2, 0.4
    MESH_SPHERE = partial(sim_utils.MeshSphereCfg, radius=0.25), 0.25, 0.5
    MESH_BOX = partial(sim_utils.MeshCuboidCfg, size=(0.5, 0.5, 0.5)), 0.25, 0.5
    MESH_CAPSULE = partial(sim_utils.MeshCapsuleCfg, radius=0.15, height=0.3, axis="Z"), 0.15, 0.6
    MESH_CYLINDER = partial(sim_utils.MeshCylinderCfg, radius=0.2, height=0.4, axis="Z"), 0.2, 0.4

    def __init__(self, spawner, extent: float, height: float):
        self.spawner = spawner
        self.extent = extent
        self.height = height


def create_shape_cfg(shape_type: ShapeType, prim_path: str, pos: tuple, disable_gravity: bool) -> RigidObjectCfg:
    """Create a rigid body with contact sensing enabled."""
    return RigidObjectCfg(
        prim_path=prim_path,
        spawn=shape_type.spawner(
            rigid_props=[PhysxRigidBodyCfg(disable_gravity=disable_gravity, linear_damping=0.0, angular_damping=0.0)],
            collision_props=[sim_utils.UsdPhysicsCollisionCfg(collision_enabled=True)],
            mass_props=[sim_utils.MassCfg(mass=1.0)],
            activate_contact_sensors=True,
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=pos),
    )


def perform_sim_step(sim, scene, dt: float):
    """Perform a single simulation step and update scene."""
    scene.write_data_to_sim()
    sim.step(visualize=True)
    scene.update(dt=dt)
