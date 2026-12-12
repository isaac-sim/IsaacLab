# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The Newton cloner applies authored collision roles to the imported shapes."""

import newton
from isaaclab_newton.cloner.newton_clone_utils import build_source_builders
from isaaclab_newton.sim.schemas import NewtonCollisionRolesCfg
from newton import ShapeFlags

from pxr import Usd, UsdGeom, UsdPhysics

from isaaclab.sim.schemas import apply_collision_properties


def test_authored_collision_roles_narrow_imported_shape_flags():
    """Each authored role clears only its own flag; unset roles keep Newton's import."""
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    path = "/World/Cup"
    UsdPhysics.RigidBodyAPI.Apply(UsdGeom.Xform.Define(stage, path).GetPrim())
    for name in ("bowl", "proxy", "plain"):
        UsdPhysics.CollisionAPI.Apply(UsdGeom.Cube.Define(stage, f"{path}/{name}").GetPrim())
    apply_collision_properties(f"{path}/bowl", [NewtonCollisionRolesCfg(collide_shapes=False)], stage=stage)
    apply_collision_properties(f"{path}/proxy", [NewtonCollisionRolesCfg(collide_particles=False)], stage=stage)

    builder = build_source_builders(stage, [path], newton.ModelBuilder, [])[path]
    flags = dict(zip(builder.shape_label, builder.shape_flags, strict=True))
    roles = ShapeFlags.COLLIDE_SHAPES | ShapeFlags.COLLIDE_PARTICLES
    assert flags[f"{path}/bowl"] & roles == ShapeFlags.COLLIDE_PARTICLES
    assert flags[f"{path}/proxy"] & roles == ShapeFlags.COLLIDE_SHAPES
    assert flags[f"{path}/plain"] & roles == roles
