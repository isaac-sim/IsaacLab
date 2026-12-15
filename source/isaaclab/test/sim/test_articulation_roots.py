# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for the PhysX check of articulation root joints, on in-memory stages without Kit."""

import pytest

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg
from isaaclab.sim.schemas import (
    normalize_physx_articulation_roots,
    normalize_spawned_articulation_roots,
)

# Isaac Lab exposes optional schema plugins before USD builds its registry.
# isort: split
from pxr import Gf, Usd, UsdGeom, UsdPhysics


def _author_robot(
    root_joint: str | None, api: str, stage: Usd.Stage | None = None, path: str = "/World/Robot"
) -> Usd.Stage:
    """Author a robot at ``path`` with a base and a link hinged to it, attached to the world by ``root_joint``.

    Args:
        root_joint: ``"fixed"``, ``"prismatic"``, ``"d6_no_dof"`` (a generic joint whose one limit, on rotZ, has low >
            high), ``"d6_one_dof"`` (that limit with low < high), or None for no root joint.
        api: Where the articulation-root schema goes: ``"body"`` (the base), ``"joint"`` or ``"ancestor"``.
        stage: The stage to author on. Defaults to a new in-memory stage.
        path: The robot's prim path.
    """
    stage = stage or Usd.Stage.CreateInMemory()
    UsdGeom.Xform.Define(stage, "/World")
    robot = UsdGeom.Xform.Define(stage, path).GetPrim()
    for name in ("base", "link"):
        UsdPhysics.RigidBodyAPI.Apply(UsdGeom.Xform.Define(stage, f"{path}/{name}").GetPrim())
    hinge = UsdPhysics.RevoluteJoint.Define(stage, f"{path}/hinge")
    hinge.CreateBody0Rel().SetTargets([f"{path}/base"])
    hinge.CreateBody1Rel().SetTargets([f"{path}/link"])
    joint = None
    if root_joint is not None:
        joint_path = f"{path}/root_joint"
        if root_joint == "fixed":
            joint = UsdPhysics.FixedJoint.Define(stage, joint_path)
        elif root_joint == "prismatic":
            joint = UsdPhysics.PrismaticJoint.Define(stage, joint_path)
        else:
            joint = UsdPhysics.Joint.Define(stage, joint_path)
            limit = UsdPhysics.LimitAPI.Apply(joint.GetPrim(), "rotZ")
            # Newton frees only an axis whose limit has low < high; any other axis, one without a limit too, is locked
            limit.CreateLowAttr(-1.0 if root_joint == "d6_one_dof" else 1.0)
            limit.CreateHighAttr(0.0)
        # body0 names the asset prim, which is not a rigid body, so the joint attaches the base to the world
        joint.CreateBody0Rel().SetTargets([path])
        joint.CreateBody1Rel().SetTargets([f"{path}/base"])
    api_prim = {"body": f"{path}/base", "joint": f"{path}/root_joint", "ancestor": path}[api]
    UsdPhysics.ArticulationRootAPI.Apply(stage.GetPrimAtPath(api_prim))
    assert robot.IsValid()
    return stage


def _check(stage: Usd.Stage) -> None:
    normalize_physx_articulation_roots(stage.GetPrimAtPath("/World/Robot"))


@pytest.mark.parametrize(
    ("root_joint", "api"),
    [(None, "body"), ("fixed", "joint"), ("d6_no_dof", "ancestor")],
)
def test_physx_check_accepts_roots_physx_loads_as_defined(root_joint: str | None, api: str):
    """A floating base, or a root joint without DoFs with the schema on the joint or above the bodies, passes."""
    _check(_author_robot(root_joint, api))


@pytest.mark.parametrize("root_joint", ["prismatic", "d6_one_dof"])
def test_physx_check_rejects_a_root_joint_with_dofs(root_joint: str):
    """PhysX cannot keep a root joint's DoFs in an articulation, so one with DoFs is rejected."""
    with pytest.raises(ValueError, match="'/World/Robot/root_joint' has degrees of freedom"):
        _check(_author_robot(root_joint, "ancestor"))


def test_physx_check_rejects_a_frame_on_the_articulation_side():
    """The PhysX parser ignores a fixed root joint's frames; an offset goes in the world-side frame, at the base."""
    stage = _author_robot("fixed", "ancestor")
    joint = UsdPhysics.Joint(stage.GetPrimAtPath("/World/Robot/root_joint"))
    joint.CreateLocalPos0Attr(Gf.Vec3f(0.0, 0.0, 0.1))
    UsdGeom.Xform(stage.GetPrimAtPath("/World/Robot/base")).AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, 0.1))
    _check(stage)

    joint.CreateLocalRot1Attr(Gf.Quatf(0.0, 0.0, 0.0, 1.0))
    with pytest.raises(ValueError, match="'/World/Robot/root_joint' has a frame on the articulation side"):
        _check(stage)


def test_physx_check_rejects_a_base_away_from_the_world_side_frame():
    """Newton places a fixed base at its root joint's world-side frame, while PhysX keeps it where it is authored."""
    stage = _author_robot("fixed", "ancestor")
    joint = UsdPhysics.Joint(stage.GetPrimAtPath("/World/Robot/root_joint"))
    base = UsdGeom.Xform(stage.GetPrimAtPath("/World/Robot/base"))
    base.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, 0.1))
    base.AddRotateXOp().Set(180.0)
    # with no world-side prim and a zero frame, Newton keeps the authored base too
    joint.GetBody0Rel().ClearTargets(True)
    _check(stage)

    match = "'/World/Robot/root_joint' has its world-side frame away from the base"
    joint.CreateLocalPos0Attr(Gf.Vec3f(0.0, 0.0, 0.1))
    with pytest.raises(ValueError, match=match):
        _check(stage)
    joint.CreateLocalRot0Attr(Gf.Quatf(0.0, 1.0, 0.0, 0.0))
    _check(stage)

    # the frame is relative to a prim on the world side
    UsdGeom.Xform.Define(stage, "/World/mount").AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, 0.2))
    joint.GetBody0Rel().SetTargets(["/World/mount"])
    with pytest.raises(ValueError, match=match):
        _check(stage)


@pytest.mark.parametrize("rail_kind", ["kinematic", "disabled"])
def test_physx_check_rejects_a_root_joint_on_a_body_physx_treats_as_the_world(rail_kind: str):
    """PhysX treats a kinematic or disabled body as the world, but Newton loads it as a body."""
    stage = _author_robot("fixed", "ancestor")
    rail = UsdPhysics.RigidBodyAPI.Apply(UsdGeom.Xform.Define(stage, "/World/Robot/rail").GetPrim())
    UsdPhysics.Joint(stage.GetPrimAtPath("/World/Robot/root_joint")).GetBody0Rel().SetTargets(["/World/Robot/rail"])
    _check(stage)

    if rail_kind == "kinematic":
        rail.CreateKinematicEnabledAttr(True)
    else:
        rail.CreateRigidBodyEnabledAttr(False)
    with pytest.raises(ValueError, match="attaches '/World/Robot/rail' on the world side"):
        _check(stage)


def test_physx_normalize_moves_the_root_schema_off_a_world_jointed_body():
    """With the schema on the body, PhysX keeps the base floating, so the schema moves onto the fixed root joint."""
    stage = _author_robot("fixed", "body")
    base = stage.GetPrimAtPath("/World/Robot/base")
    joint = UsdPhysics.Joint(stage.GetPrimAtPath("/World/Robot/root_joint"))
    # an excluded or disabled joint is not a root joint, so the schema stays
    joint.CreateExcludeFromArticulationAttr(True)
    _check(stage)
    assert base.HasAPI(UsdPhysics.ArticulationRootAPI)
    joint.CreateExcludeFromArticulationAttr(False)
    joint.CreateJointEnabledAttr(False)
    _check(stage)
    assert base.HasAPI(UsdPhysics.ArticulationRootAPI)

    joint.CreateJointEnabledAttr(True)
    _check(stage)
    assert not base.HasAPI(UsdPhysics.ArticulationRootAPI)
    assert joint.GetPrim().HasAPI(UsdPhysics.ArticulationRootAPI)

    # a joint that already carries a root schema cannot take the body's
    UsdPhysics.ArticulationRootAPI.Apply(base)
    with pytest.raises(ValueError, match="'/World/Robot/base', which carries the articulation root schema"):
        _check(stage)


def test_spawned_check_covers_every_variant_source():
    """Each asset variant a scene spawns is a source of its own, so a bad root on any of them is rejected."""
    stage = _author_robot("fixed", "ancestor", path="/World/envs/env_0/Robot")
    _author_robot("prismatic", "ancestor", stage, path="/World/envs/env_1/Robot")
    spawn = sim_utils.MultiUsdFileCfg(usd_path=["a.usd", "b.usd"], spawn_paths=["/World/envs/env_0/Robot", None])
    cfg = ArticulationCfg(prim_path="/World/envs/env_.*/Robot", spawn=spawn)
    normalize_spawned_articulation_roots(cfg, stage.GetPrimAtPath("/World/envs/env_0/Robot"), stage)

    cfg.spawn.spawn_paths = ["/World/envs/env_0/Robot", "/World/envs/env_1/Robot"]
    with pytest.raises(ValueError, match="'/World/envs/env_1/Robot/root_joint' has degrees of freedom"):
        normalize_spawned_articulation_roots(cfg, stage.GetPrimAtPath("/World/envs/env_0/Robot"), stage)


def test_spawned_normalize_reaches_every_copy_outside_a_scene():
    """Outside a scene the spawner copies its prim to every matching parent before the asset normalizes it."""
    stage = _author_robot("fixed", "body", path="/World/envs/env_0/Robot")
    _author_robot("fixed", "body", stage, path="/World/envs/env_1/Robot")
    cfg = ArticulationCfg(prim_path="/World/envs/env_.*/Robot", spawn=sim_utils.UsdFileCfg(usd_path="robot.usd"))
    normalize_spawned_articulation_roots(cfg, stage.GetPrimAtPath("/World/envs/env_0/Robot"), stage)
    for env in ("env_0", "env_1"):
        assert stage.GetPrimAtPath(f"/World/envs/{env}/Robot/root_joint").HasAPI(UsdPhysics.ArticulationRootAPI)
