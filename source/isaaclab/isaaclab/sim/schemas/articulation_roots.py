# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Preparation of articulation root joints for the PhysX parser."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pxr import Usd

    from isaaclab.assets import ArticulationCfg

_JOINT_AXES = ("transX", "transY", "transZ", "rotX", "rotY", "rotZ")


def normalize_spawned_articulation_roots(cfg: ArticulationCfg, prim: Usd.Prim | None, stage: Usd.Stage) -> None:
    """Run :func:`normalize_physx_articulation_roots` once on each prim the asset's spawner authored.

    A scene copies each of them to every environment afterwards, so its copies need no pass of their own. Outside a
    scene, the spawner has already copied its prim to every parent the asset's path matches, so each copy gets one.
    """
    from isaaclab.sim.spawners.wrappers import MultiAssetSpawnerCfg, MultiUsdFileCfg  # noqa: PLC0415
    from isaaclab.sim.utils.queries import find_matching_prims  # noqa: PLC0415

    spawn = cfg.spawn
    several = isinstance(spawn, (MultiAssetSpawnerCfg, MultiUsdFileCfg))
    if several and spawn.spawn_paths is not None:
        sources = [stage.GetPrimAtPath(path) for path in spawn.spawn_paths if path is not None]
    elif spawn is not None and not several and spawn.spawn_path is not None:
        sources = [prim]
    else:  # no spawner, or a spawner outside a scene
        sources = find_matching_prims(cfg.prim_path, stage=stage)
    for source in sources:
        normalize_physx_articulation_roots(source)


def normalize_physx_articulation_roots(asset_prim: Usd.Prim) -> None:
    """Make the PhysX parser load the asset's root joints as Isaac Lab defines them, or raise if it cannot.

    A root joint is an enabled joint, not excluded from articulations, that links an enabled, non-kinematic rigid
    body on exactly one side: the PhysX parser treats any other side as the world. A fixed root joint whose body
    carries the articulation root schema has the schema moved onto the joint, where the parser fixes the base.

    Raises:
        ValueError: If the PhysX parser would load a root joint differently and the stage cannot be changed to match.
    """
    from pxr import Usd, UsdPhysics  # noqa: PLC0415

    from isaaclab.physics import PhysicsManager  # noqa: PLC0415
    from isaaclab.sim.utils.queries import get_first_matching_ancestor_prim  # noqa: PLC0415

    stage = asset_prim.GetStage()
    # moved after the traversal, which a schema change would invalidate; once per body
    schemas_to_move = {}
    for prim in Usd.PrimRange(asset_prim):
        if not prim.IsA(UsdPhysics.Joint):
            continue
        joint = UsdPhysics.Joint(prim)
        if not joint.GetJointEnabledAttr().Get() or joint.GetExcludeFromArticulationAttr().Get():
            continue
        # the rigid body each side attaches, or None for the world, and whether PhysX links it: a disabled or
        # kinematic body counts as the world
        bodies, links = [], []
        for rel in (joint.GetBody0Rel(), joint.GetBody1Rel()):
            targets = rel.GetTargets()
            is_body = targets and stage.GetPrimAtPath(targets[0])
            body = (
                get_first_matching_ancestor_prim(targets[0], lambda p: p.HasAPI(UsdPhysics.RigidBodyAPI), stage=stage)
                if is_body
                else None
            )
            rigid = UsdPhysics.RigidBodyAPI(body) if body else None
            bodies.append(body)
            links.append(
                bool(rigid and rigid.GetRigidBodyEnabledAttr().Get() and not rigid.GetKinematicEnabledAttr().Get())
            )
        if links[0] == links[1]:
            continue
        side = 0 if links[0] else 1
        if prim.GetTypeName() == "PhysicsJoint":
            # a generic joint frees the axes whose limit has lower < upper, as Newton imports it
            limits = [UsdPhysics.LimitAPI(prim, axis) for axis in _JOINT_AXES if prim.HasAPI(UsdPhysics.LimitAPI, axis)]
            has_dofs = any(limit.GetLowAttr().Get() < limit.GetHighAttr().Get() for limit in limits)
        else:
            has_dofs = not prim.IsA(UsdPhysics.FixedJoint)
        position = (joint.GetLocalPos1Attr() if side else joint.GetLocalPos0Attr()).Get()
        rotation = (joint.GetLocalRot1Attr() if side else joint.GetLocalRot0Attr()).Get()
        has_frame = (position is not None and position.GetLength() > 1e-6) or (
            rotation is not None and abs(abs(rotation.GetReal()) - 1.0) > 1e-6
        )
        if bodies[1 - side] is not None:
            problem = (
                f"attaches '{bodies[1 - side].GetPath()}' on the world side, a disabled or kinematic body that the"
                " PhysX parser treats as the world while Newton loads it as a body. Attach the joint to the world"
            )
        elif has_dofs:
            problem = (
                "has degrees of freedom, which a PhysX articulation cannot keep. Attach a base body to the world with"
                " a fixed joint and connect it through this joint, as Isaac Lab's cartpole does with its rail"
            )
        elif has_frame:
            problem = (
                "has a frame on the articulation side, which the PhysX parser ignores. Move that offset into the"
                " joint's world-side frame, and author the base at that frame"
            )
        else:
            if bodies[side].HasAPI(UsdPhysics.ArticulationRootAPI):
                # on the body, the parser keeps the base floating and the joint outside the articulation
                schemas_to_move.setdefault(bodies[side].GetPath(), (bodies[side], prim))
            continue
        raise ValueError(f"Root joint '{prim.GetPath()}' {problem}.")
    for body, prim in schemas_to_move.values():
        try:
            PhysicsManager.relocate_articulation_root(
                body, companion_schema="PhysxArticulationAPI", companion_namespace="physxArticulation", new_root=prim
            )
        except RuntimeError as error:
            raise ValueError(
                f"Root joint '{prim.GetPath()}' attaches '{body.GetPath()}', which carries the articulation root"
                f" schema, and the schema cannot move onto the joint: {error} Move it there, or exclude the joint"
                " from the articulation."
            ) from error
