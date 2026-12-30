# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""USD layouts: the rigid bodies and articulations of a USD file, and how its randomization contract varies them, as a
task part.

Body poses and joint positions that the contract's solver writes become shared reset states, solved once and cached;
masses it writes are drawn per world at startup; any other change is reported and left as authored::

    task = mdp2.compose(usd_layout("kitchen.usda"), mdp2.rename(REACH, object="Mug"))
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from pxr import Usd, UsdGeom, UsdPhysics

from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCfg
from isaaclab.sim import UsdFileCfg

from . import mdp
from .config import Entity, Event, EventMode, TaskCfg
from .eager import TermContext
from .terms import Term

logger = logging.getLogger(__name__)

CACHE_DIR = Path.home() / ".cache" / "isaaclab" / "usd_layouts"
"""Where solved layouts are cached."""


def usd_layout(usd_path: str, *, num_layouts: int = 64, seed: int = 0) -> TaskCfg:
    """Return a task part with the file, an entity per rigid body or articulation named by its path, and its events.

    An articulation is a prim with the articulation root API above revolute or prismatic joints. Its entity resets its
    root pose and the positions of those joints, which the contract varies with ``state:<dof>:physics:position``.
    """
    stage, root, bodies, joints = _read(usd_path)
    prim_path = "{ENV_REGEX_NS}/Layout"
    entities: dict[str, Any] = {"layout_file": AssetBaseCfg(prim_path=prim_path, spawn=UsdFileCfg(usd_path=usd_path))}
    outputs = {}
    for name, path in bodies.items():
        entity, body_path = Entity(name), prim_path + path[len(root) :]
        outputs |= {f"{name}_pose": entity.root_link_pose_w, f"{name}_velocity": entity.root_com_vel_w}
        if name in joints:
            entities[name] = ArticulationCfg(prim_path=body_path, spawn=None, actuators={})
            outputs |= {f"{name}_joint_pos": entity.joint_pos, f"{name}_joint_vel": entity.joint_vel}
        else:
            entities[name] = RigidObjectCfg(prim_path=body_path, spawn=None)
    if not bodies:
        return TaskCfg(entities=entities)
    events = {
        "layout": Event(
            mdp.reset_to_states,
            inputs={"env_origins": Entity("scene").env_origins},
            outputs=outputs,
            params={"source": SolvedLayouts(usd_path, num_layouts, seed), "shared": True},
        )
    }
    if _has_contract(stage):
        events["layout_masses"] = Event(
            draw_masses,
            mode=EventMode.STARTUP,
            inputs={f"{name}_asset": Entity(name) for name in bodies},
            params={"usd_path": usd_path, "seed": seed},
        )
    return TaskCfg(events=events, entities=entities)


@dataclass
class SolvedLayouts:
    """Reset-state source: the poses and joint positions in layouts solved from the contract, or as authored."""

    usd_path: str
    num_layouts: int = 64
    seed: int = 0

    def __call__(self, ctx: TermContext, groups: torch.Tensor | None) -> dict[str, torch.Tensor]:
        bank = {name: torch.from_numpy(values).to(ctx.rng.device) for name, values in self.bank().items()}
        _, _, bodies, joints = _read(self.usd_path)
        states = {}
        for name in bodies:
            states[f"{name}_pose"] = pose = bank[f"{name}_pose"]
            states[f"{name}_velocity"] = pose.new_zeros(len(pose), 6)
            if name in joints:
                asset = ctx.entity(f"{name}_joint_pos")
                # Joints the file does not pose, such as ones of another type, keep the asset's default position.
                joint_pos = asset.data.default_joint_pos.torch[0].to(pose.device).repeat(len(pose), 1)
                for k, joint in enumerate(joints[name]):
                    if joint in asset.joint_names:
                        joint_pos[:, asset.joint_names.index(joint)] = bank[f"{name}_joint_pos"][:, k]
                states |= {f"{name}_joint_pos": joint_pos, f"{name}_joint_vel": torch.zeros_like(joint_pos)}
        return states

    def bank(self) -> dict[str, np.ndarray]:
        """Return the layouts, one per row: ``<entity>_pose``, the position [m] and quaternion xyzw of the root relative
        to the default prim, and for articulations ``<entity>_joint_pos`` [m or rad, depending on joint type], in the
        order of the file's joints."""
        layout = _read(self.usd_path)
        stage = layout[0]
        if not _has_contract(stage):
            return {name: values[None] for name, values in _states(*layout).items()}
        import usd_randomizer

        rc, contract, _ = _contract(stage)
        inputs = [rc.contract_digest(contract), rc.nominal_digest(stage), usd_randomizer.__version__, "states"]
        key = hashlib.blake2b(json.dumps([*inputs, self.num_layouts, self.seed]).encode(), digest_size=8).hexdigest()
        path = CACHE_DIR / f"{Path(self.usd_path).stem}-{key}.npz"
        if not path.exists():
            bank, ignored = _solve(self.usd_path, self.num_layouts, self.seed)
            path.parent.mkdir(parents=True, exist_ok=True)
            partial = path.with_suffix(f".{os.getpid()}.npz")  # Moved into place whole, for concurrent processes
            np.savez(partial, **bank, ignored=json.dumps(ignored))
            os.replace(partial, path)
        with np.load(path) as cached:
            bank = dict(cached)
        for operator, change in json.loads(str(bank.pop("ignored"))).items():
            logger.warning("%s: its %s is not replayed; the worlds keep the authored scene.", operator, change)
        return bank


_STATE_DOFS = {"PhysicsRevoluteJoint": "angular", "PhysicsPrismaticJoint": "linear"}


def _read(usd_path: str) -> tuple[Usd.Stage, str, dict[str, str], dict[str, dict[str, str]]]:
    """Return the stage, its default prim's path, the paths of its rigid bodies and articulations by entity name, and
    the paths of the revolute and prismatic joints of each articulation by joint name."""
    stage = Usd.Stage.Open(str(usd_path))
    root = stage.GetDefaultPrim()
    if not root or UsdGeom.GetStageUpAxis(stage) != UsdGeom.Tokens.z or UsdGeom.GetStageMetersPerUnit(stage) != 1:
        raise ValueError(f"{usd_path} needs a default prim, Z up and meters.")
    root_path, bodies, joints = root.GetPath().pathString, {}, {}
    prims = iter(Usd.PrimRange(root))
    for prim in prims:
        rigid, articulated = prim.HasAPI(UsdPhysics.RigidBodyAPI), prim.HasAPI(UsdPhysics.ArticulationRootAPI)
        if not (rigid or articulated):
            continue
        prims.PruneChildren()
        movable = [p for p in Usd.PrimRange(prim) if p.GetTypeName() in _STATE_DOFS] if articulated else []
        if rigid or movable:
            path = prim.GetPath().pathString
            name = path[len(root_path) + 1 :].replace("/", "_")
            if name in bodies:
                raise ValueError(f"{path} and {bodies[name]} of {usd_path} both name the entity '{name}'.")
            bodies[name] = path
            if movable:
                joints[name] = {joint.GetName(): joint.GetPath().pathString for joint in movable}
    return stage, root_path, bodies, joints


def _joint_attribute(stage: Usd.Stage, path: str) -> str:
    """Return the name of the attribute that holds a joint's position."""
    return f"state:{_STATE_DOFS[stage.GetPrimAtPath(path).GetTypeName()]}:physics:position"


def _has_contract(stage: Usd.Stage) -> bool:
    return any(prim.HasAttribute("randomization:version") for prim in stage.Traverse())


def _contract(stage: Usd.Stage) -> tuple[Any, Any, Any]:
    """Return the contract package, the stage's one contract and its context, the default prim as world template."""
    from usd_randomizer import contract as rc

    context = rc.Context(stage.GetDefaultPrim().GetPath().pathString)
    contracts = rc.read(stage, context=context)
    if len(contracts) != 1 or not contracts[0].ok:
        raise ValueError(f"Expected one valid randomization contract, got {[c.errors for c in contracts]}.")
    return rc, contracts[0], context


def _root_link(stage: Usd.Stage, path: str) -> str:
    """Return the path of the body whose pose an entity's root pose is: the body itself, or an articulation's root
    link, its first rigid body that no joint from another of its bodies moves."""
    prim = stage.GetPrimAtPath(path)
    if not prim.HasAPI(UsdPhysics.ArticulationRootAPI) or prim.HasAPI(UsdPhysics.RigidBodyAPI):
        return path
    inside = list(Usd.PrimRange(prim))
    children = {
        target.pathString
        for joint in inside
        if joint.IsA(UsdPhysics.Joint) and UsdPhysics.Joint(joint).GetBody0Rel().GetTargets()
        for target in UsdPhysics.Joint(joint).GetBody1Rel().GetTargets()
    }
    for body in inside:
        if body.HasAPI(UsdPhysics.RigidBodyAPI) and body.GetPath().pathString not in children:
            return body.GetPath().pathString
    raise ValueError(f"The articulation {path} has no root link.")


def _states(
    stage: Usd.Stage, root: str, bodies: dict[str, str], joints: dict[str, dict[str, str]]
) -> dict[str, np.ndarray]:
    """Return one layout as ``stage`` holds it, see :meth:`SolvedLayouts.bank`."""
    time, states = Usd.TimeCode.Default(), {}
    to_root = UsdGeom.Xformable(stage.GetPrimAtPath(root)).ComputeLocalToWorldTransform(time).GetInverse()
    for name, path in bodies.items():
        world = UsdGeom.Xformable(stage.GetPrimAtPath(_root_link(stage, path))).ComputeLocalToWorldTransform(time)
        matrix = (world * to_root).RemoveScaleShear()
        quat = matrix.ExtractRotationQuat()
        pose = [*matrix.ExtractTranslation(), *quat.GetImaginary(), quat.GetReal()]
        states[f"{name}_pose"] = np.array(pose, dtype=np.float32)
    for name, paths in joints.items():
        positions = []
        for path in paths.values():
            attribute = _joint_attribute(stage, path)
            value = stage.GetPrimAtPath(path).GetAttribute(attribute).Get() or 0.0
            positions.append(np.deg2rad(value) if "angular" in attribute else value)  # USD states are in degrees
        states[f"{name}_joint_pos"] = np.array(positions, dtype=np.float32)
    return states


def _solve(usd_path: str, num_layouts: int, seed: int) -> tuple[dict[str, np.ndarray], dict[str, str]]:
    """Return the bank of ``num_layouts`` verified samples, and the changes they make that are not replayed."""
    from usd_randomizer.solver import Solver

    stage, root, bodies, joints = _read(usd_path)
    rc, contract, context = _contract(stage)
    solver = Solver(contract, stage, context=context)
    posed = Usd.Stage.Open(str(usd_path))  # Each sample is applied in its session layer
    posed.SetEditTarget(posed.GetSessionLayer())
    replayed = {(path, "physics:mass") for path in bodies.values()}
    replayed |= {(path, _joint_attribute(stage, path)) for paths in joints.values() for path in paths.values()}
    layouts, ignored = [], {}
    logger.info("Solving %d layouts of %s.", num_layouts, usd_path)
    for offset in range(4 * num_layouts):
        sample = solver.sample(rc.Request(seed=seed + offset))
        if sample.status != "verified":
            continue
        for change in sample.changes:
            posed_body = change.kind == "transform" and change.path in bodies.values()
            if not posed_body and (change.path, change.name) not in replayed:
                ignored.setdefault(change.operator, f"{change.kind} {change.name} of {change.path}")
        posed.GetSessionLayer().Clear()
        rc.apply(posed, sample.changes)
        layouts.append(_states(posed, root, bodies, joints))
        if len(layouts) == num_layouts:
            return {name: np.stack([layout[name] for layout in layouts]) for name in layouts[0]}, ignored
    raise RuntimeError(f"Only {len(layouts)} of {4 * num_layouts} samples of {usd_path} were verified.")


def _init_masses(ctx: TermContext, *, usd_path: str, seed: int) -> None:
    """Draw the bodies' masses in every world as the contract's mass operators do, and warn about those not run."""
    stage, _, bodies, _ = _read(usd_path)
    rc, contract, context = _contract(stage)
    sampler = rc.Sampler(contract, stage, context=context, envs=ctx.num_worlds)
    draws = sampler.draw(rc.Request(seed=seed))
    names = {path: name for name, path in bodies.items()}
    ctx.cache["masses"] = {}
    for node in contract.operators:
        if node.type != "attribute" or node.value("attribute") != "physics:mass":
            continue
        targets, distribution, mode = sampler.targets(node), node.first("distribution"), node.value("mode")
        unsupported = node.value("values") is not None or node.value("normalize") not in (None, "none")
        if distribution is None or unsupported or node.edge("gate") is not None or not set(targets) <= names.keys():
            logger.warning("%s: not run; the worlds keep the authored mass.", node.path)
            continue
        per_target = any(slot for slot, _ in sampler.slots(distribution))
        for target in targets:
            identity = sampler.identity(target) if per_target else ""
            asset = ctx.entity(f"{names[target]}_asset")
            nominal = asset.data.body_mass.torch[:, :1]
            drawn = nominal.new_tensor([[draws.value(distribution, identity, env)] for env in range(ctx.num_worlds)])
            mass = drawn + nominal if mode == "offset" else drawn * nominal if mode == "scale" else drawn
            ctx.cache["masses"][names[target]] = asset, mass.clamp(min=1e-6)


def _write_masses(mask: torch.Tensor, *, cache: dict[str, Any], **_: Any) -> None:
    """Set the first body of each asset to its drawn mass, with the inertia of the same density."""
    for asset, mass in cache["masses"].values():
        inertia = asset.data.body_inertia.torch[:, :1] * (mass / asset.data.body_mass.torch[:, :1])[..., None]
        asset.set_masses_index(masses=mass, body_ids=[0])
        asset.set_inertias_index(inertias=inertia, body_ids=[0])


draw_masses = Term(torch=_write_masses, init=_init_masses, capturable=False)
"""Set the masses of a layout's bodies in each world to the contract's draws for that world, at startup."""
