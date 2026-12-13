# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""USD layouts: the rigid bodies of a USD file, and how its randomization contract varies them, as a task part.

Body poses that the contract's solver writes become shared reset states, solved once and cached; masses it writes are
drawn per world at startup; any other change is reported and left as authored::

    task = mdp2.compose(usd_layout("kitchen.usda"), mdp2.rename(REACH, object="Mug"))
"""

from __future__ import annotations

import functools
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

from isaaclab.assets import AssetBaseCfg, RigidObjectCfg
from isaaclab.sim import UsdFileCfg

from . import mdp
from .config import Entity, Event, EventMode, TaskCfg
from .eager import TermContext
from .terms import State, Term

logger = logging.getLogger(__name__)

CACHE_DIR = Path.home() / ".cache" / "isaaclab" / "usd_layouts"
"""Where solved layouts are cached."""


def usd_layout(
    usd_path: str,
    *,
    prim_path: str = "{ENV_REGEX_NS}/Layout",
    num_layouts: int = 64,
    seed: int = 0,
    cache_dir: str | None = None,
) -> TaskCfg:
    """Return a task part with the file, an entity per rigid body named by its path, and its contract's events."""
    stage, root, bodies = _read(usd_path)
    entities: dict[str, Any] = {"layout_file": AssetBaseCfg(prim_path=prim_path, spawn=UsdFileCfg(usd_path=usd_path))}
    for name, path in bodies.items():
        entities[name] = RigidObjectCfg(prim_path=prim_path + path[len(root) :], spawn=None)
    if not bodies:
        return TaskCfg(entities=entities)
    outputs = {}
    for name in bodies:
        outputs |= {f"{name}_pose": Entity(name).root_link_pose_w, f"{name}_velocity": Entity(name).root_com_vel_w}
    source = SolvedLayouts(usd_path, num_layouts, seed, cache_dir)
    events = {
        "layout": Event(
            mdp.reset_to_states,
            inputs={"env_origins": Entity("scene").env_origins},
            outputs=outputs,
            params={"source": source, "shared": True},
        )
    }
    if _has_contract(stage):
        events |= _mass_events(usd_path, bodies, seed)
    return TaskCfg(events=events, entities=entities)


@dataclass
class SolvedLayouts:
    """Reset-state source: the bodies' poses in layouts solved from the contract, or as authored without one."""

    usd_path: str
    num_layouts: int = 64
    seed: int = 0
    cache_dir: str | None = None

    def __call__(self, ctx: TermContext, groups: torch.Tensor | None) -> dict[str, torch.Tensor]:
        poses = torch.from_numpy(self.poses()).to(ctx.rng.device)
        states = {}
        for k, name in enumerate(_read(self.usd_path)[2]):
            states[f"{name}_pose"] = poses[:, k]
            states[f"{name}_velocity"] = torch.zeros(len(poses), 6, device=poses.device)
        return states

    def poses(self) -> np.ndarray:
        """Return ``(layouts, bodies, 7)`` poses, as position and quaternion xyzw, relative to the default prim."""
        stage, root, bodies = _read(self.usd_path)
        if not _has_contract(stage):
            return _poses(stage, root, bodies)[None]
        import usd_randomizer

        rc, contract = _contract(stage)
        inputs = [rc.contract_digest(contract), rc.nominal_digest(stage), usd_randomizer.__version__]
        key = hashlib.blake2b(json.dumps([*inputs, self.num_layouts, self.seed]).encode(), digest_size=8).hexdigest()
        path = Path(self.cache_dir or CACHE_DIR) / f"{Path(self.usd_path).stem}-{key}.npz"
        if not path.exists():
            poses, ignored = _solve(self.usd_path, self.num_layouts, self.seed)
            path.parent.mkdir(parents=True, exist_ok=True)
            partial = path.with_suffix(f".{os.getpid()}.npz")  # Moved into place whole, for concurrent processes
            np.savez(partial, poses=poses, ignored=json.dumps(ignored))
            os.replace(partial, path)
        with np.load(path) as cached:
            for operator, change in json.loads(str(cached["ignored"])).items():
                logger.warning("%s: its %s is not replayed; the worlds keep the authored scene.", operator, change)
            return cached["poses"]


def _read(usd_path: str) -> tuple[Usd.Stage, str, dict[str, str]]:
    """Return the stage, its default prim's path, and its rigid bodies' paths by entity name."""
    stage = Usd.Stage.Open(str(usd_path))
    root = stage.GetDefaultPrim()
    if not root or UsdGeom.GetStageUpAxis(stage) != UsdGeom.Tokens.z or UsdGeom.GetStageMetersPerUnit(stage) != 1:
        raise ValueError(f"{usd_path} needs a default prim, Z up and meters.")
    root_path, bodies = root.GetPath().pathString, {}
    prims = iter(Usd.PrimRange(root))
    for prim in prims:
        path = prim.GetPath().pathString
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            name = path[len(root_path) + 1 :].replace("/", "_")
            if name in bodies:
                raise ValueError(f"{path} and {bodies[name]} of {usd_path} both name the entity '{name}'.")
            bodies[name] = path
        if prim.HasAPI(UsdPhysics.RigidBodyAPI) or prim.HasAPI(UsdPhysics.ArticulationRootAPI):
            prims.PruneChildren()
    return stage, root_path, bodies


def _has_contract(stage: Usd.Stage) -> bool:
    return any(prim.HasAttribute("randomization:version") for prim in stage.Traverse())


def _contract(stage: Usd.Stage) -> tuple[Any, Any]:
    """Return the contract package and the stage's one contract, read with the default prim as world template."""
    from usd_randomizer import contract as rc

    contracts = rc.read(stage, context=_context(rc, stage))
    if len(contracts) != 1 or not contracts[0].ok:
        raise ValueError(f"Expected one valid randomization contract, got {[c.errors for c in contracts]}.")
    return rc, contracts[0]


def _context(rc: Any, stage: Usd.Stage) -> Any:
    return rc.Context(stage.GetDefaultPrim().GetPath().pathString)


def _poses(stage: Usd.Stage, root: str, bodies: dict[str, str]) -> np.ndarray:
    """Return the ``(bodies, 7)`` poses of ``bodies`` relative to ``root``."""
    time = Usd.TimeCode.Default()
    to_root = UsdGeom.Xformable(stage.GetPrimAtPath(root)).ComputeLocalToWorldTransform(time).GetInverse()
    poses = []
    for path in bodies.values():
        world = UsdGeom.Xformable(stage.GetPrimAtPath(path)).ComputeLocalToWorldTransform(time)
        matrix = (world * to_root).RemoveScaleShear()
        quat = matrix.ExtractRotationQuat()
        poses.append([*matrix.ExtractTranslation(), *quat.GetImaginary(), quat.GetReal()])
    return np.array(poses, dtype=np.float32)


def _solve(usd_path: str, num_layouts: int, seed: int) -> tuple[np.ndarray, dict[str, str]]:
    """Return the poses of ``num_layouts`` verified samples, and the changes they make that are not replayed."""
    from usd_randomizer.solver import Solver

    stage, root, bodies = _read(usd_path)
    rc, contract = _contract(stage)
    solver = Solver(contract, stage, context=_context(rc, stage))
    posed = Usd.Stage.Open(str(usd_path))  # Each sample is applied in its session layer
    posed.SetEditTarget(posed.GetSessionLayer())
    poses, ignored = [], {}
    logger.info("Solving %d layouts of %s.", num_layouts, usd_path)
    for offset in range(4 * num_layouts):
        sample = solver.sample(rc.Request(seed=seed + offset))
        if sample.status != "verified":
            continue
        for change in sample.changes:
            replayed = change.kind == "transform" or (change.kind, change.name) == ("attribute", "physics:mass")
            if not replayed or change.path not in bodies.values():
                ignored.setdefault(change.operator, f"{change.kind} {change.name} of {change.path}")
        posed.GetSessionLayer().Clear()
        rc.apply(posed, sample.changes)
        poses.append(_poses(posed, root, bodies))
        if len(poses) == num_layouts:
            return np.stack(poses), ignored
    raise RuntimeError(f"Only {len(poses)} of {4 * num_layouts} samples of {usd_path} were verified.")


def _mass_events(usd_path: str, bodies: dict[str, str], seed: int) -> dict[str, Event]:
    """Return a startup event per body that a contract's mass operator draws, and warn about those not run."""
    stage = Usd.Stage.Open(str(usd_path))
    rc, contract = _contract(stage)
    sampler = rc.Sampler(contract, stage, context=_context(rc, stage))
    names = {path: name for name, path in bodies.items()}
    events = {}
    for node in contract.operators:
        if node.type != "attribute" or node.value("attribute") != "physics:mass":
            continue
        targets, distribution = sampler.targets(node), node.first("distribution")
        unsupported = node.value("values") is not None or node.value("normalize") not in (None, "none")
        if distribution is None or unsupported or node.edge("gate") is not None or not set(targets) <= names.keys():
            logger.warning("%s: not run; the worlds keep the authored mass.", node.path)
            continue
        params = {"usd_path": usd_path, "distribution": distribution, "mode": node.value("mode"), "seed": seed}
        for target in targets:
            events[f"layout_{node.id}_{names[target]}"] = Event(
                draw_body_mass,
                mode=EventMode.STARTUP,
                inputs={"asset": Entity(names[target])},
                params=params | {"target": target},
            )
    return events


@functools.lru_cache(maxsize=4)
def _draws(usd_path: str, mtime: float, seed: int, num_worlds: int) -> tuple[Any, Any]:
    """Return the contract's sampler over ``num_worlds`` and its draws, which a layout's mass events share."""
    stage = Usd.Stage.Open(str(usd_path))
    rc, contract = _contract(stage)
    sampler = rc.Sampler(contract, stage, context=_context(rc, stage), envs=num_worlds)
    return sampler, sampler.draw(rc.Request(seed=seed))


def _init_mass(ctx: TermContext, *, usd_path: str, distribution: str, target: str, mode: str, seed: int) -> None:
    sampler, draws = _draws(usd_path, os.path.getmtime(usd_path), seed, ctx.num_worlds)
    identity = sampler.identity(target) if any(slot for slot, _ in sampler.slots(distribution)) else ""
    value = ctx.state["value"]
    drawn = value.new_tensor([float(draws.value(distribution, identity, env)) for env in range(ctx.num_worlds)])
    nominal = ctx.entity("asset").data.body_mass.torch[:, 0].to(value.device)
    if mode == "offset":
        drawn += nominal
    elif mode == "scale":
        drawn *= nominal
    value.copy_(drawn)


def _write_mass(mask: torch.Tensor, asset: Any, value: torch.Tensor) -> None:
    env_ids, body_ids = mask.nonzero().squeeze(-1), torch.zeros(1, dtype=torch.long, device=value.device)
    old, new = asset.data.body_mass.torch[env_ids][:, body_ids], value[env_ids, None].clamp(min=1e-6)
    asset.set_masses_index(masses=new, body_ids=body_ids, env_ids=env_ids)
    inertia = asset.data.body_inertia.torch[env_ids][:, body_ids] * (new / old)[..., None]  # Uniform density
    asset.set_inertias_index(inertias=inertia, body_ids=body_ids, env_ids=env_ids)


draw_body_mass = Term(torch=_write_mass, init=_init_mass, state={"value": State(persistent=True)}, capturable=False)
"""Set a body's mass in each world to the contract's draw for that world, at startup."""
