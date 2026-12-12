# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""USD layouts: the objects of a task, and how they vary, read from a USD file.

A layout is a USD file whose rigid bodies are objects that a task acts on, such as props on a table. It may hold a
randomization contract (``usd_randomizer.contract``) that states how they vary: where its operators place them, the
conditions that every layout keeps, such as resting on the table, apart, settled and stable, and the values of their
physical properties. :func:`usd_layout` returns the part of a task that brings the file into every world, with an
entity per rigid body, and runs its contract, to compose with the task that acts on the objects::

    layout = usd_layout("tabletop.usda")  # Entities named after their path below the default prim, such as "Mug"
    task = mdp2.compose(layout, mdp2.rename(REACH_OBJECT, object="Mug"))

What the contract varies runs by what each sample changes, not by operator type, so that any operator works:

- **Poses of rigid bodies**, whichever operators wrote them (placements, drops, settles, or transforms): the contract's
  reference solver (``usd_randomizer.solver``) solves ``num_layouts`` layouts in which every required condition holds,
  once, at startup, and caches them by the contract's and the scene's digests. They are the shared reset states of the
  ``layout`` event, a :data:`~isaaclab_experimental.mdp2.mdp.reset_to_states`: every reset draws one inside the step's
  CUDA graph, and :func:`~isaaclab_experimental.mdp2.mdp.get_reset_states` pins, scores or inspects them. The cache
  holds the seed of each layout's sample, ``seeds``, with which the solver reproduces it. Bodies that no layout moves
  return to their authored pose.
- **Physical properties of rigid bodies** that ``attribute`` operators write (``physics:mass``): drawn per world at
  startup with the contract's keyed draws, so that world ``i`` gets what any executor of the contract draws for
  environment ``i``. The solver checked each layout with its own draws of them.
- Anything else a sample changes, such as a static prim's pose, an asset, a variant, presence or a material, is the
  same in every world and is reported as ignored when the layouts are solved.

Solving needs the ``usd-randomizer`` package with its solver, and Newton for contracts that settle or check stability.
A layout without a contract needs neither: its bodies reset to their authored poses.
"""

from __future__ import annotations

import functools
import hashlib
import json
import logging
import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from pxr import Usd, UsdGeom, UsdPhysics

from isaaclab.assets import AssetBaseCfg, RigidObjectCfg
from isaaclab.sim import UsdFileCfg

from . import mdp
from .config import Entity, Event, EventMode, TaskCfg
from .eager import TermContext
from .terms import State, Term

if TYPE_CHECKING:
    from usd_randomizer.contract import Contract

logger = logging.getLogger(__name__)

CACHE_DIR = Path.home() / ".cache" / "isaaclab" / "usd_layouts"
"""Where solved layouts are cached, by the digests of the contract and the scene and the solve's settings."""

_FORMAT = 1  # Version of the cached layouts; a change of the format solves again

BODY_ATTRIBUTES = ("physics:mass",)
"""Attributes of rigid bodies whose contract draws :func:`usd_layout` applies per world."""


def usd_layout(
    usd_path: str,
    *,
    prim_path: str = "{ENV_REGEX_NS}/Layout",
    num_layouts: int = 64,
    seed: int = 0,
    attempts: int = 64,
    cache_dir: str | None = None,
) -> TaskCfg:
    """Return the part of a task that brings a USD layout into every world and runs its randomization contract.

    The part brings the file, as the scene entity ``layout_file``, and each rigid body below its default prim, as a
    rigid object named after its path below the default prim with ``_`` for ``/``. Its ``layout`` event resets the
    bodies to solved layouts, and its ``layout_<operator>_<body>`` startup events draw their physical properties; see
    the module.

    Args:
        usd_path: The layout: a Z-up USD file in meters whose default prim holds the objects, and its contract.
        prim_path: Where the file is spawned in each world.
        num_layouts: The number of layouts that resets draw from.
        seed: The seed of the contract's draws: of the layouts' samples and of the properties of each world.
        attempts: How many attempts the solver makes for each layout.
        cache_dir: Where solved layouts are cached; :data:`CACHE_DIR` if None.
    """
    if num_layouts < 1:
        raise ValueError(f"num_layouts must be at least 1, got {num_layouts}.")
    stage, root, bodies = _read_scene(usd_path)
    scene: dict[str, Any] = {"layout_file": AssetBaseCfg(prim_path=prim_path, spawn=UsdFileCfg(usd_path=usd_path))}
    for name, path in bodies.items():
        scene[name] = RigidObjectCfg(prim_path=prim_path + path[len(root) :], spawn=None)
    if not bodies:
        return TaskCfg(scene=scene)

    outputs, entities = {}, {name: Entity(name) for name in bodies}
    for name, body in entities.items():
        outputs |= {f"{name}_pose": body.root_link_pose_w, f"{name}_velocity": body.root_com_vel_w}
    source = SolvedLayouts(usd_path, num_layouts=num_layouts, seed=seed, attempts=attempts, cache_dir=cache_dir)
    events = {
        "layout": Event(
            mdp.reset_to_states,
            inputs={"env_origins": Entity("scene").env_origins},
            outputs=outputs,
            params={"source": source, "shared": True},
        )
    }
    if _has_contract(stage):
        events |= _property_events(usd_path, bodies, seed)
    return TaskCfg(events=events, scene=scene)


@dataclass
class SolvedLayouts:
    """Reset states of the rigid bodies of a USD layout: the layouts that the reference solver solves from its
    contract, the authored poses without one. A source of :data:`~isaaclab_experimental.mdp2.mdp.reset_to_states`
    that :func:`usd_layout` uses; its fields are those of :func:`usd_layout`."""

    usd_path: str
    num_layouts: int = 64
    seed: int = 0
    attempts: int = 64
    cache_dir: str | None = None

    def __call__(self, ctx: TermContext, groups: torch.Tensor | None) -> dict[str, torch.Tensor]:
        poses = torch.from_numpy(self.poses()).to(ctx.rng.device)
        states = {}
        for k, name in enumerate(_read_scene(self.usd_path)[2]):
            states[f"{name}_pose"] = poses[:, k]
            states[f"{name}_velocity"] = torch.zeros(poses.shape[0], 6, device=poses.device)
        return states

    def poses(self) -> np.ndarray:
        """Return the poses of the bodies in each layout, ``(num_layouts, num_bodies, 7)`` as position and quaternion
        ``(x, y, z, w)`` relative to the default prim, in the order of the layout's entities. Solves them if they are
        not cached."""
        stage, root, bodies = _read_scene(self.usd_path)
        if not _has_contract(stage):
            return _body_poses(stage, root, bodies)[None]
        rc, contract = _contract(self.usd_path)
        key = _digest(
            _FORMAT,
            rc.contract_digest(contract),
            rc.nominal_digest(stage),
            _solver_version(),
            sorted(bodies.items()),
            self.num_layouts,
            self.seed,
            self.attempts,
        )
        path = Path(self.cache_dir or CACHE_DIR) / f"{Path(self.usd_path).stem}-{key[:16]}.npz"
        if not path.exists():
            poses, seeds, ignored = _solve(self.usd_path, self.num_layouts, self.seed, self.attempts)
            path.parent.mkdir(parents=True, exist_ok=True)
            # Written whole, then moved into place, so that processes that solve at once never read a partial file.
            partial = path.with_suffix(f".{os.getpid()}.npz")
            np.savez(partial, poses=poses, seeds=seeds, key=key, ignored=json.dumps(ignored))
            os.replace(partial, path)
        with np.load(path) as cached:
            if str(cached["key"]) != key:
                raise ValueError(f"{path} holds layouts of another contract or scene; delete it to solve them again.")
            for operator, change in json.loads(str(cached["ignored"])).items():
                logger.warning(
                    "%s: %s is not replayed; the worlds keep the authored scene, which the layouts did not.",
                    operator,
                    change,
                )
            return cached["poses"]


def _read_scene(usd_path: str) -> tuple[Usd.Stage, str, dict[str, str]]:
    """Return the stage of a layout, the path of its default prim, and its rigid bodies by entity name."""
    stage = _open(usd_path)
    root = stage.GetDefaultPrim()
    if not root:
        raise ValueError(f"{usd_path} has no default prim, which holds the layout.")
    if UsdGeom.GetStageUpAxis(stage) != UsdGeom.Tokens.z or UsdGeom.GetStageMetersPerUnit(stage) != 1.0:
        raise ValueError(f"{usd_path} must be Z-up and in meters, as Isaac Lab's scenes are.")
    root_path, bodies = root.GetPath().pathString, {}
    prims = iter(Usd.PrimRange(root))
    for prim in prims:
        if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
            prims.PruneChildren()  # The links of an articulation are not rigid objects
        elif prim.HasAPI(UsdPhysics.RigidBodyAPI):
            bodies[prim.GetPath().pathString[len(root_path) + 1 :].replace("/", "_")] = prim.GetPath().pathString
            prims.PruneChildren()
    return stage, root_path, bodies


def _open(usd_path: str) -> Usd.Stage:
    return Usd.Stage.Open(str(usd_path))


def _has_contract(stage: Usd.Stage) -> bool:
    """Whether a stage holds a randomization contract: a prim with ``randomization:version``."""
    return any(prim.HasAttribute("randomization:version") for prim in stage.Traverse())


def _contract(usd_path: str) -> tuple[Any, Contract]:
    """Return the contract package and the one valid contract of a layout, read with its default prim as the
    environment template, so that draws name prims as every world's copy does."""
    try:
        from usd_randomizer import contract as rc
    except ImportError as error:
        raise ImportError(
            f"{usd_path} holds a randomization contract, which needs the usd-randomizer package."
        ) from error
    stage = _open(usd_path)
    contracts = rc.read(stage, context=rc.Context(stage.GetDefaultPrim().GetPath().pathString))
    if len(contracts) != 1:
        raise ValueError(f"{usd_path} holds {len(contracts)} randomization contracts, expected one.")
    if not contracts[0].ok:
        raise rc.ContractError(contracts[0].errors)
    return rc, contracts[0]


def _solver_version() -> str:
    from importlib.metadata import PackageNotFoundError, version

    try:
        return version("usd-randomizer")
    except PackageNotFoundError:  # Run from a source tree
        import usd_randomizer

        return getattr(usd_randomizer, "__version__", "unknown")


def _digest(*values: Any) -> str:
    return hashlib.blake2b(json.dumps(values, default=str).encode(), digest_size=32).hexdigest()


def _body_poses(stage: Usd.Stage, root: str, bodies: Mapping[str, str]) -> np.ndarray:
    """Return the poses of ``bodies`` relative to ``root``, ``(num_bodies, 7)`` as position and quaternion (x, y, z,
    w), as the stage composes them."""
    time = Usd.TimeCode.Default()
    to_root = UsdGeom.Xformable(stage.GetPrimAtPath(root)).ComputeLocalToWorldTransform(time).GetInverse()
    poses = []
    for path in bodies.values():
        world = UsdGeom.Xformable(stage.GetPrimAtPath(path)).ComputeLocalToWorldTransform(time)
        matrix = (world * to_root).RemoveScaleShear()
        rotation = matrix.ExtractRotationQuat()
        poses.append([*matrix.ExtractTranslation(), *rotation.GetImaginary(), rotation.GetReal()])
    return np.array(poses, dtype=np.float32)


def _solve(usd_path: str, num_layouts: int, seed: int, attempts: int) -> tuple[np.ndarray, np.ndarray, dict[str, str]]:
    """Solve ``num_layouts`` verified layouts with the reference solver, and return the poses of the bodies in each,
    see :meth:`SolvedLayouts.poses`, the seed offset of each layout's sample, and the changes of the samples that are
    not replayed, by operator."""
    try:
        from usd_randomizer.solver import Solver
    except ImportError as error:
        raise ImportError(f"Solving the layouts of {usd_path} needs the solver of usd-randomizer.") from error
    rc, contract = _contract(usd_path)
    _, root, bodies = _read_scene(usd_path)
    # The solver composes its candidates in the session layer of its own stage; the poses are read on another.
    solver = Solver(contract, Usd.Stage.Open(str(usd_path)), context=rc.Context(root))
    posed = Usd.Stage.Open(str(usd_path))
    posed.SetEditTarget(posed.GetSessionLayer())
    body_paths = set(bodies.values())

    poses, seeds, ignored = [], [], {}
    logger.info("Solving %d layouts of %s.", num_layouts, usd_path)
    for offset in range(4 * num_layouts):
        sample = solver.sample(rc.Request(seed=seed + offset, attempts=attempts))
        if sample.status != "verified":
            logger.debug("Sample %d of %s is %s: %s", offset, usd_path, sample.status, _why(sample))
            continue
        for change in sample.changes:
            if change.kind == "transform" and change.path in body_paths:
                continue  # Replayed as a reset state
            if change.kind == "attribute" and change.path in body_paths and change.name in BODY_ATTRIBUTES:
                continue  # Drawn per world at startup
            ignored.setdefault(change.operator, f"its {change.kind} change {change.name} of {change.path}")
        posed.GetSessionLayer().Clear()
        rc.apply(posed, sample.changes)
        poses.append(_body_poses(posed, root, bodies))
        seeds.append(offset)
        if len(seeds) == num_layouts:
            break
    else:
        raise RuntimeError(
            f"Only {len(seeds)} of {4 * num_layouts} samples of {usd_path} kept every condition, short of"
            f" {num_layouts} layouts. The last was {sample.status}: {_why(sample)}"
        )
    logger.info("Solved %d layouts of %s in %d samples.", num_layouts, usd_path, seeds[-1] + 1)
    return np.stack(poses), np.array(seeds), ignored


def _why(sample: Any) -> str:
    """Why a sample is not verified, in words."""
    if sample.evidence is not None:
        return sample.evidence.reason
    receipt = sample.receipt
    reasons = {**receipt.constraints.get("unchecked", {}), **receipt.variation.get("ignored", {})}
    return "; ".join(f"{path} {reason}" for path, reason in reasons.items()) or sample.status


def _property_events(usd_path: str, bodies: Mapping[str, str], seed: int) -> dict[str, Event]:
    """Return a startup event per rigid body and ``attribute`` operator of the contract that writes one of
    :data:`BODY_ATTRIBUTES` to it, and warn about such writes it does not run."""
    rc, contract = _contract(usd_path)
    stage = _open(usd_path)
    sampler = rc.Sampler(contract, stage, context=rc.Context(stage.GetDefaultPrim().GetPath().pathString))
    names = {path: name for name, path in bodies.items()}
    events = {}
    for node in contract.operators:
        if node.type != "attribute" or node.value("attribute") not in BODY_ATTRIBUTES:
            continue
        distribution = node.first("distribution")  # None for a fixed value
        unsupported = ["values"] if node.value("values") is not None else []
        unsupported += ["normalize"] if node.value("normalize") not in (None, "none") else []
        unsupported += [edge for edge in ("gate", "targets:from") if node.edge(edge) is not None]
        targets = sampler.targets(node)
        outside = [target for target in targets if target not in names]
        if unsupported:
            reason = f"its {', '.join(unsupported)}"
        elif distribution is None:
            reason = "a fixed value"
        elif outside:
            reason = f"targets that are not rigid bodies of the layout: {outside}"
        else:
            reason = None
        if reason is not None:
            logger.warning("%s: not run, for %s; the worlds keep the authored value.", node.path, reason)
            continue
        for target in targets:
            events[f"layout_{node.id}_{names[target]}"] = Event(
                draw_body_mass,
                mode=EventMode.STARTUP,
                inputs={"asset": Entity(names[target])},
                params={
                    "usd_path": usd_path,
                    "distribution": distribution,
                    "target": target,
                    "mode": node.value("mode") or "set",
                    "seed": seed,
                },
            )
    return events


@functools.lru_cache(maxsize=4)
def _world_draws(usd_path: str, contract_digest: str, seed: int, num_worlds: int) -> tuple[Any, Any]:
    """Return the sampler of a layout's contract over ``num_worlds`` environments and its draws for ``seed``, which
    the property events of a layout share. ``contract_digest`` keys the cache by the contract's version."""
    rc, contract = _contract(usd_path)
    stage = _open(usd_path)
    root = stage.GetDefaultPrim().GetPath().pathString
    sampler = rc.Sampler(contract, stage, context=rc.Context(root), envs=num_worlds)
    return sampler, sampler.draw(rc.Request(seed=seed))


def _draw_body_masses(
    ctx: TermContext, *, usd_path: str, distribution: str, target: str, mode: str, seed: int, **params
) -> None:
    """Keep the contract's draw of ``distribution`` for ``target`` in each world, with the operator's ``mode``
    applied to the body's mass at startup."""
    rc, contract = _contract(usd_path)
    sampler, drawn = _world_draws(usd_path, rc.contract_digest(contract), seed, ctx.num_worlds)
    per_target = any(identity for identity, _ in sampler.slots(distribution))
    identity = sampler.identity(target) if per_target else ""
    values = [float(drawn.value(distribution, identity, env)) for env in range(ctx.num_worlds)]
    values = torch.tensor(values, device=ctx.state["value"].device)
    nominal = ctx.entity("asset").data.body_mass.torch[:, 0].to(values.device)
    ctx.state["value"].copy_({"set": values, "offset": nominal + values, "scale": nominal * values}[mode])


def _write_body_mass(mask: torch.Tensor, asset: Any, value: torch.Tensor) -> None:
    env_ids = mask.nonzero().squeeze(-1)
    body_ids = torch.zeros(1, dtype=torch.long, device=value.device)
    old = asset.data.body_mass.torch[env_ids][:, body_ids]
    new = value[env_ids, None].clamp(min=1e-6)
    asset.set_masses_index(masses=new, body_ids=body_ids, env_ids=env_ids)
    # As USD computes an unauthored inertia from the shapes and the mass, the inertia scales with the mass.
    inertia = asset.data.body_inertia.torch[env_ids][:, body_ids] * (new / old)[..., None]
    asset.set_inertias_index(inertias=inertia, body_ids=body_ids, env_ids=env_ids)


draw_body_mass = Term(
    torch=_write_body_mass, init=_draw_body_masses, state={"value": State(persistent=True)}, capturable=False
)
"""Set the mass of a rigid body in each world to the contract's draw for the world, at startup, see
:func:`usd_layout`; its inertia scales with it."""
