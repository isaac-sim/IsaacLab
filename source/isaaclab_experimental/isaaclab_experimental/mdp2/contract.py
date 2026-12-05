# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Scenes that carry their own randomization: a USD file with a randomization contract, run as part of an MDP2 task.

A randomization contract (``usd_randomizer.contract``) stores in the scene what may vary in it: distributions, the
operators that write their values to the scene, and the conditions that every sample keeps. Any tool that opens the
file can sample it. MDP2 runs what the contract says with two executors:

- **Layouts**, the poses that the contract's operators move rigid bodies to under its conditions (placed on a table,
  apart, settled, stable), are solved offline by the reference solver into a bank (``scripts/tools/contract_bank.py``),
  whose rows are the shared reset states of a :data:`~isaaclab_experimental.mdp2.mdp.reset_to_states` event
  ``contract_layout``: every reset draws a row inside the CUDA graphs, and an evaluation can pin worlds to rows with
  :meth:`~isaaclab_experimental.mdp2.mdp.ResetStates.pin`. Row ``i`` is the bank's ``rows/i`` record and receipt,
  which reproduce and audit it. The solver checked the conditions of each row with its own draws of the other
  operators, such as the masses, not with the masses of the world that replays it.
- **Physical properties** that ``attribute`` operators write, such as ``physics:mass``, are drawn per world with the
  contract's own keyed draws at startup, so world ``i`` gets the values that any executor of the contract draws for
  environment ``i``.

The scene file is spawned once per environment, and each rigid body in it is an entity named after its path below the
default prim::

    scene = contract_scene("tabletop.usda")  # {"scene_file": AssetBaseCfg, "Target": RigidObjectCfg, ...}
    task = mdp2.compose(contract_task("tabletop.usda"), TASK)

Nodes that neither executor runs are reported ``ignored`` by :func:`contract_task`.
"""

from __future__ import annotations

import functools
from pathlib import Path

import numpy as np
import torch

from pxr import Usd, UsdPhysics

from isaaclab.assets import AssetBaseCfg, RigidObjectCfg
from isaaclab.sim import UsdFileCfg

from . import mdp
from .config import Entity, Event, EventMode, TaskCfg
from .eager import TermContext
from .terms import State, Term

BODY_ATTRIBUTES = ("physics:mass",)
"""Attributes of rigid bodies that ``attribute`` operators may write; others are ignored."""

POSE_OPERATORS = ("transform", "layout.placement", "layout.drop", "layout.settle")
"""Operators whose writes to rigid bodies a bank holds, as their poses."""


def _contract(usd_path: str):
    """Return the stage of ``usd_path`` and its one randomization contract."""
    from usd_randomizer import contract as rc

    stage = Usd.Stage.Open(str(usd_path))
    contracts = rc.read(stage)
    if len(contracts) != 1:
        raise ValueError(f"{usd_path} holds {len(contracts)} randomization contracts, expected one")
    if not contracts[0].ok:
        raise rc.ContractError(contracts[0].errors)
    return stage, contracts[0]


def _entity_name(stage: Usd.Stage, path: str) -> str:
    """The entity of a prim: its path below the default prim, with ``_`` for ``/``."""
    root = stage.GetDefaultPrim().GetPath().pathString
    return path[len(root) + 1 :].replace("/", "_")


def contract_scene(usd_path: str, prim_path: str = "{ENV_REGEX_NS}/Scene") -> dict[str, AssetBaseCfg]:
    """Return the scene entries of a USD scene: the file at ``prim_path``, as ``"scene_file"``, and each rigid body
    under its default prim as a rigid object named after its path."""
    stage = Usd.Stage.Open(str(usd_path))
    root = stage.GetDefaultPrim()
    entries: dict[str, AssetBaseCfg] = {
        "scene_file": AssetBaseCfg(prim_path=prim_path, spawn=UsdFileCfg(usd_path=usd_path))
    }
    for prim in Usd.PrimRange(root):
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            path = prim.GetPath().pathString
            relative = path[len(root.GetPath().pathString) :]
            entries[_entity_name(stage, path)] = RigidObjectCfg(prim_path=prim_path + relative, spawn=None)
    return entries


def contract_task(usd_path: str, bank: str | None = None, seed: int = 0) -> TaskCfg:
    """Return the part of a task that runs the contract of a USD scene.

    Args:
        usd_path: The scene, whose rigid bodies :func:`contract_scene` made entities.
        bank: Directory of the layouts that ``scripts/tools/contract_bank.py`` solved; ``<usd_path>.bank`` if it
            exists. Without one, the contract's layouts are ignored.
        seed: Seed of the contract's draws.
    """
    from usd_randomizer import contract as rc

    stage, contract = _contract(usd_path)
    bank = bank or Path(usd_path).with_suffix(".bank")
    bank_file = Path(bank) / "bank.npz"
    events, handled = {}, {}

    # Layouts: the bank's rows are reset states that every world shares, in the frame of its origin.
    if bank_file.exists():
        data = np.load(bank_file)
        if str(data["contract_digest"]) != rc.contract_digest(contract):
            raise ValueError(f"{bank_file} was solved for another version of the contract: run contract_bank.py again")
        poses = torch.from_numpy(data["poses"]).float()
        num_rows = poses.shape[0]
        outputs, states = {}, {}
        for k, prim in enumerate(data["prims"]):
            body = Entity(str(prim).replace("/", "_"))
            outputs |= {f"{body.name}_pose": body.root_link_pose_w, f"{body.name}_velocity": body.root_com_vel_w}
            states |= {f"{body.name}_pose": poses[:, k], f"{body.name}_velocity": torch.zeros(num_rows, 6)}
        events["contract_layout"] = Event(
            mdp.reset_to_states,
            inputs={"env_origins": Entity("scene").env_origins},
            outputs=outputs,
            params={"source": mdp.FromTensors(states), "shared": True},
        )
        # The bank holds the poses of the rigid bodies, and the solver checked every condition in every row.
        banked = {f"{stage.GetDefaultPrim().GetPath()}/{prim}" for prim in data["prims"]}
        for node in contract.operators:
            targets = node.edge("targets").targets if node.edge("targets") else ()
            if node.type in POSE_OPERATORS and targets and set(targets) <= banked:
                handled[node.path] = f"bank ({num_rows} rows)"
        handled |= {node.path: f"checked offline ({num_rows} rows)" for node in contract.conditions}

    # Physical properties: the contract's own draws per world, at startup.
    @functools.cache
    def draws(num_worlds: int):
        sampler = rc.Sampler(contract, stage, envs=num_worlds)
        return sampler, sampler.draw(rc.Request(seed=seed))

    for node in contract.operators:
        if node.type != "attribute" or node.value("attribute") not in BODY_ATTRIBUTES:
            continue
        targets = node.edge("targets").targets
        if not all(stage.GetPrimAtPath(t).HasAPI(UsdPhysics.RigidBodyAPI) for t in targets):
            continue
        nominal = [stage.GetPrimAtPath(t).GetAttribute(node.value("attribute")).Get() for t in targets]
        for target, nominal_value in zip(targets, nominal):
            body = _entity_name(stage, target)
            events[f"contract_{node.id}_{body}"] = Event(
                Term(
                    torch=_set_body_mass,
                    init=_body_value_drawer(
                        draws, node.first("distribution"), target, node.value("mode"), float(nominal_value)
                    ),
                    state={"value": State(persistent=True)},
                    capturable=False,
                ),
                mode=EventMode.STARTUP,
                inputs={"asset": Entity(body)},
            )
        handled[node.path] = "startup draws"

    for node in contract.nodes:
        if not node.is_distribution:
            print(f"[contract] {node.type:18} {node.path}: {handled.get(node.path, 'ignored')}")
    return TaskCfg(events=events)


def _body_value_drawer(draws, distribution: str, target: str, mode: str, nominal: float):
    """Return an init hook that keeps the value of ``distribution`` for ``target`` in every world, with the
    operator's ``mode`` applied to the nominal value."""

    def draw_body_values(ctx: TermContext, **params) -> None:
        sampler, drawn = draws(ctx.num_worlds)
        identity = sampler.identity(target)
        values = torch.tensor([drawn.value(distribution, identity, env) for env in range(ctx.num_worlds)])
        ctx.state["value"].copy_({"set": values, "offset": nominal + values, "scale": nominal * values}[mode])

    return draw_body_values


def _set_body_mass(mask: torch.Tensor, asset, value: torch.Tensor) -> None:
    env_ids = mask.nonzero().squeeze(-1)
    body_ids = torch.zeros(1, dtype=torch.long, device=value.device)
    old = asset.data.body_mass.torch[env_ids][:, body_ids]
    new = value[env_ids, None].clamp(min=1e-6)
    asset.set_masses_index(masses=new, body_ids=body_ids, env_ids=env_ids)
    # Uniform density: the inertia scales with the mass.
    inertia = asset.data.body_inertia.torch[env_ids][:, body_ids] * (new / old)[..., None]
    asset.set_inertias_index(inertias=inertia, body_ids=body_ids, env_ids=env_ids)
