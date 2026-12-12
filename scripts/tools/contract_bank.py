# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Sample a scene's randomization contract offline into a bank of verified layouts that MDP2 replays at resets.

Each row is one sample of the reference solver (``usd_randomizer.solver``): the pose, relative to the scene's default
prim, of every rigid body that the sample moves. Rows that the solver cannot verify are skipped. Beside ``bank.npz``,
the record and receipt of each row reproduce and audit it.

The solver needs its own environment (``usd-randomizer[settle]``), not Isaac Lab's::

    <usd-randomizer venv>/bin/python scripts/tools/contract_bank.py scene.usda --rows 64
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
from usd_randomizer import contract as rc
from usd_randomizer.solver import Solver

from pxr import Usd, UsdGeom, UsdPhysics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("scene", type=Path, help="USD scene with a randomization contract.")
    parser.add_argument("--rows", type=int, default=64, help="Verified rows to bank.")
    parser.add_argument("--output", type=Path, help="Bank directory; <scene>.bank beside the scene by default.")
    args = parser.parse_args()
    output = args.output or args.scene.with_suffix(".bank")
    (output / "rows").mkdir(parents=True, exist_ok=True)

    stage = Usd.Stage.Open(str(args.scene))
    (contract,) = rc.read(stage)
    if not contract.ok:
        raise rc.ContractError(contract.errors)
    solver = Solver(contract, stage)

    # A second stage, on which each sample's edits are applied in the session layer to read the poses they make.
    posed = Usd.Stage.Open(str(args.scene))
    posed.SetEditTarget(posed.GetSessionLayer())
    root = posed.GetDefaultPrim()
    to_root = UsdGeom.Xformable(root).ComputeLocalToWorldTransform(Usd.TimeCode.Default()).GetInverse()

    prims, poses, seeds = None, [], []
    seed, start = 0, time.perf_counter()
    while len(seeds) < args.rows:
        sample = solver.sample(rc.Request(seed=seed))
        if sample.status != "verified":
            print(f"seed {seed}: {sample.status}, skipped")
            seed += 1
            continue
        posed.GetSessionLayer().Clear()
        rc.apply(posed, sample.changes)
        moved = sorted({c.path for c in sample.changes if c.kind == "transform"})
        moved = [p for p in moved if posed.GetPrimAtPath(p).HasAPI(UsdPhysics.RigidBodyAPI)]
        if prims is None:
            prims = moved
        elif moved != prims:
            raise ValueError(f"seed {seed} moves {moved}, other rows move {prims}: rows must move the same bodies")
        row = []
        for path in prims:
            world = UsdGeom.Xformable(posed.GetPrimAtPath(path)).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
            matrix = (world * to_root).RemoveScaleShear()
            q = matrix.ExtractRotationQuat()
            row.append([*matrix.ExtractTranslation(), *q.GetImaginary(), q.GetReal()])
        poses.append(row)
        sample.record.write(output / "rows" / f"{len(seeds):04}.record.jsonl")
        sample.receipt.write(output / "rows" / f"{len(seeds):04}.receipt.json")
        seeds.append(seed)
        print(f"seed {seed}: verified, row {len(seeds) - 1} ({time.perf_counter() - start:.1f} s)")
        seed += 1

    np.savez(
        output / "bank.npz",
        prims=np.array([p[len(root.GetPath().pathString) + 1 :] for p in prims]),
        poses=np.array(poses, dtype=np.float32),
        seeds=np.array(seeds),
        contract_digest=rc.contract_digest(contract),
    )
    print(f"{len(seeds)} rows of {len(prims)} bodies in {output}")


if __name__ == "__main__":
    main()
