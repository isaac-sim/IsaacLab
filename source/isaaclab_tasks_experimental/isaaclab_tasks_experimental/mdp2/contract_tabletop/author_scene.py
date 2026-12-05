# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Write ``tabletop.usda``: a table, three props, and the randomization contract that varies them.

The contract places the props on the table without overlap, within reach of a robot at the origin, settles them,
checks that they stay put, and draws each prop's mass. It needs only ``usd_randomizer.contract``::

    PYTHONPATH=<usd-randomizer>/src python author_scene.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

from usd_randomizer import contract as rc

from pxr import Gf, Usd, UsdGeom, UsdPhysics

TABLE = "/Scene/Table"
PROPS = {
    # name: (size [m], color, nominal mass [kg])
    "Target": ((0.05, 0.05, 0.05), (0.8, 0.1, 0.1), 0.1),
    "Box": ((0.08, 0.08, 0.08), (0.1, 0.2, 0.8), 0.3),
    "Block": ((0.04, 0.12, 0.06), (0.1, 0.6, 0.2), 0.2),
}


def build(path: Path) -> Usd.Stage:
    """A static table whose top is at z = 0, in front of the robot at the origin, and three rigid props on it."""
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/Scene").GetPrim())

    UsdGeom.Xform.Define(stage, TABLE).AddTranslateOp().Set(Gf.Vec3d(0.6, 0.0, -0.025))
    top = UsdGeom.Cube.Define(stage, f"{TABLE}/top")
    top.CreateSizeAttr(1.0)
    top.AddScaleOp().Set(Gf.Vec3f(0.8, 1.0, 0.05))
    top.CreateDisplayColorAttr([(0.45, 0.3, 0.2)])
    UsdPhysics.CollisionAPI.Apply(top.GetPrim())

    for i, (name, (size, color, mass)) in enumerate(PROPS.items()):
        prop = UsdGeom.Xform.Define(stage, f"/Scene/{name}")
        prop.AddTranslateOp().Set(Gf.Vec3d(0.55, -0.2 + 0.2 * i, 0.0))
        prop.AddOrientOp().Set(Gf.Quatf(1.0))
        UsdPhysics.RigidBodyAPI.Apply(prop.GetPrim())
        UsdPhysics.MassAPI.Apply(prop.GetPrim()).CreateMassAttr(mass)
        geom = UsdGeom.Cube.Define(stage, f"/Scene/{name}/geom")
        geom.CreateSizeAttr(1.0)
        geom.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, size[2] / 2))
        geom.AddScaleOp().Set(Gf.Vec3f(*size))
        geom.CreateDisplayColorAttr([color])
        UsdPhysics.CollisionAPI.Apply(geom.GetPrim())
    return stage


def declare(stage: Usd.Stage) -> None:
    """The contract: props placed on the table apart from each other, settled and stable, with drawn masses."""
    props = [f"/Scene/{name}" for name in PROPS]
    w = rc.author(stage)
    # The reference solver places each prop at its authored position plus the drawn x and y: within 15 cm along x and
    # 10 cm along y of it, at any yaw.
    pose = w.floats(
        "prop_pose", ["x", "y", "yaw"], [-0.15, -0.1, -180], [0.15, 0.1, 180], values_per="target", targets=props
    )
    w.placement("place_props", pose, on=TABLE, targets=props)
    w.no_clash("props_apart", props)
    w.settle("settle", props, reset_step=1, time=0.5)
    w.stable("props_stay", props, reset_step=1, time=0.5)
    mass = w.inline("uniform", minimum=0.05, maximum=0.5, unit="kg", values_per="target")
    w.attribute("prop_mass", mass, "physics:mass", targets=props)
    stage.Save()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("tabletop.usda"))
    declare(build(parser.parse_args().output))


if __name__ == "__main__":
    main()
