# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Joint screw axes read from an articulation's USD joint frames."""

import math
from types import SimpleNamespace

import pytest
import torch

from pxr import Gf, Usd, UsdPhysics

import isaaclab.sim.utils.queries as queries

import isaaclab_rl.rsl_rl.symmetry as symmetry

pytestmark = pytest.mark.unit


def _joint(
    stage, kind, name, body0, body1, axis=None, pos0=(0, 0, 0), pos1=(0, 0, 0), rot0=Gf.Quatf(1.0), rot1=Gf.Quatf(1.0)
):
    joint = kind.Define(stage, f"/robot/{name}")
    joint.CreateBody0Rel().SetTargets([f"/robot/{body0}"])
    joint.CreateBody1Rel().SetTargets([f"/robot/{body1}"])
    joint.CreateLocalPos0Attr(Gf.Vec3f(*pos0))
    joint.CreateLocalPos1Attr(Gf.Vec3f(*pos1))
    joint.CreateLocalRot0Attr(rot0)
    joint.CreateLocalRot1Attr(rot1)
    if axis:
        joint.CreateAxisAttr(axis)


def test_axes_follow_the_joint_frames_from_the_root_body(monkeypatch):
    """Each joint's axis line is carried into the root body frame through the frames of the joints between them."""
    stage = Usd.Stage.CreateInMemory()
    for body in ("base", "thigh", "lower/base", "foot", "toe"):
        UsdPhysics.RigidBodyAPI.Apply(stage.DefinePrim(f"/robot/{body}", "Xform"))
    half = math.sqrt(0.5)
    quarter_y, quarter_z = Gf.Quatf(half, 0, half, 0), Gf.Quatf(half, 0, 0, half)
    # the hip at (0, 0.1, 0) turns the thigh a quarter about z, its x axis along the base y axis; the thigh's origin
    # lies 0.1 along its own x axis from the hip, at the base origin
    _joint(stage, UsdPhysics.RevoluteJoint, "hip", "base", "thigh", "X", (0, 0.1, 0), (0.1, 0, 0), rot0=quarter_z)
    # the knee, 0.2 along the thigh's x axis at (0, 0.2, 0), is a quarter about y in the thigh, so its x axis is the
    # base -z axis, and a quarter about z in the shin, which turns the shin's z axis to the base y axis
    _joint(
        stage, UsdPhysics.RevoluteJoint, "knee", "thigh", "lower/base", "X", (0.2, 0, 0), rot0=quarter_y, rot1=quarter_z
    )
    # a slider along the shin's z axis, authored from its child to its parent
    _joint(stage, UsdPhysics.PrismaticJoint, "slider", "foot", "lower/base", "Z", rot0=quarter_y)
    _joint(stage, UsdPhysics.SphericalJoint, "ankle", "foot", "toe")
    monkeypatch.setattr(
        queries, "resolve_matching_prims_from_source", lambda *_, **__: [(stage.GetPrimAtPath("/robot"), "")]
    )
    names = ["slider", "knee", "ankle", "hip"]
    articulation = SimpleNamespace(
        cfg=SimpleNamespace(prim_path="/robot"),
        joint_names=names,
        num_joints=len(names),
        backend_body_paths=("./base", "./thigh", "./lower/base", "./foot", "./toe"),
        device="cpu",
    )

    axes = symmetry._screw_axes(articulation)

    expected = [[0, 1, 0, 0, 0, 0], [-0.2, 0, 0, 0, 0, -1], [math.nan] * 6, [0, 0, 0, 0, 1, 0]]
    torch.testing.assert_close(axes, torch.tensor(expected), atol=1e-6, rtol=0.0, equal_nan=True)
