# Copyright (c) 2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for the lift object point cloud sampled from USD primitives."""

from collections.abc import Iterator
from types import SimpleNamespace

import pytest
import torch

from pxr import Usd, UsdGeom

import isaaclab.sim as sim_utils
from isaaclab.cloner import make_clone_plan
from isaaclab.sim import use_stage

from isaaclab_tasks.core.lift.mdp.utils import clear_pointcloud_caches, sample_object_point_cloud

pytestmark = pytest.mark.unit

_OBJECT_PATH = "/World/envs/env_.*/Object"


@pytest.fixture(autouse=True)
def _clear_sample_caches() -> Iterator[None]:
    clear_pointcloud_caches()
    yield
    clear_pointcloud_caches()


def _sample(monkeypatch: pytest.MonkeyPatch, stage: Usd.Stage) -> torch.Tensor:
    plan = make_clone_plan((SimpleNamespace(prim_path=_OBJECT_PATH),), ((0,),), 1)
    monkeypatch.setattr(sim_utils.SimulationContext, "instance", lambda: SimpleNamespace(get_clone_plan=lambda: plan))
    with use_stage(stage):
        return sample_object_point_cloud(1, 128, _OBJECT_PATH)[0]


def _primitive_stage(prim_type: str, axis: str) -> Usd.Stage:
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.Xform.Define(stage, "/World/envs/env_0/Object")
    shape = stage.DefinePrim("/World/envs/env_0/Object/shape", prim_type)
    shape.GetAttribute("radius").Set(0.02)
    shape.GetAttribute("height").Set(0.2)
    shape.GetAttribute("axis").Set(axis)
    return stage


def _assert_spans_box(points: torch.Tensor, half_extents: tuple[float, float, float]) -> None:
    """Points lie in the centered box and spread over most of it along every axis."""
    half = torch.tensor(half_extents)
    assert (points.abs() <= half + 1e-5).all()
    # a cone's apex region holds few surface samples, so only most of each extent is required
    assert (points.amax(dim=0) - points.amin(dim=0) >= 1.4 * half).all()


@pytest.mark.parametrize("prim_type", ["Cylinder", "Capsule", "Cone"])
def test_point_cloud_follows_primitive_axis(monkeypatch: pytest.MonkeyPatch, prim_type: str) -> None:
    """A primitive authored along X is sampled along X, centered on the prim origin."""
    half_length = 0.1 + (0.02 if prim_type == "Capsule" else 0.0)
    _assert_spans_box(_sample(monkeypatch, _primitive_stage(prim_type, "X")), (half_length, 0.02, 0.02))


def test_point_cloud_cache_distinguishes_primitive_axes(monkeypatch: pytest.MonkeyPatch) -> None:
    """Primitives that differ only in axis do not reuse each other's cached samples."""
    _assert_spans_box(_sample(monkeypatch, _primitive_stage("Cylinder", "X")), (0.1, 0.02, 0.02))
    _assert_spans_box(_sample(monkeypatch, _primitive_stage("Cylinder", "Z")), (0.02, 0.02, 0.1))


def test_point_cloud_of_rotated_cone_is_centered_in_its_own_frame(monkeypatch: pytest.MonkeyPatch) -> None:
    """A cone rotated under the object root keeps its center at the prim origin."""
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.Xform.Define(stage, "/World/envs/env_0/Object")
    cone = UsdGeom.Cone.Define(stage, "/World/envs/env_0/Object/cone")
    cone.CreateRadiusAttr(0.02)
    cone.CreateHeightAttr(0.2)
    # the cone's Z axis points along the object's -Y axis
    cone.AddRotateXOp().Set(90.0)

    _assert_spans_box(_sample(monkeypatch, stage), (0.02, 0.1, 0.02))
