# Copyright (c) 2022-2027, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Kitless unit tests for :class:`UsdFrameView` world-pose operations under scaled parent prims."""

from __future__ import annotations

import numpy as np
import pytest
import torch
import warp as wp

from pxr import Gf, Usd, UsdGeom

import isaaclab.sim as sim_utils
from isaaclab.sim.views import UsdFrameView

pytestmark = pytest.mark.unit


def _quat_angle_error(actual_xyzw: np.ndarray, expected_xyzw: np.ndarray) -> float:
    """Return the geodesic angle error [rad] between two xyzw quaternions."""
    actual = np.asarray(actual_xyzw, dtype=np.float64)
    expected = np.asarray(expected_xyzw, dtype=np.float64)
    actual = actual / np.linalg.norm(actual)
    expected = expected / np.linalg.norm(expected)
    dot = min(1.0, abs(float(np.dot(actual, expected))))
    return float(2.0 * np.arccos(dot))


def _world_pose_from_usd(stage: Usd.Stage, prim_path: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Read ground-truth world translation, rotation (xyzw), and world scale directly from OpenUSD."""
    prim = stage.GetPrimAtPath(prim_path)
    tf = UsdGeom.XformCache(Usd.TimeCode.Default()).GetLocalToWorldTransform(prim)
    pos = np.array(tf.ExtractTranslation(), dtype=np.float64)
    quat = tf.RemoveScaleShear().ExtractRotationQuat()
    im = quat.GetImaginary()
    quat_xyzw = np.array([im[0], im[1], im[2], quat.GetReal()], dtype=np.float64)
    world_scale = np.array([Gf.Vec3d(tf[i][0], tf[i][1], tf[i][2]).GetLength() for i in range(3)], dtype=np.float64)
    return pos, quat_xyzw, world_scale


def _define_xform(
    stage: Usd.Stage,
    path: str,
    translation: tuple[float, float, float],
    orientation_xyzw: tuple[float, float, float, float],
    scale: tuple[float, float, float],
) -> Usd.Prim:
    prim = UsdGeom.Xform.Define(stage, path).GetPrim()
    sim_utils.standardize_xform_ops(prim)
    prim.GetAttribute("xformOp:translate").Set(Gf.Vec3d(*translation))
    qx, qy, qz, qw = orientation_xyzw
    prim.GetAttribute("xformOp:orient").Set(Gf.Quatd(qw, Gf.Vec3d(qx, qy, qz)))
    prim.GetAttribute("xformOp:scale").Set(Gf.Vec3d(*scale))
    return prim


@pytest.mark.parametrize(
    ("parent_scale", "child_scale"),
    [
        ((2.0, 2.0, 2.0), (1.0, 1.0, 1.0)),
        ((2.0, 2.0, 2.0), (3.0, 3.0, 3.0)),
        ((2.0, 1.0, 3.0), (1.0, 1.0, 1.0)),
    ],
)
def test_set_world_poses_preserves_world_rotation_under_scaled_parent(parent_scale, child_scale) -> None:
    """Writing a world pose under a uniformly or non-uniformly scaled parent must recover the exact orientation."""
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.Xform.Define(stage, "/World")
    parent_quat = np.array([0.2, 0.4, 0.6, 0.66332496], dtype=np.float64)
    parent_quat /= np.linalg.norm(parent_quat)
    _define_xform(stage, "/World/Parent", (1.0, 2.0, 3.0), tuple(parent_quat), parent_scale)
    _define_xform(stage, "/World/Parent/Child", (0.2, -0.1, 0.3), (0.0, 0.0, 0.0, 1.0), child_scale)

    view = UsdFrameView("/World/Parent/Child", device="cpu", stage=stage)
    target_pos = torch.tensor([[4.0, -1.0, 2.5]], dtype=torch.float32)
    target_quat = torch.tensor([[0.3, -0.5, 0.2, 0.78740079]], dtype=torch.float32)
    target_quat = target_quat / torch.linalg.norm(target_quat, dim=-1, keepdim=True)

    with view.xform_world_space_writer() as writer:
        writer.set_poses(wp.from_torch(target_pos, dtype=wp.vec3f), wp.from_torch(target_quat, dtype=wp.quatf))

    usd_pos, usd_quat, _ = _world_pose_from_usd(stage, "/World/Parent/Child")
    np.testing.assert_allclose(usd_pos, target_pos[0].numpy(), atol=1e-4)
    assert _quat_angle_error(usd_quat, target_quat[0].numpy()) < 1e-4
    np.testing.assert_allclose(view.get_local_scales().torch[0].numpy(), child_scale, atol=1e-4)

    read_pos, read_quat = view.get_world_poses()
    np.testing.assert_allclose(read_pos.torch[0].numpy(), target_pos[0].numpy(), atol=1e-4)
    assert _quat_angle_error(read_quat.torch[0].numpy(), target_quat[0].numpy()) < 1e-4


def test_position_only_world_pose_write_preserves_local_orientation_under_nonuniform_scales() -> None:
    """A position-only world write under non-uniform parent and child scales must not drift orientation."""
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.Xform.Define(stage, "/World")
    parent_quat = np.array([0.2, 0.4, 0.6, 0.66332496], dtype=np.float64)
    parent_quat /= np.linalg.norm(parent_quat)
    child_local_quat = np.array([-0.1, 0.8, 0.3, 0.5], dtype=np.float64)
    child_local_quat /= np.linalg.norm(child_local_quat)

    _define_xform(stage, "/World/Parent", (1.0, 2.0, 3.0), tuple(parent_quat), (2.0, 1.0, 3.0))
    _define_xform(stage, "/World/Parent/Child", (0.5, -0.2, 0.1), tuple(child_local_quat), (1.5, 0.5, 2.0))

    view = UsdFrameView("/World/Parent/Child", device="cpu", stage=stage)
    target_pos = torch.tensor([[4.0, -1.0, 2.5]], dtype=torch.float32)
    with view.xform_world_space_writer() as writer:
        writer.set_poses(positions=wp.from_torch(target_pos, dtype=wp.vec3f))

    usd_pos, _, _ = _world_pose_from_usd(stage, "/World/Parent/Child")
    np.testing.assert_allclose(usd_pos, target_pos[0].numpy(), atol=1e-4)
    np.testing.assert_allclose(view.get_local_scales().torch[0].numpy(), [1.5, 0.5, 2.0], atol=1e-4)

    _, local_quats = view.get_local_poses()
    assert _quat_angle_error(local_quats.torch[0].numpy(), child_local_quat) < 1e-4


def test_orientation_only_world_pose_write_under_scaled_parent() -> None:
    """An orientation-only world write under a scaled parent must keep world position and set exact rotation."""
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.Xform.Define(stage, "/World")
    _define_xform(stage, "/World/Parent", (1.0, 2.0, 3.0), (0.0, 0.0, 0.0, 1.0), (2.0, 2.0, 2.0))
    _define_xform(stage, "/World/Parent/Child", (0.5, -0.25, 1.0), (0.0, 0.0, 0.0, 1.0), (1.0, 1.0, 1.0))

    view = UsdFrameView("/World/Parent/Child", device="cpu", stage=stage)
    before_pos, _, _ = _world_pose_from_usd(stage, "/World/Parent/Child")
    target_quat = torch.tensor([[0.0, 0.70710678, 0.0, 0.70710678]], dtype=torch.float32)
    with view.xform_world_space_writer() as writer:
        writer.set_poses(orientations=wp.from_torch(target_quat, dtype=wp.quatf))

    after_pos, after_quat, _ = _world_pose_from_usd(stage, "/World/Parent/Child")
    np.testing.assert_allclose(after_pos, before_pos, atol=1e-4)
    assert _quat_angle_error(after_quat, target_quat[0].numpy()) < 1e-4
