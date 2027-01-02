# Copyright (c) 2022-2027, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Kitless USD/Torch/Warp unit tests for :class:`UsdFrameView` world-pose operations under scaled parents."""

from __future__ import annotations

import numpy as np
import pytest
import torch
import warp as wp

from pxr import Usd, UsdGeom

import isaaclab.sim as sim_utils
from isaaclab.sim.views import UsdFrameView

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    ("parent_scale", "child_scale"),
    [
        ((2.0, 2.0, 2.0), (1.0, 1.0, 1.0)),
        ((2.0, 2.0, 2.0), (3.0, 3.0, 3.0)),
        ((2.0, 1.0, 3.0), (1.0, 1.0, 1.0)),
    ],
)
def test_set_world_poses_preserves_world_rotation_under_scaled_parent(
    parent_scale: tuple[float, float, float], child_scale: tuple[float, float, float]
) -> None:
    """Writing a world pose under a uniformly or non-uniformly scaled parent must recover the exact orientation."""
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.Xform.Define(stage, "/World")
    parent_quat = np.array([0.2, 0.4, 0.6, 0.66332496], dtype=np.float64)
    parent_quat /= np.linalg.norm(parent_quat)
    sim_utils.create_prim(
        "/World/Parent",
        "Xform",
        translation=(1.0, 2.0, 3.0),
        orientation=tuple(parent_quat),
        scale=parent_scale,
        stage=stage,
    )
    sim_utils.create_prim(
        "/World/Parent/Child",
        "Xform",
        translation=(0.2, -0.1, 0.3),
        orientation=(0.0, 0.0, 0.0, 1.0),
        scale=child_scale,
        stage=stage,
    )

    view = UsdFrameView("/World/Parent/Child", device="cpu", stage=stage)
    target_pos = torch.tensor([[4.0, -1.0, 2.5]], dtype=torch.float32)
    target_quat = torch.tensor([[0.3, -0.5, 0.2, 0.78740079]], dtype=torch.float32)
    target_quat = target_quat / torch.linalg.norm(target_quat, dim=-1, keepdim=True)

    with view.xform_world_space_writer() as writer:
        writer.set_poses(wp.from_torch(target_pos, dtype=wp.vec3f), wp.from_torch(target_quat, dtype=wp.quatf))

    usd_pos, usd_quat = _world_pose_from_usd(stage, "/World/Parent/Child")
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

    sim_utils.create_prim(
        "/World/Parent",
        "Xform",
        translation=(1.0, 2.0, 3.0),
        orientation=tuple(parent_quat),
        scale=(2.0, 1.0, 3.0),
        stage=stage,
    )
    sim_utils.create_prim(
        "/World/Parent/Child",
        "Xform",
        translation=(0.5, -0.2, 0.1),
        orientation=tuple(child_local_quat),
        scale=(1.5, 0.5, 2.0),
        stage=stage,
    )

    view = UsdFrameView("/World/Parent/Child", device="cpu", stage=stage)
    target_pos = torch.tensor([[4.0, -1.0, 2.5]], dtype=torch.float32)
    with view.xform_world_space_writer() as writer:
        writer.set_poses(positions=wp.from_torch(target_pos, dtype=wp.vec3f))

    usd_pos, _ = _world_pose_from_usd(stage, "/World/Parent/Child")
    np.testing.assert_allclose(usd_pos, target_pos[0].numpy(), atol=1e-4)
    np.testing.assert_allclose(view.get_local_scales().torch[0].numpy(), [1.5, 0.5, 2.0], atol=1e-4)

    _, local_quats = view.get_local_poses()
    assert _quat_angle_error(local_quats.torch[0].numpy(), child_local_quat) < 1e-4


def test_orientation_only_world_pose_write_under_scaled_parent() -> None:
    """An orientation-only world write under a scaled parent must keep world position and set exact rotation."""
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.Xform.Define(stage, "/World")
    sim_utils.create_prim("/World/Parent", "Xform", translation=(1.0, 2.0, 3.0), scale=(2.0, 2.0, 2.0), stage=stage)
    sim_utils.create_prim(
        "/World/Parent/Child", "Xform", translation=(0.5, -0.25, 1.0), scale=(1.0, 1.0, 1.0), stage=stage
    )

    view = UsdFrameView("/World/Parent/Child", device="cpu", stage=stage)
    before_pos, _ = _world_pose_from_usd(stage, "/World/Parent/Child")
    target_quat = torch.tensor([[0.0, 0.70710678, 0.0, 0.70710678]], dtype=torch.float32)
    with view.xform_world_space_writer() as writer:
        writer.set_poses(orientations=wp.from_torch(target_quat, dtype=wp.quatf))

    after_pos, after_quat = _world_pose_from_usd(stage, "/World/Parent/Child")
    np.testing.assert_allclose(after_pos, before_pos, atol=1e-4)
    assert _quat_angle_error(after_quat, target_quat[0].numpy()) < 1e-4


def test_empty_world_pose_write_under_scaled_parent_is_noop() -> None:
    """Omitting both positions and orientations must complete as a no-op without altering parented prims."""
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.Xform.Define(stage, "/World")
    sim_utils.create_prim("/World/Parent", "Xform", translation=(1.0, 2.0, 3.0), scale=(2.0, 1.0, 3.0), stage=stage)
    sim_utils.create_prim(
        "/World/Parent/Child",
        "Xform",
        translation=(0.5, -0.25, 1.0),
        orientation=(0.0, 0.70710678, 0.0, 0.70710678),
        scale=(1.0, 1.0, 1.0),
        stage=stage,
    )

    view = UsdFrameView("/World/Parent/Child", device="cpu", stage=stage)
    before_pos, before_quat = view.get_world_poses()
    before_local_pos, before_local_quat = view.get_local_poses()

    with view.xform_world_space_writer() as writer:
        writer.set_poses()

    after_pos, after_quat = view.get_world_poses()
    after_local_pos, after_local_quat = view.get_local_poses()
    torch.testing.assert_close(after_pos.torch, before_pos.torch)
    torch.testing.assert_close(after_quat.torch, before_quat.torch)
    torch.testing.assert_close(after_local_pos.torch, before_local_pos.torch)
    torch.testing.assert_close(after_local_quat.torch, before_local_quat.torch)


def _quat_angle_error(actual_xyzw: np.ndarray, expected_xyzw: np.ndarray) -> float:
    """Return the geodesic angle error [rad] between two xyzw quaternions."""
    actual = np.asarray(actual_xyzw, dtype=np.float64)
    expected = np.asarray(expected_xyzw, dtype=np.float64)
    assert np.isfinite(actual).all() and np.isfinite(expected).all()
    actual_norm = float(np.linalg.norm(actual))
    expected_norm = float(np.linalg.norm(expected))
    assert actual_norm > 0.0 and expected_norm > 0.0
    actual = actual / actual_norm
    expected = expected / expected_norm
    dot = min(1.0, abs(float(np.dot(actual, expected))))
    return float(2.0 * np.arccos(dot))


def _world_pose_from_usd(stage: Usd.Stage, prim_path: str) -> tuple[np.ndarray, np.ndarray]:
    """Read ground-truth world translation and rotation (xyzw) directly from OpenUSD."""
    prim = stage.GetPrimAtPath(prim_path)
    tf = UsdGeom.XformCache(Usd.TimeCode.Default()).GetLocalToWorldTransform(prim)
    pos = np.array(tf.ExtractTranslation(), dtype=np.float64)
    quat = tf.RemoveScaleShear().ExtractRotationQuat()
    im = quat.GetImaginary()
    quat_xyzw = np.array([im[0], im[1], im[2], quat.GetReal()], dtype=np.float64)
    return pos, quat_xyzw
