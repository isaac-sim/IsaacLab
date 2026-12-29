# Copyright (c) 2024-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Tests for the delta pose that a coordination subtask constraint applies to a source segment."""

import math

import pytest
import torch

import isaaclab.utils.math as PoseUtils
from isaaclab.envs import SubTaskConstraintConfig, SubTaskConstraintCoordinationScheme, SubTaskConstraintType

from isaaclab_mimic.datagen.data_generator import (
    get_delta_pose_with_scheme,
    transform_source_data_segment_using_delta_object_pose,
)

POS_NOISE_SCALE = 0.02
ROT_NOISE_SCALE = 0.1


@pytest.fixture(autouse=True)
def seed_rng():
    """Seed the torch generator that the poses and the coordination noise draw from."""
    torch.manual_seed(0)


def _random_pose() -> torch.Tensor:
    """Sample a 4x4 pose with a random orientation and a position within 1 m of the origin."""
    return PoseUtils.make_pose(
        PoseUtils.sample_uniform(-1.0, 1.0, (3,), device="cpu"),
        PoseUtils.matrix_from_quat(PoseUtils.random_orientation(1, device="cpu"))[0],
    )


def _coordination_constraint(
    scheme: SubTaskConstraintCoordinationScheme, pos_noise_scale: float = 0.0, rot_noise_scale: float = 0.0
) -> dict:
    """Build the runtime constraint of the first arm of a two-arm coordination constraint."""
    constraint_cfg = SubTaskConstraintConfig(
        eef_subtask_constraint_tuple=[("left", 0), ("right", 0)],
        constraint_type=SubTaskConstraintType.COORDINATION,
        coordination_scheme=scheme,
        coordination_scheme_pos_noise_scale=pos_noise_scale,
        coordination_scheme_rot_noise_scale=rot_noise_scale,
    )
    return constraint_cfg.generate_runtime_subtask_constraints()[("left", 0)]


def _rotation_angle(rot: torch.Tensor) -> float:
    """Return the angle [rad] of a 3x3 rotation matrix."""
    sin_axis = torch.stack((rot[2, 1] - rot[1, 2], rot[0, 2] - rot[2, 0], rot[1, 0] - rot[0, 1])) / 2.0
    return math.atan2(torch.linalg.norm(sin_axis).item(), (torch.trace(rot).item() - 1.0) / 2.0)


def test_transform_scheme_keeps_eef_poses_relative_to_object():
    """The transform scheme moves a source segment with the object, so each pose keeps its place on the object."""
    src_obj_pose, cur_obj_pose = _random_pose(), _random_pose()
    src_eef_poses = torch.stack([_random_pose() for _ in range(5)])

    delta_pose = get_delta_pose_with_scheme(
        src_obj_pose, cur_obj_pose, _coordination_constraint(SubTaskConstraintCoordinationScheme.TRANSFORM)
    )
    eef_poses = transform_source_data_segment_using_delta_object_pose(src_eef_poses, delta_pose)

    torch.testing.assert_close(delta_pose @ src_obj_pose, cur_obj_pose, atol=1e-5, rtol=0.0)
    torch.testing.assert_close(
        torch.linalg.inv(cur_obj_pose) @ eef_poses, torch.linalg.inv(src_obj_pose) @ src_eef_poses, atol=1e-5, rtol=0.0
    )


@pytest.mark.parametrize(
    "scheme, pos_noise_scale, rot_noise_scale",
    [
        (SubTaskConstraintCoordinationScheme.REPLAY, POS_NOISE_SCALE, 0.0),
        (SubTaskConstraintCoordinationScheme.TRANSLATE, 0.0, ROT_NOISE_SCALE),
        (SubTaskConstraintCoordinationScheme.TRANSFORM, POS_NOISE_SCALE, ROT_NOISE_SCALE),
    ],
)
def test_coordination_noise_perturbs_delta_pose_within_its_scales(scheme, pos_noise_scale, rot_noise_scale):
    """Each noise scale bounds the perturbation of its part of the delta pose and leaves the other part alone."""
    src_obj_pose, cur_obj_pose = _random_pose(), _random_pose()
    delta_pose = get_delta_pose_with_scheme(src_obj_pose, cur_obj_pose, _coordination_constraint(scheme))

    noisy_delta_pose = get_delta_pose_with_scheme(
        src_obj_pose, cur_obj_pose, _coordination_constraint(scheme, pos_noise_scale, rot_noise_scale)
    )

    pos_offset = (noisy_delta_pose[:3, 3] - delta_pose[:3, 3]).abs().max().item()
    rot_offset = noisy_delta_pose[:3, :3] @ delta_pose[:3, :3].T
    # the result stays a rigid transform
    torch.testing.assert_close(noisy_delta_pose[3], torch.tensor([0.0, 0.0, 0.0, 1.0]))
    torch.testing.assert_close(rot_offset @ rot_offset.T, torch.eye(3), atol=1e-5, rtol=0.0)
    assert torch.linalg.det(rot_offset).item() == pytest.approx(1.0, abs=1e-5)
    # three Euler rotations of at most the scale each turn the pose by at most three times the scale
    assert pos_offset <= pos_noise_scale + 1e-6
    assert _rotation_angle(rot_offset) <= 3.0 * rot_noise_scale + 1e-5
    assert (pos_offset > 1e-6) == (pos_noise_scale > 0.0)
    assert (_rotation_angle(rot_offset) > 1e-5) == (rot_noise_scale > 0.0)
