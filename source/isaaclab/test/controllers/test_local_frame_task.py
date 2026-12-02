# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Test cases for LocalFrameTask class."""

from pathlib import Path

import numpy as np
import pinocchio as pin
import pytest

from isaaclab.controllers.pink_ik.pink_kinematics_configuration import PinkKinematicsConfiguration
from isaaclab.controllers.pink_ik.pink_tasks import LocalFrameTask

pytestmark = pytest.mark.integration


@pytest.fixture
def urdf_path():
    """Path to test URDF file."""
    return Path(__file__).parent / "urdfs" / "test_urdf_two_link_robot.urdf"


@pytest.fixture
def controlled_joint_names():
    """List of controlled joint names for testing."""
    return ["joint_1", "joint_2"]


@pytest.fixture
def pink_config(urdf_path, controlled_joint_names):
    """Create a PinkKinematicsConfiguration instance for testing."""
    return PinkKinematicsConfiguration(
        urdf_path=str(urdf_path),
        controlled_joint_names=controlled_joint_names,
    )


@pytest.fixture
def local_frame_task():
    """Create a LocalFrameTask instance for testing."""
    return LocalFrameTask(
        frame="link_2",
        base_link_frame_name="base_link",
        position_cost=1.0,
        orientation_cost=1.0,
        lm_damping=0.0,
        gain=1.0,
    )


def test_set_target_from_configuration(pink_config, local_frame_task):
    """A target taken from the current pose gives zero error, for any base link."""
    task = LocalFrameTask(frame="link_2", base_link_frame_name="link_1", position_cost=1.0, orientation_cost=1.0)
    task.set_target_from_configuration(pink_config)

    assert isinstance(task.transform_target_to_base, pin.SE3)
    assert np.allclose(task.compute_error(pink_config), 0.0, atol=1e-10)

    # The base link is the root, so the world pose of the frame is also its pose relative to the base link.
    local_frame_task.set_target(pink_config.get_transform_frame_to_world("link_2"))
    assert np.allclose(local_frame_task.compute_error(pink_config), 0.0, atol=1e-10)


def test_compute_error_with_target_set(local_frame_task, pink_config):
    """The error is the target expressed in the controlled frame, for translation and rotation."""
    target_transform = pin.SE3.Identity()
    target_transform.translation = np.array([0.1, 0.2, 0.3])
    local_frame_task.set_target(target_transform)

    # At q = 0, link_2 sits at (0, 0, 0.45) in the base link with identity orientation, so the target
    # expressed in the link_2 frame is the translation (0.1, 0.2, 0.3 - 0.45).
    error = local_frame_task.compute_error(pink_config)
    np.testing.assert_allclose(error, [0.1, 0.2, -0.15, 0.0, 0.0, 0.0], atol=1e-10)

    # A pure rotation about x at the frame origin gives a pure angular error equal to the rotation vector.
    target_transform = pin.SE3(pin.exp3(np.array([0.2, 0.0, 0.0])), np.array([0.0, 0.0, 0.45]))
    local_frame_task.set_target(target_transform)
    error = local_frame_task.compute_error(pink_config)
    np.testing.assert_allclose(error, [0.0, 0.0, 0.0, 0.2, 0.0, 0.0], atol=1e-10)


def test_target_copying_behavior(local_frame_task):
    """set_target copies the SE3, so later caller mutation does not alias the stored target."""
    original_target = pin.SE3.Identity()
    original_target.translation = np.array([0.1, 0.2, 0.3])
    original_rotation = original_target.rotation.copy()

    local_frame_task.set_target(original_target)

    original_target.translation = np.array([0.5, 0.5, 0.5])
    original_target.rotation = pin.exp3(np.array([0.5, 0.0, 0.0]))

    assert np.allclose(local_frame_task.transform_target_to_base.translation, np.array([0.1, 0.2, 0.3]))
    assert np.allclose(local_frame_task.transform_target_to_base.rotation, original_rotation)


@pytest.mark.parametrize("joint_pos", [(0.2, -0.4), (0.7, 0.5)])
def test_jacobian_matches_finite_difference_of_error(local_frame_task, pink_config, joint_pos):
    """The task Jacobian is the derivative of the base-relative task error."""
    local_frame_task.set_target(pin.SE3(pin.exp3(np.array([0.3, 0.1, 0.0])), np.array([0.1, 0.2, 0.3])))
    q0 = np.array(joint_pos, dtype=float)
    pink_config.update(q0)
    jacobian = local_frame_task.compute_jacobian(pink_config)
    error0 = local_frame_task.compute_error(pink_config)

    step = 1e-6
    finite_difference = np.zeros_like(jacobian)
    for k in range(len(q0)):
        q = q0.copy()
        q[k] += step
        pink_config.update(q)
        finite_difference[:, k] = (local_frame_task.compute_error(pink_config) - error0) / step

    np.testing.assert_allclose(jacobian, finite_difference, atol=1e-5)
