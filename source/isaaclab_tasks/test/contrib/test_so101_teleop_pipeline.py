# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Run the SO-101 Capture graphs with encoded device input and verify their action contracts."""

import math

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

pytest.importorskip("isaacteleop")

from isaacteleop.retargeting_engine.interface import ComputeContext, ExecutionEvents, ExecutionState, TensorGroup
from isaacteleop.schema import (
    ControllerInputState,
    ControllerPose,
    ControllerSnapshot,
    JointState,
    JointStateOutput,
    Point,
    Pose,
    Quaternion,
)

from isaaclab_tasks.contrib.stack.config.so101.stack_ik_abs_env_cfg import _build_so101_stack_pipeline
from isaaclab_tasks.contrib.stack.config.so101.stack_joint_teleop_env_cfg import _build_so101_joint_teleop_pipeline


def test_so101_leader_pipeline_puts_the_calibrated_closed_gripper_on_the_follower_closed_stop() -> None:
    """The leader reads 0 with its gripper closed; the follower gets its -10 deg closed stop, the arm passes through."""
    pipeline = _build_so101_joint_teleop_pipeline()
    inputs = {
        leaf.name: {name: TensorGroup(group_type) for name, group_type in leaf.input_spec().items()}
        for leaf in pipeline.get_leaf_nodes()
    }
    names = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]

    def step(positions: list[float]) -> np.ndarray:
        joints = [JointState(name, float(value)) for name, value in zip(names, positions)]
        inputs["leader"]["deviceio_joint_state"][0] = JointStateOutput(joints=joints, device_id="so101_leader")
        context = ComputeContext(execution_events=ExecutionEvents(reset=False, execution_state=ExecutionState.RUNNING))
        return np.asarray(pipeline.execute_pipeline(inputs, context)["action"][0]).copy()

    # The follower's gripper limits in so101_new_calib are -10 deg (closed) and 100 deg (open).
    arm = [0.3, -0.5, 0.7, -0.2, 0.1]
    np.testing.assert_allclose(step([*arm, 0.0]), [*arm, math.radians(-10.0)], atol=1e-6)
    np.testing.assert_allclose(step([*arm, math.radians(109.0)]), [*arm, math.radians(99.0)], atol=1e-6)


def test_so101_pipeline_tracks_engage_relative_pose_and_gripper():
    """Pose/closedness occupy the declared slots, and clutching holds the pose across release and re-engage."""
    pipeline = _build_so101_stack_pipeline()
    assert pipeline.output_types()["action"].types[0].shape == (8,)
    inputs = {
        leaf.name: {name: TensorGroup(group_type) for name, group_type in leaf.input_spec().items()}
        for leaf in pipeline.get_leaf_nodes()
    }
    inputs["world_T_anchor"]["value"][0] = np.eye(4, dtype=np.float32)
    inputs["controllers"]["deviceio_controller_left"][0] = None

    def step(position, orientation, squeeze=1.0, trigger=1.0, reset=False):
        inputs["controllers"]["deviceio_controller_right"][0] = ControllerSnapshot(
            grip_pose=ControllerPose(Pose(Point(*position), Quaternion(*orientation)), True),
            inputs=ControllerInputState(False, False, False, False, 0.0, 0.0, squeeze, trigger),
        )
        context = ComputeContext(execution_events=ExecutionEvents(reset=reset, execution_state=ExecutionState.RUNNING))
        action = pipeline.execute_pipeline(inputs, context)["action"][0]
        assert action.shape == (8,) and action.dtype == np.float32
        return action.copy()

    # Accepted seated calibration, independent of the pipeline's configured transform.
    home = [0.02061444, -0.18883384, 0.19226513, -0.26582206, -0.26582464, -0.65523561, 0.65524208, 1.0]
    home_rotation = Rotation.from_quat(home[3:7])
    # The first squeeze emits the configured home even with a rotated controller.
    np.testing.assert_allclose(step((0.2, 0.3, 0.4), (0.0, 0.0, 2**-0.5, 2**-0.5)), home, atol=1e-6)
    # Relative to the initial Z quarter-turn, this controller quaternion gives [1, 2, 3, 4] / sqrt(30).
    # The clutch applies that world-frame rotation and the controller displacement to the full home pose.
    delta = Rotation.from_quat(np.array([1, 2, 3, 4]) / np.sqrt(30))
    moved = [*np.add(home[:3], (0.1, 0.2, 0.3)), *(delta * home_rotation).as_quat(), 1.0]
    np.testing.assert_allclose(step((0.3, 0.5, 0.7), np.array([3, 1, 7, 1]) / np.sqrt(60)), moved, atol=1e-6)
    # Release at another pose, then re-engage there: the commanded arm pose stays held.
    held = [*moved[:7], 0.0]
    np.testing.assert_allclose(step((0.8, 0.9, 1.0), (0.0, 0.0, 0.0, 1.0), squeeze=0.0, trigger=0.0), held, atol=1e-6)
    np.testing.assert_allclose(step((0.8, 0.9, 1.0), (0.0, 0.0, 0.0, 1.0), trigger=0.0), held, atol=1e-6)
    np.testing.assert_allclose(step((0.8, 0.9, 1.0), (0.0, 0.0, 0.0, 1.0), reset=True), home, atol=1e-6)
