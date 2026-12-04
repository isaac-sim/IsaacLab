# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Regression coverage for the Grav gripper's imported mimic relationships."""

import newton
import pytest

from pxr import Usd

import isaaclab.sim as sim_utils

from isaaclab_assets import FLEXIV_RIZON4S_GRAV_GRIPPER_CFG

pytestmark = pytest.mark.kitless


def test_grav_mimic_joints_reference_independent_driver():
    """Newton must import all five followers with the Grav mechanism's original gearing."""
    stage = Usd.Stage.CreateInMemory()
    cfg = FLEXIV_RIZON4S_GRAV_GRIPPER_CFG.spawn
    with sim_utils.use_stage(stage):
        cfg.func("/Robot", cfg)

    builder = newton.ModelBuilder()
    builder.add_usd(stage, root_path="/Robot", load_visual_shapes=False, skip_mesh_approximation=True)
    joints = {label.rsplit("/", 1)[-1]: index for index, label in enumerate(builder.joint_label)}
    driver = joints["finger_joint"]
    assert builder.joint_mimic_joint[driver] == -1
    assert sum(reference >= 0 for reference in builder.joint_mimic_joint) == 5
    for name, multiplier in (
        ("left_outer_finger_joint", -1.0),
        ("left_inner_knuckle_joint", 1.0),
        ("right_outer_finger_joint", -1.0),
        ("right_inner_knuckle_joint", 1.0),
        ("right_outer_knuckle_joint", 1.0),
    ):
        joint = joints[name]
        assert builder.joint_mimic_joint[joint] == driver
        assert builder.joint_mimic_coeffs[joint] == pytest.approx((0.0, multiplier))
