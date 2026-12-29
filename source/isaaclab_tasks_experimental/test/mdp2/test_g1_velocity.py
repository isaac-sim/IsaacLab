# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Test the foothold penalty and the symmetry of the MDP2 G1 velocity tasks."""

import numpy as np
import pytest
import torch
import warp as wp
from isaaclab_tasks_experimental.mdp2.velocity import mdp
from isaaclab_tasks_experimental.mdp2.velocity.config.g1.symmetry import reflect_joints

from isaaclab.utils.warp import convert_to_warp_mesh


def test_feet_overhang_measures_the_distance_past_a_step_edge():
    """Only a loaded sole past the edge of a step is penalized, by how far its corners reach over the edge."""
    # A platform at height 0 for x < 0, and the ground 0.2 m below it for x > 0, joined by a wall.
    x, y, z = (-1.0, 0.0, 1.0), (-1.0, 1.0), (0.0, -0.2)
    points = np.array([[x0, y0, z0] for x0, z0 in ((x[0], z[0]), (x[1], z[0]), (x[1], z[1]), (x[2], z[1])) for y0 in y])
    faces = np.array([[i, i + 2, i + 1, i + 1, i + 2, i + 3] for i in (0, 2, 4)]).reshape(-1, 3)
    cache = {
        "mesh": convert_to_warp_mesh(points, faces, device="cpu"),
        "overhang": wp.zeros(4, dtype=float, device="cpu"),
    }

    # Soles 0.2 m long: on the platform, with the front 0.05 m over the edge twice, and on the ground.
    pose = torch.tensor([[[-0.5, 0, 0, 0, 0, 0, 1]], [[-0.05, 0, 0, 0, 0, 0, 1]]] * 2, dtype=torch.float32)
    pose[2, 0, :3] = torch.tensor([0.5, 0.0, -0.2])
    force = torch.tensor([100.0, 100.0, 100.0, 1.0])[:, None, None] * torch.tensor([0.0, 0.0, 1.0])
    foot = torch.zeros(1, dtype=torch.int64)
    sole = {"sole_size": (0.2, 0.06, 0.02), "sole_offset": (0.0, 0.0, 0.01), "min_force": 20.0}
    overhang = mdp.feet_overhang.torch.compute(pose, force, foot, foot, cache, **sole)

    # The two front corners overhang by 0.05 m, and the two back corners by nothing.
    assert overhang.tolist() == pytest.approx([0.0, 0.025, 0.0, 0.0], abs=1.0e-4)


def test_joint_reflection_swaps_sides_and_negates_roll_and_yaw():
    names = ("left_knee_joint", "waist_yaw_joint", "right_knee_joint", "left_hip_roll_joint", "right_hip_roll_joint")
    index, signs = reflect_joints(names, "cpu")
    assert index.tolist() == [2, 1, 0, 4, 3]
    assert signs.tolist() == [1.0, -1.0, 1.0, -1.0, -1.0]
