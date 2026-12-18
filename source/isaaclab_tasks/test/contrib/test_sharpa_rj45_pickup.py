# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Check two-way coupling at the physical RJ45 terminal."""

import numpy as np
import warp as wp

from isaaclab_tasks.contrib.gb300_sharpa_insertion import feedback


def test_rod_load_at_plug_com():
    """Transform local rod tension, shear and torque to the rigid plug's world-space COM."""
    wp.init()
    # A quarter-turn around Z rotates local +X shear to +Y. The joint is
    # 30 mm behind the COM, so the force also produces a -X moment.
    rot = wp.quat(0.0, 0.0, 2**-0.5, 2**-0.5)
    poses = wp.array(
        [wp.transform(wp.vec3(0.0, 0.0, z), rot) for z in (0.0, 0.0, 0.025)], dtype=wp.transform, device="cpu"
    )
    frames = [
        wp.array([wp.transform(wp.vec3(0.0, 0.0, z), wp.quat_identity())], dtype=wp.transform, device="cpu")
        for z in (0.02, -0.005)
    ]
    loads = wp.zeros(2, dtype=wp.spatial_vector, device="cpu")
    wp.launch(
        feedback._reaction,
        dim=1,
        inputs=[
            wp.array([[0, 1]], dtype=wp.vec2i, device="cpu"),
            wp.array([0], dtype=int, device="cpu"),
            wp.array([2], dtype=int, device="cpu"),
            *frames,
            wp.array([[0, 0, -0.01], [0, 0, 0], [0, 0, 0]], dtype=wp.vec3, device="cpu"),
            poses,
            poses,
            wp.array([[2, 0, 3]], dtype=wp.vec3, device="cpu"),
            wp.array([[0, 0, 0.001]], dtype=wp.vec3, device="cpu"),
            wp.array([0], dtype=int, device="cpu"),
            wp.zeros(6, dtype=float, device="cpu"),
            1.0 / 1920,
            wp.array([1], dtype=int, device="cpu"),
            loads,
        ],
        device="cpu",
    )
    np.testing.assert_allclose(loads.numpy()[1], [0, 2, 3, -0.06, 0, 0.001], atol=1e-6)
    np.testing.assert_array_equal(loads.numpy()[0], np.zeros(6))
