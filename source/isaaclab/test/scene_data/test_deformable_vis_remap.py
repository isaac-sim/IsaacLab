# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Unit tests for volume deformable sim-to-visual remapping."""

from __future__ import annotations

import numpy as np
import pytest
import warp as wp

from isaaclab.scene_data.deformable_vis_remap import build_volume_vis_barycentric_remap

pytestmark = pytest.mark.usefixtures("wp_init")


@pytest.fixture
def wp_init():
    wp.init()


def test_build_volume_vis_barycentric_remap_embeds_vis_vertex_in_tet():
    sim_vertices = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )
    tet_indices = np.array([0, 1, 2, 3], dtype=np.int32)
    vis_vertices = np.array([[0.25, 0.25, 0.25]], dtype=np.float32)

    remap = build_volume_vis_barycentric_remap(sim_vertices, tet_indices, vis_vertices)
    assert remap is not None
    assert remap.tet_vertex_indices.shape == (1, 4)
    assert remap.bary_weights.shape == (1, 4)
    np.testing.assert_allclose(remap.bary_weights.numpy()[0], [0.25, 0.25, 0.25, 0.25], atol=1e-4)


def test_build_volume_vis_barycentric_remap_warns_far_outside_hull_vertex(caplog):
    sim_vertices = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )
    tet_indices = np.array([0, 1, 2, 3], dtype=np.int32)
    with caplog.at_level("WARNING", logger="isaaclab.scene_data.deformable_vis_remap"):
        # Marginally outside (min weight -0.2): embedded without a warning.
        marginal = np.array([[0.4, 0.4, 0.4]], dtype=np.float32)
        assert build_volume_vis_barycentric_remap(sim_vertices, tet_indices, marginal) is not None
        assert not caplog.records
        far = np.array([[2.0, 2.0, 2.0]], dtype=np.float32)
        assert build_volume_vis_barycentric_remap(sim_vertices, tet_indices, far) is not None

    assert any("extrapolated" in record.message for record in caplog.records)


def test_build_volume_vis_barycentric_remap_embeds_submillimeter_tet():
    """A 0.1 mm tet is not rejected as degenerate."""
    scale = 1.0e-5
    sim_vertices = scale * np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32
    )
    tet_indices = np.array([0, 1, 2, 3], dtype=np.int32)
    vis_vertices = np.array([[0.25 * scale] * 3], dtype=np.float32)

    remap = build_volume_vis_barycentric_remap(sim_vertices, tet_indices, vis_vertices)

    assert remap is not None
    np.testing.assert_allclose(remap.bary_weights.numpy()[0], [0.25, 0.25, 0.25, 0.25], atol=1e-4)


def test_build_volume_vis_barycentric_remap_assigns_far_vertex_with_spatial_filter():
    """A vertex beyond the spatial filter's margin is still embedded in a large remap."""
    sim_vertices = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    tet_indices = np.array([0, 1, 2, 3], dtype=np.int32)
    vis_vertices = np.full((10_001, 3), 0.25, dtype=np.float32)
    vis_vertices[-1] = 3.0

    assert build_volume_vis_barycentric_remap(sim_vertices, tet_indices, vis_vertices) is not None
