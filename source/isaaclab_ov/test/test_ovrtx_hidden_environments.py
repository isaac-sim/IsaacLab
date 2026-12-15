# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Unit tests for hiding the bodies and markers of cloned environments in the OVRTX scene."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch
import warp as wp

pytest.importorskip("ovrtx")

from isaaclab_ov.renderers.ovrtx_renderer import OVRTXRenderer  # noqa: E402
from isaaclab_ov.renderers.ovrtx_renderer_kernels import hide_environment_bodies_kernel  # noqa: E402

pytestmark = pytest.mark.ov


def test_hidden_environments_drop_only_their_own_bodies():
    # Row-vector matrices keep the translation in the last row; bodies 0-1 are in env 0, 2 in env 1, 3 in no env.
    poses = np.tile(np.eye(4), (4, 1, 1))
    poses[:, 3, :3] = [[1, 2, 3], [4, 5, 6], [7, 8, 9], [10, 11, 12]]
    body_envs = wp.array([0, 0, 1, 2], dtype=wp.int32, device="cpu")
    hidden = wp.array([0, 1, 0], dtype=wp.uint8, device="cpu")  # Env 1 is hidden; the last entry is "no env".
    out = wp.empty(4, dtype=wp.mat44d, device="cpu")

    wp.launch(
        hide_environment_bodies_kernel,
        4,
        [wp.array(poses, dtype=wp.mat44d, device="cpu"), body_envs, hidden, wp.float64(100.0), out],
        device="cpu",
    )

    result = out.numpy()
    np.testing.assert_allclose(result[:, 3, 2], [3, 6, 9 - 100, 12])
    np.testing.assert_allclose(result[:, 3, :2], poses[:, 3, :2])


def _renderer(visible):
    renderer = object.__new__(OVRTXRenderer)
    renderer._env_paths = ["/World/envs/env_0", "/World/envs/env_1", "/World/envs/env_2"]
    renderer._visible_envs = None if visible is None else np.asarray(visible, dtype=bool)
    renderer._hidden_marker_rows = None
    return renderer


def test_markers_of_hidden_environments_drop_below_the_scene_without_changing_the_batch():
    marker = SimpleNamespace(
        translations=torch.arange(0.0, 12.0, 2.0)[:, None].repeat(1, 3),  # 6 markers: 2 per env
        orientations=None,
        scales=None,
        marker_indices=torch.tensor([0, 1, 0, 1, 0, 1]),
    )

    translations, orientations, scales, indices = _renderer([True, False, True])._visible_marker_rows(marker)

    assert translations.shape == marker.translations.shape
    assert translations[:, 0].tolist() == marker.translations[:, 0].tolist()
    assert translations[:, 2].tolist() == [0.0, 2.0, 4.0 - 1.0e6, 6.0 - 1.0e6, 8.0, 10.0]
    assert orientations is None and scales is None
    assert indices is marker.marker_indices


def test_markers_are_untouched_when_all_environments_show_or_the_batch_is_global():
    marker = SimpleNamespace(
        translations=torch.zeros(4, 3), orientations=None, scales=None, marker_indices=None
    )  # 4 markers do not divide by 3 environments, so they are global.

    assert _renderer([True, False, True])._visible_marker_rows(marker)[0] is marker.translations
    assert _renderer([True, True, True])._visible_marker_rows(marker)[0] is marker.translations
    assert _renderer(None)._visible_marker_rows(marker)[0] is marker.translations


def test_bodies_map_to_the_environment_that_contains_their_prim_path():
    renderer = _renderer(None)
    renderer._device = "cpu"
    renderer._body_envs = None
    paths = [
        "/World/envs/env_0/Robot/base",
        "/World/envs/env_2/Robot/arm/link_3",
        "/World/envs/env_1",  # The environment root itself is not inside one.
        "/World/ground",
        "/World/envs/env_10/Robot",  # Shares a prefix with env_1 but is not env_1.
    ]
    renderer._sdp = SimpleNamespace(backend=SimpleNamespace(transform_paths=paths))

    assert renderer._body_environment_ids().numpy().tolist() == [0, 2, 3, 3, 3]


def test_hidden_poses_use_one_buffer_per_source_buffer():
    renderer = _renderer(None)
    renderer._device = "cpu"
    renderer._body_envs = wp.array([0, 1], dtype=wp.int32, device="cpu")
    renderer._hidden_matrices = {}
    renderer._hidden_envs = wp.array([1, 0, 0, 0], dtype=wp.uint8, device="cpu")
    renderer._sdp = SimpleNamespace(backend=SimpleNamespace(transform_paths=["a", "b"]))
    sources = [wp.zeros(2, dtype=wp.mat44d, device="cpu") for _ in range(2)]

    first = [renderer._hide_environment_bodies(source, None) for source in sources]
    again = [renderer._hide_environment_bodies(source, None) for source in sources]

    # An asynchronous write may still read the previous frame's copy, so alternating sources must not share one.
    assert first[0].ptr != first[1].ptr
    assert [a.ptr for a in again] == [f.ptr for f in first]


def test_an_idle_camera_is_left_out_of_steps_that_do_not_read_it():
    class Camera:  # render data is hashed by identity, as OVRTXCameraRenderData is
        def __init__(self, path):
            self.render_product_paths = [path]

    hidden, shown, first = Camera("/Render/tracker"), Camera("/Render/view"), Camera("/Render/new")
    renderer = object.__new__(OVRTXRenderer)
    renderer.backend = SimpleNamespace(
        render_products={"/Render/tracker", "/Render/view", "/Render/new"},
        idle={hidden, first},
        unrendered={first: None},
    )
    # A step that reads only the view leaves the idle tracker out, but an idle camera without a first frame stays in.
    assert renderer._step_products([shown]) == {"/Render/view", "/Render/new"}
    # A step that reads the idle camera renders it.
    assert renderer._step_products([hidden]) == {"/Render/tracker", "/Render/view", "/Render/new"}
