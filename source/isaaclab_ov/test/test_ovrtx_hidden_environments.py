# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Unit tests for hiding the bodies and markers of cloned environments in the OVRTX scene."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch
import warp as wp

pytest.importorskip("ovrtx")

from isaaclab_ov.renderers import OVRTXRendererCfg
from isaaclab_ov.renderers.ovrtx_renderer import OVRTXRenderer

from pxr import Usd

from isaaclab.markers import VisualizationMarkersCfg
from isaaclab.renderers import RenderContext
from isaaclab.scene_data import SceneDataFormat, SceneDataProvider
from isaaclab.sim import CuboidCfg

pytestmark = pytest.mark.ov


def test_hidden_environments_move_only_their_bodies_and_markers(monkeypatch):
    """One asynchronous write preserves the published matrices, marker layout and previous frame."""
    poses = np.tile(np.eye(4), (4, 1, 1))
    poses[:, 3, :3] = [[1, 2, 3], [4, 5, 6], [7, 8, 9], [10, 11, 12]]
    bodies = SceneDataFormat.TransposedMatrix44d()
    bodies.matrices = wp.array(poses, dtype=wp.mat44d, device="cpu")
    roots = [f"/World/envs/env_{i}" for i in range(3)]
    paths = [roots[0] + "/Base", roots[0] + "/Arm", roots[1] + "/Arm/Link", "/World/Ground"]
    backend = SimpleNamespace(transform_paths=paths, transforms_timestamp=0, get_transforms=lambda _: bodies)
    sim = SimpleNamespace(device="cpu", get_scene_data_provider=lambda: SceneDataProvider(backend))
    renderer = OVRTXRenderer(OVRTXRendererCfg(async_rendering=True), sim=sim)
    renderer._env_paths = roots
    native = MagicMock()
    renderer.scene = renderer.backend = SimpleNamespace(
        cfg=SimpleNamespace(use_ovstage=False), renderer=native, clone_copies=[]
    )
    stream = SimpleNamespace(device=wp.get_device("cpu"), cuda_stream=0)
    renderer._warp_device = SimpleNamespace(stream=stream)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: stream)
    monkeypatch.setattr(wp, "stream_from_torch", lambda value: value)
    monkeypatch.setattr(wp, "synchronize_stream", lambda stream: None)
    renderer._setup_xform_bindings(Usd.Stage.CreateInMemory())

    cfg = VisualizationMarkersCfg(prim_path="/Visuals", markers={"box": CuboidCfg(size=(1, 1, 1))})
    # Six markers belong to three environments. A group of four markers is global.
    markers = MagicMock(cfg=cfg, translations=torch.arange(6.0)[:, None].repeat(1, 3), marker_indices=None)
    markers.orientations = markers.scales = None
    other = MagicMock(cfg=cfg, translations=torch.ones(4, 3), marker_indices=None)
    # The fifth row is outside the supplied views even when a later update adds a marker.
    other.orientations = torch.tensor([[0.0, 0.0, 1.0, 0.0]]).repeat(5, 1)[:4]
    other.scales = torch.tensor([[2.0, 3.0, 4.0]]).repeat(5, 1)[:4]
    renderer.marker_groups = (markers, other)
    context = RenderContext([(renderer.cfg, renderer)])
    write = native.bind_attribute.return_value.write_async
    monkeypatch.setattr(wp, "launch", MagicMock(wraps=wp.launch))
    for visible in (False, True, False):
        renderer.set_environment_visibility([True, visible, True])
        context.update_scene_state(physics_step_count=0)

    assert wp.launch.call_count == write.call_count == 3
    first, shown, hidden = [call.args[0] for call in write.call_args_list]
    assert first.ptr == hidden.ptr != shown.ptr
    bound_paths = native.bind_attribute.call_args.kwargs["prim_paths"]
    body_rows = [bound_paths.index(path) for path in paths]
    marker_rows = [i for i, path in enumerate(bound_paths) if path not in paths]
    result = hidden.numpy()
    np.testing.assert_array_equal(result[body_rows, 3, 2], [3, 6, 9 - 1e6, 12])
    np.testing.assert_array_equal(result[body_rows, 3, :2], poses[:, 3, :2])
    np.testing.assert_array_equal(result[marker_rows[:6], 3, 2], [0, 1, 2 - 1e6, 3 - 1e6, 4, 5])
    np.testing.assert_array_equal(result[marker_rows[6:], 3, :3], np.ones((4, 3)))
    np.testing.assert_array_equal(result[marker_rows[6], :3, :3], np.diag([-2, -3, 4]))
    np.testing.assert_array_equal(shown.numpy()[body_rows], poses)
    np.testing.assert_array_equal(shown.numpy()[marker_rows[:6], 3, :3], markers.translations.numpy())
    np.testing.assert_array_equal(bodies.matrices.numpy(), poses)
    native.remove_usd.assert_not_called()

    # Growing the group with translations alone retains existing poses and uses defaults for the new row.
    other.translations = torch.full((5, 3), 7.0)
    write.reset_mock()
    renderer.update_geometries()
    write.assert_not_called()
    renderer.update_transforms()
    write.assert_called_once()
    grown = write.call_args.args[0].numpy()
    np.testing.assert_array_equal(grown[-5:, 3, :3], other.translations.numpy())
    np.testing.assert_array_equal(grown[-2, :3, :3], np.diag([-2, -3, 4]))
    np.testing.assert_array_equal(grown[-1, :3, :3], np.eye(3))
    renderer.close()


def test_bodies_map_to_the_environment_that_contains_their_prim_path():
    renderer = object.__new__(OVRTXRenderer)
    renderer._env_paths = ["/World/envs/env_0", "/World/envs/env_1", "/World/envs/env_2"]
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
