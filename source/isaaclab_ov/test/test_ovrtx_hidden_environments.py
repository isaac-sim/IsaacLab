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
from isaaclab_ov.renderers.ovrtx_renderer import OVRTXCameraRenderData, OVRTXLidarRenderData, OVRTXRenderer

from pxr import Usd

from isaaclab.markers import VisualizationMarkersCfg
from isaaclab.renderers import RenderContext, SensorRenderSpec
from isaaclab.scene_data import SceneDataFormat, SceneDataProvider
from isaaclab.sensors import CameraCfg
from isaaclab.sim import CuboidCfg
from isaaclab.utils.warp import ProxyArray

pytestmark = pytest.mark.ov


def test_hidden_environments_move_only_their_bodies_and_markers(monkeypatch):
    """One asynchronous write publishes bodies, markers, cameras and lidars before capture."""
    poses = np.tile(np.eye(4), (4, 1, 1))
    poses[:, 3, :3] = [[1, 2, 3], [4, 5, 6], [7, 8, 9], [10, 11, 12]]
    bodies = SceneDataFormat.TransposedMatrix44d()
    bodies.matrices = wp.array(poses, dtype=wp.mat44d, device="cpu")
    roots = [f"/World/envs/env_{i}" for i in range(3)]
    paths = [roots[0] + "/Base", roots[0] + "/Arm", roots[1] + "/Arm/Link", "/World/Ground"]
    backend = SimpleNamespace(transform_paths=paths, transforms_timestamp=0, get_transforms=lambda _: bodies)
    sim = SimpleNamespace(
        device="cpu", get_scene_data_provider=lambda: SceneDataProvider(backend), get_rendering_dt=lambda: 1.0 / 60.0
    )
    renderer = OVRTXRenderer(OVRTXRendererCfg(async_rendering=True), sim=sim)
    renderer._env_paths = roots
    native = MagicMock()
    camera_cfg = CameraCfg(prim_path="/Camera", height=1, width=1, data_types=[])
    camera_spec = SensorRenderSpec(camera_cfg, "cpu", 1, (camera_cfg.prim_path,), 1)
    camera = OVRTXCameraRenderData(camera_spec, "RenderCamera", [camera_cfg.prim_path], "all")
    lidar = OVRTXLidarRenderData("RenderLidar", 1.0 / 60.0, ["/Lidar"], 1)
    renderer._camera_render_data["/Render/Camera"] = camera
    renderer._lidar_render_data["/Render/Lidar"] = lidar
    renderer._initialized_scene = True
    monkeypatch.setattr(renderer, "_process_render_frames", MagicMock())
    renderer.scene = renderer.backend = SimpleNamespace(
        cfg=SimpleNamespace(use_ovstage=False),
        renderer=native,
        clone_copies=[],
        render_products=set(camera.render_product_paths),
        unrendered={},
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
    capture_writes: list[int] = []

    def capture(**kwargs) -> MagicMock:
        capture_writes.append(write.call_count)
        return MagicMock()

    native.step_async.side_effect = capture
    camera_position = wp.array([[13.0, 14.0, 15.0]], dtype=wp.vec3f, device="cpu")
    lidar_position = wp.array([[16.0, 17.0, 18.0]], dtype=wp.vec3f, device="cpu")
    orientation = wp.array([[0.0, 0.0, 0.0, 1.0]], dtype=wp.quatf, device="cpu")
    monkeypatch.setattr(wp, "launch", MagicMock(wraps=wp.launch))
    for index, visible in enumerate((False, True, False)):
        renderer.set_environment_visibility([True, visible, True])
        renderer.update_camera("/Render/Camera", ProxyArray(camera_position), ProxyArray(orientation), None)
        renderer.update_lidar("/Render/Lidar", ProxyArray(lidar_position), ProxyArray(orientation))
        context.update_scene_state(physics_step_count=0)
        assert write.call_count == index
        renderer.render("/Render/Camera")

    assert wp.launch.call_count == write.call_count == 3
    assert capture_writes == [1, 2, 3]
    first, shown, hidden = [call.args[0] for call in write.call_args_list]
    assert first.ptr == hidden.ptr != shown.ptr
    bound_paths = native.bind_attribute.call_args.kwargs["prim_paths"]
    body_rows = [bound_paths.index(path) for path in paths]
    sensor_paths = [camera_cfg.prim_path, *lidar.lidar_paths]
    marker_rows = [i for i, path in enumerate(bound_paths) if path not in (*paths, *sensor_paths)]
    result = hidden.numpy()
    camera_pose = np.eye(4)
    camera_pose[:3, :3] = [[0, -1, 0], [0, 0, 1], [-1, 0, 0]]
    camera_pose[3, :3] = camera_position.numpy()[0]
    np.testing.assert_array_equal(result[bound_paths.index(camera_cfg.prim_path)], camera_pose)
    lidar_pose = np.eye(4)
    lidar_pose[3, :3] = lidar_position.numpy()[0]
    np.testing.assert_array_equal(result[bound_paths.index(lidar.lidar_paths[0])], lidar_pose)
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
    context.update_scene_state(physics_step_count=0)
    write.assert_not_called()
    renderer.render("/Render/Camera")
    write.assert_called_once()
    assert capture_writes[-1] == 1
    grown = write.call_args.args[0].numpy()
    np.testing.assert_array_equal(grown[-5:, 3, :3], other.translations.numpy())
    np.testing.assert_array_equal(grown[-2, :3, :3], np.diag([-2, -3, 4]))
    np.testing.assert_array_equal(grown[-1, :3, :3], np.eye(3))

    # Body paths may exist before SDP publishes their matrices. Other poses must still reach capture.
    bodies.matrices = wp.empty(0, dtype=wp.mat44d, device="cpu")
    backend.transforms_timestamp += 1
    write.reset_mock()
    renderer.update_camera("/Render/Camera", ProxyArray(camera_position), ProxyArray(orientation), None)
    renderer.update_lidar("/Render/Lidar", ProxyArray(lidar_position), ProxyArray(orientation))
    context.update_scene_state(physics_step_count=0)
    renderer.render("/Render/Camera")
    write.assert_called_once()
    remaining_paths = native.bind_attribute.call_args.kwargs["prim_paths"]
    assert not set(paths).intersection(remaining_paths)
    remaining = write.call_args.args[0].numpy()
    np.testing.assert_array_equal(remaining[remaining_paths.index(camera_cfg.prim_path)], camera_pose)
    np.testing.assert_array_equal(remaining[remaining_paths.index(lidar.lidar_paths[0])], lidar_pose)
    np.testing.assert_array_equal(remaining[-5:, 3, :3], other.translations.numpy())

    # With no other pending poses, the unavailable body publication produces no transform write.
    renderer.marker_groups = ()
    context.update_scene_state(physics_step_count=0)
    renderer.render("/Render/Camera")
    write.assert_called_once()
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
