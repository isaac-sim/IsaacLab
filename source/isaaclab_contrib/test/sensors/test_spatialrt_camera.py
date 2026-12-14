# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Unit tests for SpatialRTCamera in isaaclab_contrib.sensors."""

import pathlib
import types
from unittest import mock

import pytest
import torch

from isaaclab_contrib.sensors.spatialrt_camera.spatialrt_camera import SpatialRTCamera
from isaaclab_contrib.sensors.spatialrt_camera.spatialrt_camera_cfg import SpatialRTCameraCfg


def _make_stub_spatialrt() -> types.SimpleNamespace:
    mod = types.SimpleNamespace()

    def _build_demo(path: pathlib.Path, device: str = "cpu", face_res: int = 160) -> None:
        del device, face_res
        path.write_bytes(b"stub_capsule")

    class _Cfg:
        def __init__(self, capsule_path: str, width: int, height: int, offset_pos: tuple[float, float, float]) -> None:
            self.capsule_path = capsule_path
            self.width = width
            self.height = height
            self.offset_pos = offset_pos

    class _Sensor:
        def __init__(self, cfg: _Cfg, num_envs: int, device: str) -> None:
            self.cfg = cfg
            self.num_envs = num_envs
            self.device = device

        def render_from_isaac_states(
            self, base_pos_w: torch.Tensor, base_quat_wxyz: torch.Tensor, env_origins: torch.Tensor
        ) -> torch.Tensor:
            del base_quat_wxyz, env_origins
            n = base_pos_w.shape[0]
            return torch.ones((n, self.cfg.height, self.cfg.width, 4), dtype=torch.float16)

    mod.build_demo_arena_capsule = _build_demo
    mod.SplitSpaceCameraCfg = _Cfg
    mod.SplitSpaceSensor = _Sensor
    return mod


def test_spatialrt_camera_missing_package():
    cfg = SpatialRTCameraCfg(width=64, height=64)
    with mock.patch("importlib.import_module", side_effect=ModuleNotFoundError):
        with pytest.raises(ModuleNotFoundError, match="spatialrt"):
            SpatialRTCamera(cfg=cfg, num_envs=4, device="cpu")


def test_spatialrt_camera_invalid_dimensions():
    stub = _make_stub_spatialrt()
    with pytest.raises(ValueError):
        SpatialRTCamera(cfg=SpatialRTCameraCfg(width=0, height=64), num_envs=4, device="cpu", spatialrt_module=stub)


def test_spatialrt_camera_rgbd_render():
    stub = _make_stub_spatialrt()
    cfg = SpatialRTCameraCfg(width=48, height=32)
    cam = SpatialRTCamera(cfg=cfg, num_envs=8, device="cpu", spatialrt_module=stub)
    pos = torch.zeros((8, 3), dtype=torch.float32)
    quat = torch.tensor([[1.0, 0.0, 0.0, 0.0]] * 8, dtype=torch.float32)

    out = cam.render_from_states(base_pos_w=pos, base_quat_wxyz=quat)
    assert out["rgb"].shape == (8, 32, 48, 3)
    assert out["distance_to_image_plane"].shape == (8, 32, 48, 1)
    assert cam.data.output["rgb"].dtype == torch.float16
    cam.close()
