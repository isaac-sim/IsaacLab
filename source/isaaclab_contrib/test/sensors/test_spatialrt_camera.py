# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Unit and optional integration tests for SpatialRTCamera in isaaclab_contrib.sensors."""

from __future__ import annotations

import builtins
import math
import pathlib
import sys
import types
from types import SimpleNamespace

import pytest
import torch

import isaaclab_contrib.sensors.spatialrt_camera.spatialrt_camera as spatialrt_camera_mod
from isaaclab.sensors import SensorBase, SensorBaseCfg
from isaaclab_contrib.sensors import SpatialRTCamera, SpatialRTCameraCfg


def _make_mock_sim(
    num_envs: int = 4,
    device: str = "cpu",
    env_origins: torch.Tensor | None = None,
) -> SimpleNamespace:
    """Create a minimal kitless SimulationContext stub supporting SensorBase lifecycle."""
    clone_plan = SimpleNamespace(
        env_template="/World/envs/env_{}",
        topology=SimpleNamespace(world_prototype_layout=[0] * num_envs),
        positions=env_origins,
    )
    scene = SimpleNamespace(env_origins=env_origins) if env_origins is not None else None
    provider = SimpleNamespace(
        backend="newton",
        get_interactive_scene=lambda: scene,
    )
    backend_mgr = SimpleNamespace(
        backend_name="newton",
        register_callback=lambda *args, **kwargs: None,
        deregister_owner=lambda *args, **kwargs: None,
    )
    vis_registry = SimpleNamespace(
        add_debug_vis_callback=lambda *args, **kwargs: None,
        clear_debug_vis_callback=lambda *args, **kwargs: None,
    )
    return SimpleNamespace(
        device=device,
        backend="newton",
        stage=None,
        backend_manager=backend_mgr,
        vis_marker_registry=vis_registry,
        get_physics_dt=lambda: 0.01,
        get_clone_plan=lambda: clone_plan,
        get_scene_data_provider=lambda: provider,
    )


def _make_pose_sensitive_spatialrt_stub(recorded: dict[str, object]) -> types.ModuleType:
    """Create a spatialrt stub whose distinct RGB-D channels depend on local (origin-subtracted) camera poses."""
    mod = types.ModuleType("spatialrt")
    recorded["render_calls"] = 0

    def _build_demo(path: pathlib.Path, device: str = "cpu", face_res: int = 160) -> pathlib.Path:
        recorded["baked_path"] = path
        recorded["baked_device"] = device
        recorded["baked_face_res"] = face_res
        path.write_bytes(b"stub_capsule")
        return path

    class _SplitSpaceCameraCfg:
        def __init__(
            self,
            capsule_path: str,
            width: int,
            height: int,
            offset_pos: tuple[float, float, float] = (0.28, 0.0, 0.12),
            offset_quat_wxyz: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0),
        ) -> None:
            self.capsule_path = capsule_path
            self.width = width
            self.height = height
            self.offset_pos = offset_pos
            self.offset_quat_wxyz = offset_quat_wxyz

    class _SplitSpaceSensor:
        def __init__(self, cfg: _SplitSpaceCameraCfg, num_envs: int, device: str) -> None:
            recorded["sensor_cfg"] = cfg
            recorded["sensor_num_envs"] = num_envs
            recorded["sensor_device"] = device
            self.cfg = cfg
            self.num_envs = num_envs
            self.device = device

        def render_from_isaac_states(
            self,
            base_pos_w: torch.Tensor,
            base_quat_wxyz: torch.Tensor,
            env_origins: torch.Tensor,
        ) -> torch.Tensor:
            recorded["render_calls"] = int(recorded["render_calls"]) + 1
            recorded["last_batch_size"] = int(base_pos_w.shape[0])
            recorded["last_base_pos_w"] = base_pos_w.clone()
            recorded["last_base_quat_wxyz"] = base_quat_wxyz.clone()
            recorded["last_env_origins"] = env_origins.clone()
            recorded["last_origins_ptr"] = env_origins.data_ptr()
            local_pos = base_pos_w - env_origins
            n = local_pos.shape[0]
            out = torch.empty((n, self.cfg.height, self.cfg.width, 4), dtype=torch.float32, device=base_pos_w.device)
            # Distinct per-channel values modulated by local (capsule-frame) camera pose and wxyz orientation
            out[..., 0] = 0.25 + 0.05 * local_pos[:, 0].view(n, 1, 1)
            out[..., 1] = 0.50 + 0.05 * local_pos[:, 1].view(n, 1, 1)
            out[..., 2] = 0.75 + 0.05 * local_pos[:, 2].view(n, 1, 1)
            out[..., 3] = 2.50 + 0.20 * base_quat_wxyz[:, 3].view(n, 1, 1)
            return out

    mod.build_demo_arena_capsule = _build_demo  # type: ignore[attr-defined]
    mod.SplitSpaceCameraCfg = _SplitSpaceCameraCfg  # type: ignore[attr-defined]
    mod.SplitSpaceSensor = _SplitSpaceSensor  # type: ignore[attr-defined]
    return mod


def test_missing_spatialrt_propagates_original_import_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """Missing spatialrt or transitive dependency propagates the original ModuleNotFoundError.name."""
    real_import = builtins.__import__

    for missing_name in ("spatialrt", "spatialrt_transitive_dep"):

        def _fake_import(name: str, *args: object, **kwargs: object) -> object:
            if name == "spatialrt":
                raise ModuleNotFoundError(f"No module named '{missing_name}'", name=missing_name)
            return real_import(name, *args, **kwargs)

        monkeypatch.delitem(sys.modules, "spatialrt", raising=False)
        monkeypatch.setattr(builtins, "__import__", _fake_import)

        cfg = SpatialRTCameraCfg(prim_path="{ENV_REGEX_NS}/Robot", width=64, height=64)
        with pytest.raises(ModuleNotFoundError) as exc_info:
            SpatialRTCamera(cfg, _make_mock_sim())  # type: ignore[arg-type]
        assert exc_info.value.name == missing_name


def test_invalid_configuration_rejected_before_backend_allocation(monkeypatch: pytest.MonkeyPatch) -> None:
    """Invalid dimensions and unsupported modalities fail before capsule baking or sensor allocation."""
    recorded: dict[str, object] = {}
    monkeypatch.setitem(sys.modules, "spatialrt", _make_pose_sensitive_spatialrt_stub(recorded))
    sim = _make_mock_sim(num_envs=2)

    with pytest.raises(ValueError, match="dimensions must be positive"):
        bad_dim_cfg = SpatialRTCameraCfg(prim_path="{ENV_REGEX_NS}/Robot", width=0, height=64)
        SpatialRTCamera(bad_dim_cfg, sim)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="Unsupported SpatialRTCamera data_types"):
        SpatialRTCamera(
            SpatialRTCameraCfg(prim_path="{ENV_REGEX_NS}/Robot", data_types=["rgb", "semantic_segmentation"]),
            sim,  # type: ignore[arg-type]
        )

    assert "baked_path" not in recorded
    assert "sensor_cfg" not in recorded


def test_scene_lifecycle_mount_pose_origins_and_sampling_schedule(monkeypatch: pytest.MonkeyPatch) -> None:
    """SensorBase lifecycle honors env_origins, update_period masks, partial resets, and xyzw mount offsets."""
    recorded: dict[str, object] = {}
    monkeypatch.setitem(sys.modules, "spatialrt", _make_pose_sensitive_spatialrt_stub(recorded))

    num_envs = 3
    env_origins = torch.tensor([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [0.0, -10.0, 0.0]], dtype=torch.float32)
    sim = _make_mock_sim(num_envs=num_envs, device="cpu", env_origins=env_origins)
    half_sqrt2 = math.sqrt(0.5)

    # Identical local parent poses across cloned environments, displaced in world space by env_origins.
    local_parent_pos = torch.tensor([[1.0, 2.0, 0.5]] * num_envs, dtype=torch.float32)
    parent_pos = local_parent_pos + env_origins
    parent_quat_xyzw = torch.tensor([[0.0, 0.0, half_sqrt2, half_sqrt2]] * num_envs, dtype=torch.float32)

    class _FakeFrameView:
        def __init__(self, prim_path: str, **kwargs: object) -> None:
            del prim_path, kwargs
            self.count = num_envs

        def get_world_poses(self) -> tuple[SimpleNamespace, SimpleNamespace]:
            return SimpleNamespace(torch=parent_pos), SimpleNamespace(torch=parent_quat_xyzw)

        def close(self) -> None:
            recorded["view_closed"] = True

    monkeypatch.setattr(spatialrt_camera_mod, "FrameView", _FakeFrameView)

    cfg = SpatialRTCameraCfg(
        prim_path="{ENV_REGEX_NS}/Robot",
        update_period=0.10,
        width=24,
        height=16,
        offset=SpatialRTCameraCfg.OffsetCfg(
            pos=(1.0, 0.0, 0.4),
            rot=(0.0, 0.0, half_sqrt2, half_sqrt2),
        ),
    )
    assert issubclass(SpatialRTCameraCfg, SensorBaseCfg)
    assert issubclass(SpatialRTCamera, SensorBase)

    cam = SpatialRTCamera(cfg, sim)  # type: ignore[arg-type]
    cam._initialize_callback(None)
    assert cam.is_initialized
    assert cam.num_instances == num_envs

    # Initial read refreshes all environments using scene env_origins while publishing world camera poses.
    data = cam.data
    assert recorded["render_calls"] == 1
    expected_cam_pos = parent_pos + torch.tensor([[0.0, 1.0, 0.4]], dtype=torch.float32)
    expected_cam_quat_xyzw = torch.tensor([[0.0, 0.0, 1.0, 0.0]] * num_envs, dtype=torch.float32)
    expected_cam_quat_wxyz = torch.tensor([[0.0, 0.0, 0.0, 1.0]] * num_envs, dtype=torch.float32)

    assert data.pos_w is not None and data.quat_w_world is not None
    torch.testing.assert_close(data.pos_w, expected_cam_pos, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(data.quat_w_world, expected_cam_quat_xyzw, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(recorded["last_env_origins"], env_origins, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(recorded["last_base_quat_wxyz"], expected_cam_quat_wxyz, atol=1e-5, rtol=1e-5)

    # Identical local camera poses across cloned environments render identical RGB-D frames.
    rgb = data.output["rgb"]
    depth = data.output["distance_to_image_plane"]
    assert rgb.shape == (num_envs, 16, 24, 3)
    assert depth.shape == (num_envs, 16, 24, 1)
    torch.testing.assert_close(rgb[0, 0, 0], torch.tensor([0.25 + 0.05 * 1.0, 0.50 + 0.05 * 3.0, 0.75 + 0.05 * 0.9]))
    torch.testing.assert_close(rgb[0], rgb[1])
    torch.testing.assert_close(rgb[0], rgb[2])
    torch.testing.assert_close(depth[0, 0, 0], torch.tensor([2.50 + 0.20 * 1.0]))

    # Sub-period step (dt=0.02 < update_period=0.10): no environments are due, so reading data skips rendering.
    parent_pos[:, 0] += 4.0
    cam.update(dt=0.02)
    _ = cam.data
    assert recorded["render_calls"] == 1

    # Partial reset on env 1 marks only env 1 due; reading data refreshes env 1 while keeping envs 0 and 2 cached.
    env0_rgb_before = data.output["rgb"][0].clone()
    env2_pos_before = data.pos_w[2].clone()
    cam.reset(env_ids=[1])
    _ = cam.data
    assert recorded["render_calls"] == 2
    assert recorded["last_batch_size"] == 1
    torch.testing.assert_close(cam.data.output["rgb"][0], env0_rgb_before)
    torch.testing.assert_close(cam.data.pos_w[2], env2_pos_before)
    assert not torch.allclose(cam.data.output["rgb"][1], env0_rgb_before)

    # Direct render_from_poses reuses internal zero-origin buffer and snapshots poses against caller mutation.
    caller_pos = local_parent_pos.clone()
    caller_quat = parent_quat_xyzw.clone()
    cam.render_from_poses(caller_pos, caller_quat)
    first_zero_ptr = recorded["last_origins_ptr"]
    cam.render_from_poses(caller_pos, caller_quat)
    assert recorded["last_origins_ptr"] == first_zero_ptr
    saved_pos = cam.data.pos_w.clone()
    saved_quat = cam.data.quat_w_world.clone()
    caller_pos.fill_(99.0)
    caller_quat.fill_(0.0)
    torch.testing.assert_close(cam.data.pos_w, saved_pos, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(cam.data.quat_w_world, saved_quat, atol=1e-5, rtol=1e-5)

    baked_dir = pathlib.Path(str(recorded["baked_path"])).parent
    assert baked_dir.exists()
    cam.close()
    assert recorded.get("view_closed") is True
    assert not baked_dir.exists()


def test_real_spatialrt_backend_integration(monkeypatch: pytest.MonkeyPatch) -> None:
    """Integration test against the real spatialrt CUDA backend when installed on a GPU runner."""
    pytest.importorskip("spatialrt")
    if not torch.cuda.is_available():
        pytest.skip("SpatialRT SplitSpace kernels require a CUDA GPU.")

    num_envs = 2
    sim = _make_mock_sim(num_envs=num_envs, device="cuda:0")
    poses_pos = torch.tensor([[-1.2, 0.0, 0.55], [0.8, 0.5, 0.55]], dtype=torch.float32, device="cuda:0")
    poses_quat = torch.tensor([[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.7071068, 0.7071068]], device="cuda:0")

    class _CudaFrameView:
        def __init__(self, prim_path: str, **kwargs: object) -> None:
            del prim_path, kwargs
            self.count = num_envs

        def get_world_poses(self) -> tuple[SimpleNamespace, SimpleNamespace]:
            return SimpleNamespace(torch=poses_pos), SimpleNamespace(torch=poses_quat)

        def close(self) -> None:
            pass

    monkeypatch.setattr(spatialrt_camera_mod, "FrameView", _CudaFrameView)

    cfg = SpatialRTCameraCfg(prim_path="{ENV_REGEX_NS}/Robot", width=64, height=48, face_res=64)
    cam = SpatialRTCamera(cfg, sim)  # type: ignore[arg-type]
    try:
        cam._initialize_callback(None)
        out = cam.data.output
        assert out["rgb"].shape == (2, 48, 64, 3)
        assert out["distance_to_image_plane"].shape == (2, 48, 64, 1)
        assert torch.isfinite(out["rgb"]).all()
        assert (out["distance_to_image_plane"] > 0.0).all()
        assert not torch.equal(out["rgb"][0], out["rgb"][1])
    finally:
        cam.close()
