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
        def __init__(
            self,
            cfg: _SplitSpaceCameraCfg,
            num_envs: int,
            device: str,
            dynamic_meshes: object | None = None,
        ) -> None:
            recorded["sensor_cfg"] = cfg
            recorded["sensor_num_envs"] = num_envs
            recorded["sensor_device"] = device
            recorded["sensor_dynamic_meshes"] = dynamic_meshes
            self.cfg = cfg
            self.num_envs = num_envs
            self.device = device
            self.dynamic_meshes = dynamic_meshes

        def render_from_isaac_states(
            self,
            base_pos_w: torch.Tensor,
            base_quat_wxyz: torch.Tensor,
            env_origins: torch.Tensor,
            dynamic_link_states_w: torch.Tensor | None = None,
        ) -> torch.Tensor:
            recorded["render_calls"] = int(recorded["render_calls"]) + 1
            recorded["last_batch_size"] = int(base_pos_w.shape[0])
            recorded["last_base_pos_w"] = base_pos_w.clone()
            recorded["last_base_quat_wxyz"] = base_quat_wxyz.clone()
            recorded["last_env_origins"] = env_origins.clone()
            recorded["last_origins_ptr"] = env_origins.data_ptr()
            recorded["last_dynamic_link_states_w"] = (
                None if dynamic_link_states_w is None else dynamic_link_states_w.clone()
            )
            local_pos = base_pos_w - env_origins
            n = local_pos.shape[0]
            out = torch.empty((n, self.cfg.height, self.cfg.width, 4), dtype=torch.float32, device=base_pos_w.device)
            # Distinct per-channel values modulated by local (capsule-frame) camera pose and wxyz orientation
            out[..., 0] = 0.25 + 0.05 * local_pos[:, 0].view(n, 1, 1)
            out[..., 1] = 0.50 + 0.05 * local_pos[:, 1].view(n, 1, 1)
            out[..., 2] = 0.75 + 0.05 * local_pos[:, 2].view(n, 1, 1)
            out[..., 3] = 2.50 + 0.20 * base_quat_wxyz[:, 3].view(n, 1, 1)
            if dynamic_link_states_w is not None:
                dyn_local_pos = dynamic_link_states_w[..., :3] - env_origins.unsqueeze(1)
                dyn_sum = dyn_local_pos.sum(dim=(1, 2))
                out[..., 0] = out[..., 0] + 0.02 * dyn_sum.view(n, 1, 1)
                out[..., 3] = out[..., 3] + 0.10 * dynamic_link_states_w[:, -1, 0].view(n, 1, 1)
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

        cfg = SpatialRTCameraCfg(prim_path="{ENV_REGEX_NS}/Robot", use_demo_arena=True, width=64, height=64)
        with pytest.raises(ModuleNotFoundError) as exc_info:
            SpatialRTCamera(cfg, _make_mock_sim())  # type: ignore[arg-type]
        assert exc_info.value.name == missing_name


def test_invalid_configuration_rejected_before_backend_allocation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    """Invalid dimensions, modalities, capsule/demo-arena rules, and dynamic bindings fail before backend setup."""
    recorded: dict[str, object] = {}
    monkeypatch.setitem(sys.modules, "spatialrt", _make_pose_sensitive_spatialrt_stub(recorded))
    sim = _make_mock_sim(num_envs=2)

    with pytest.raises(ValueError, match="dimensions must be positive"):
        bad_dim_cfg = SpatialRTCameraCfg(prim_path="{ENV_REGEX_NS}/Robot", use_demo_arena=True, width=0, height=64)
        SpatialRTCamera(bad_dim_cfg, sim)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="Unsupported SpatialRTCamera data_types"):
        SpatialRTCamera(
            SpatialRTCameraCfg(
                prim_path="{ENV_REGEX_NS}/Robot",
                use_demo_arena=True,
                data_types=["rgb", "semantic_segmentation"],
            ),
            sim,  # type: ignore[arg-type]
        )

    # Empty capsule_path must fail explicitly unless use_demo_arena=True is opted in.
    with pytest.raises(ValueError, match="requires capsule_path.*use_demo_arena=True"):
        SpatialRTCamera(SpatialRTCameraCfg(prim_path="{ENV_REGEX_NS}/Robot"), sim)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="cannot set both capsule_path and use_demo_arena=True"):
        SpatialRTCamera(
            SpatialRTCameraCfg(prim_path="{ENV_REGEX_NS}/Robot", capsule_path="scene.npz", use_demo_arena=True),
            sim,  # type: ignore[arg-type]
        )

    with pytest.raises(ValueError, match="dynamic_prim_paths requires dynamic_meshes"):
        SpatialRTCamera(
            SpatialRTCameraCfg(
                prim_path="{ENV_REGEX_NS}/Robot",
                use_demo_arena=True,
                dynamic_prim_paths=("{ENV_REGEX_NS}/Cube",),
            ),
            sim,  # type: ignore[arg-type]
        )

    with pytest.raises(ValueError, match="Expected 2 dynamic_prim_paths"):
        SpatialRTCamera(
            SpatialRTCameraCfg(
                prim_path="{ENV_REGEX_NS}/Robot",
                use_demo_arena=True,
                dynamic_meshes=SimpleNamespace(num_links=2),
                dynamic_prim_paths=("{ENV_REGEX_NS}/Cube",),
            ),
            sim,  # type: ignore[arg-type]
        )

    # Non-existent capsule_path fails cleanly on initialization and closes any bound FrameView.
    class _ClosingView:
        def __init__(self, prim_path: str, **kwargs: object) -> None:
            del prim_path, kwargs
            self.count = 2

        def close(self) -> None:
            recorded["missing_cap_view_closed"] = True

    monkeypatch.setattr(spatialrt_camera_mod, "FrameView", _ClosingView)
    missing_cap = tmp_path / "does_not_exist.npz"
    cam_missing = SpatialRTCamera(
        SpatialRTCameraCfg(prim_path="{ENV_REGEX_NS}/Robot", capsule_path=str(missing_cap)),
        sim,  # type: ignore[arg-type]
    )
    with pytest.raises(FileNotFoundError, match="scene capsule not found"):
        cam_missing._initialize_callback(None)
    assert recorded.get("missing_cap_view_closed") is True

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
        use_demo_arena=True,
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


def test_dynamic_prim_sync_and_manual_dynamic_poses(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    """Moving dynamic prims updates RGB-D for a stationary camera and honors partial resets and xyzw->wxyz."""
    recorded: dict[str, object] = {}
    monkeypatch.setitem(sys.modules, "spatialrt", _make_pose_sensitive_spatialrt_stub(recorded))

    capsule_file = tmp_path / "baked_scene.npz"
    capsule_file.write_bytes(b"prebaked_capsule")

    num_envs = 3
    env_origins = torch.tensor([[0.0, 0.0, 0.0], [5.0, 0.0, 0.0], [0.0, 5.0, 0.0]], dtype=torch.float32)
    sim = _make_mock_sim(num_envs=num_envs, device="cpu", env_origins=env_origins)
    half_sqrt2 = math.sqrt(0.5)

    cam_pos = torch.tensor([[-1.0, 0.0, 1.0]] * num_envs, dtype=torch.float32) + env_origins
    cam_quat = torch.tensor([[0.0, 0.0, 0.0, 1.0]] * num_envs, dtype=torch.float32)
    arm_pos = torch.tensor([[0.2, 0.0, 0.8]] * num_envs, dtype=torch.float32) + env_origins
    arm_quat = torch.tensor([[0.0, 0.0, 0.0, 1.0]] * num_envs, dtype=torch.float32)
    cube_pos = torch.tensor([[1.0, 0.0, 0.5]] * num_envs, dtype=torch.float32) + env_origins
    cube_quat = torch.tensor([[0.0, 0.0, half_sqrt2, half_sqrt2]] * num_envs, dtype=torch.float32)

    poses_by_prim = {
        "{ENV_REGEX_NS}/Camera": (cam_pos, cam_quat),
        "{ENV_REGEX_NS}/ArmLink": (arm_pos, arm_quat),
        "{ENV_REGEX_NS}/TargetCube": (cube_pos, cube_quat),
    }
    closed_prims: list[str] = []

    class _MultiFrameView:
        def __init__(self, prim_path: str, **kwargs: object) -> None:
            del kwargs
            self.prim_path = prim_path
            self.count = num_envs

        def get_world_poses(self) -> tuple[SimpleNamespace, SimpleNamespace]:
            p, q = poses_by_prim[self.prim_path]
            return SimpleNamespace(torch=p), SimpleNamespace(torch=q)

        def close(self) -> None:
            closed_prims.append(self.prim_path)

    monkeypatch.setattr(spatialrt_camera_mod, "FrameView", _MultiFrameView)

    registry_stub = SimpleNamespace(num_links=2)
    cfg = SpatialRTCameraCfg(
        prim_path="{ENV_REGEX_NS}/Camera",
        capsule_path=str(capsule_file),
        dynamic_meshes=lambda: registry_stub,
        dynamic_prim_paths=("{ENV_REGEX_NS}/ArmLink", "{ENV_REGEX_NS}/TargetCube"),
        width=16,
        height=12,
    )
    cam = SpatialRTCamera(cfg, sim)  # type: ignore[arg-type]
    cam._initialize_callback(None)
    assert recorded["sensor_dynamic_meshes"] is registry_stub
    assert "baked_path" not in recorded

    # Initial capture forwards both dynamic prim poses in wxyz quaternion order.
    rgb_before = cam.data.output["rgb"].clone()
    depth_before = cam.data.output["distance_to_image_plane"].clone()
    sent_dyn = recorded["last_dynamic_link_states_w"]
    assert isinstance(sent_dyn, torch.Tensor)
    assert sent_dyn.shape == (num_envs, 2, 7)
    torch.testing.assert_close(sent_dyn[:, 1, :3], cube_pos, atol=1e-5, rtol=1e-5)
    # xyzw (0, 0, sqrt(0.5), sqrt(0.5)) -> wxyz (sqrt(0.5), 0, 0, sqrt(0.5))
    expected_cube_wxyz = torch.tensor([[half_sqrt2, 0.0, 0.0, half_sqrt2]] * num_envs, dtype=torch.float32)
    torch.testing.assert_close(sent_dyn[:, 1, 3:7], expected_cube_wxyz, atol=1e-5, rtol=1e-5)

    # Moving the rigid object by 2 m in front of a stationary camera updates both RGB and depth.
    cube_pos[:, 0] += 2.0
    cam.update(dt=0.01)
    rgb_after = cam.data.output["rgb"].clone()
    depth_after = cam.data.output["distance_to_image_plane"].clone()
    assert not torch.allclose(rgb_after, rgb_before)
    assert not torch.allclose(depth_after, depth_before)

    # Partial reset updates only env 1's dynamic link slice while leaving envs 0 and 2 untouched.
    cube_pos[1, 0] += 3.0
    cam.reset(env_ids=[1])
    _ = cam.data
    sub_dyn = recorded["last_dynamic_link_states_w"]
    assert isinstance(sub_dyn, torch.Tensor)
    assert sub_dyn.shape == (1, 2, 7)
    torch.testing.assert_close(cam.data.output["rgb"][0], rgb_after[0])
    torch.testing.assert_close(cam.data.output["rgb"][2], rgb_after[2])
    assert not torch.allclose(cam.data.output["rgb"][1], rgb_after[1])

    # Manual render_from_poses validates shape and converts xyzw link states to wxyz.
    with pytest.raises(ValueError, match="Expected dynamic_link_states_w shape"):
        cam.render_from_poses(cam_pos, cam_quat, dynamic_link_states_w=torch.zeros((num_envs, 1, 7)))

    manual_links_xyzw = torch.cat(
        (
            torch.stack((arm_pos, cube_pos), dim=1),
            torch.stack((arm_quat, cube_quat), dim=1),
        ),
        dim=-1,
    )
    cam.render_from_poses(cam_pos, cam_quat, env_origins=env_origins, dynamic_link_states_w=manual_links_xyzw)
    manual_sent = recorded["last_dynamic_link_states_w"]
    assert isinstance(manual_sent, torch.Tensor)
    torch.testing.assert_close(manual_sent[:, 1, 3:7], expected_cube_wxyz, atol=1e-5, rtol=1e-5)

    cam.close()
    assert set(closed_prims) == set(poses_by_prim)
    assert capsule_file.exists()


def test_real_spatialrt_backend_integration(monkeypatch: pytest.MonkeyPatch) -> None:
    """Integration test against the real spatialrt CUDA backend including moving dynamic rigid objects."""
    spatialrt = pytest.importorskip("spatialrt")
    if not torch.cuda.is_available():
        pytest.skip("SpatialRT SplitSpace kernels require a CUDA GPU.")

    num_envs = 2
    sim = _make_mock_sim(num_envs=num_envs, device="cuda:0")
    cam_pos = torch.tensor([[-1.2, 0.0, 0.55], [-1.2, 0.0, 0.55]], dtype=torch.float32, device="cuda:0")
    cam_quat = torch.tensor([[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]], dtype=torch.float32, device="cuda:0")
    box_pos = torch.tensor([[0.4, 0.0, 0.55], [0.4, 2.0, 0.55]], dtype=torch.float32, device="cuda:0")
    box_quat = torch.tensor([[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]], dtype=torch.float32, device="cuda:0")

    class _CudaFrameView:
        def __init__(self, prim_path: str, **kwargs: object) -> None:
            del kwargs
            self.prim_path = prim_path
            self.count = num_envs

        def get_world_poses(self) -> tuple[SimpleNamespace, SimpleNamespace]:
            if self.prim_path.endswith("/Box"):
                return SimpleNamespace(torch=box_pos), SimpleNamespace(torch=box_quat)
            return SimpleNamespace(torch=cam_pos), SimpleNamespace(torch=cam_quat)

        def close(self) -> None:
            pass

    monkeypatch.setattr(spatialrt_camera_mod, "FrameView", _CudaFrameView)

    reg = spatialrt.DynamicMeshRegistry()
    reg.add_box_link((0.45, 0.45, 0.45), color_rgb=(0.90, 0.15, 0.10), name="box")

    cfg = SpatialRTCameraCfg(
        prim_path="{ENV_REGEX_NS}/Robot",
        use_demo_arena=True,
        dynamic_meshes=reg,
        dynamic_prim_paths=("{ENV_REGEX_NS}/Box",),
        width=64,
        height=48,
        face_res=64,
    )
    cam = SpatialRTCamera(cfg, sim)  # type: ignore[arg-type]
    try:
        cam._initialize_callback(None)
        rgb_before = cam.data.output["rgb"].clone()
        depth_before = cam.data.output["distance_to_image_plane"].clone()
        assert rgb_before.shape == (2, 48, 64, 3)
        assert depth_before.shape == (2, 48, 64, 1)
        assert torch.isfinite(rgb_before).all()
        assert (depth_before > 0.0).all()
        # Env 0 sees the box straight ahead; env 1 has it displaced 2 m laterally.
        assert not torch.equal(rgb_before[0], rgb_before[1])
        assert not torch.equal(depth_before[0], depth_before[1])

        # Move env 0's box by 2 m laterally while keeping the camera completely stationary.
        box_pos[0, 1] += 2.0
        cam.update(dt=0.01)
        rgb_after = cam.data.output["rgb"]
        depth_after = cam.data.output["distance_to_image_plane"]
        assert not torch.equal(rgb_after[0], rgb_before[0])
        assert not torch.equal(depth_after[0], depth_before[0])
        torch.testing.assert_close(rgb_after[0], rgb_after[1], atol=1e-3, rtol=1e-3)
        torch.testing.assert_close(depth_after[0], depth_after[1], atol=1e-3, rtol=1e-3)
    finally:
        cam.close()
