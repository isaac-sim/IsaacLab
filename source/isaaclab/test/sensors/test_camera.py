# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

# ignore private usage of variables warning
# pyright: reportPrivateUsage=none

from types import SimpleNamespace

from isaaclab_ov.physics import OvPhysxCfg
from isaaclab_ov.renderers import OVRTXRendererCfg

from isaaclab.sim import SimulationCfg
from isaaclab.test.utils import launch_test_simulation, resolve_test_sim_device
from isaaclab.utils import replace

launch_test_simulation(SimpleNamespace(sim=SimulationCfg(physics=OvPhysxCfg()), renderer=OVRTXRendererCfg()))

import copy
import random

import numpy as np
import pytest
import scipy.spatial.transform as tf
import torch
import warp as wp

from pxr import Gf, Usd, UsdGeom

import isaaclab.sim as sim_utils
from isaaclab import cloner
from isaaclab.assets import AssetBaseCfg
from isaaclab.sensors.camera import Camera, CameraCfg
from isaaclab.test.utils import DeviceScope, test_devices

pytestmark = [pytest.mark.integration, pytest.mark.rendering, pytest.mark.kitless, pytest.mark.ov]

# sample camera poses
POSITION = (2.5, 2.5, 2.5)
# Quaternions in xyzw format
QUAT_ROS = (0.33985114, 0.82047325, -0.42470819, -0.17591989)
QUAT_OPENGL = (0.17591988, 0.42470818, 0.82047324, 0.33985113)
QUAT_WORLD = (-0.27984815, -0.1159169, 0.88047623, -0.3647052)


def _assert_quat_close(actual, expected, **kwargs):
    """Assert quaternions match while allowing the equivalent negated representation."""
    if hasattr(actual, "torch"):
        actual = actual.torch
    if hasattr(expected, "torch"):
        expected = expected.torch
    actual = torch.as_tensor(actual)
    expected = torch.as_tensor(expected, dtype=actual.dtype, device=actual.device)
    expected = torch.where((actual * expected).sum(dim=-1, keepdim=True) < 0.0, -expected, expected)
    torch.testing.assert_close(actual, expected, **kwargs)


# NOTE: setup and teardown are own function to allow calling them in the tests

# resolutions
HEIGHT = 240
WIDTH = 320


def setup() -> tuple[sim_utils.SimulationContext, CameraCfg, float]:
    camera_cfg = CameraCfg(
        height=HEIGHT,
        width=WIDTH,
        prim_path="/World/Camera",
        update_period=0,
        data_types=["distance_to_image_plane"],
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=24.0, focus_distance=400.0, horizontal_aperture=20.955, clipping_range=(0.1, 1.0e5)
        ),
    )
    # Create a new stage
    sim_utils.create_new_stage()
    # Simulation time-step
    dt = 0.01
    sim_cfg = sim_utils.SimulationCfg(dt=dt, device=resolve_test_sim_device(), physics=OvPhysxCfg())
    sim = sim_utils.SimulationContext(sim_cfg)
    # populate scene
    _populate_scene()
    return sim, camera_cfg, dt


def teardown(sim: sim_utils.SimulationContext):
    # Cleanup
    # stop simulation
    sim.stop()
    # clear the stage
    sim.clear_instance()


@pytest.fixture
def setup_sim_camera():
    """Create a simulation context."""
    sim, camera_cfg, dt = setup()
    yield sim, camera_cfg, dt
    teardown(sim)


def test_camera_init(setup_sim_camera):
    """Test camera initialization."""
    # Create camera configuration
    sim, camera_cfg, dt = setup_sim_camera
    # Create camera
    camera = Camera(camera_cfg)
    # Play sim
    sim.reset()
    # Check if camera is initialized
    assert camera.is_initialized
    # Check if camera prim is set correctly and that it is a camera prim
    assert camera._sensor_prims[0].GetPath().pathString == camera_cfg.prim_path
    assert isinstance(camera._sensor_prims[0], UsdGeom.Camera)

    # Check buffers that exist and have correct shapes
    assert camera.data.pos_w.torch.shape == (1, 3)
    assert camera.data.quat_w_ros.torch.shape == (1, 4)
    assert camera.data.quat_w_world.torch.shape == (1, 4)
    assert camera.data.quat_w_opengl.torch.shape == (1, 4)
    assert camera.data.intrinsic_matrices.torch.shape == (1, 3, 3)
    assert camera.data.image_shape == (camera_cfg.height, camera_cfg.width)
    assert camera.data.info == {camera_cfg.data_types[0]: None}
    assert "Camera" in str(camera)

    # Simulate physics
    for _ in range(10):
        # perform rendering
        sim.step()
        # update camera
        camera.update(sim.cfg.dt)
        # check image data
        for im_data in camera.data.output.values():
            assert im_data.shape == (1, camera_cfg.height, camera_cfg.width, 1)


def test_camera_init_offset(setup_sim_camera):
    """Test camera initialization with offset using different conventions."""
    sim, camera_cfg, dt = setup_sim_camera
    # define the same offset in all conventions
    # -- ROS convention
    cam_cfg_offset_ros = copy.deepcopy(camera_cfg)
    cam_cfg_offset_ros.update_latest_camera_pose = True
    cam_cfg_offset_ros.offset = CameraCfg.OffsetCfg(
        pos=POSITION,
        rot=QUAT_ROS,
        convention="ros",
    )
    cam_cfg_offset_ros.prim_path = "/World/CameraOffsetRos"
    camera_ros = Camera(cam_cfg_offset_ros)
    # -- OpenGL convention
    cam_cfg_offset_opengl = copy.deepcopy(camera_cfg)
    cam_cfg_offset_opengl.update_latest_camera_pose = True
    cam_cfg_offset_opengl.offset = CameraCfg.OffsetCfg(
        pos=POSITION,
        rot=QUAT_OPENGL,
        convention="opengl",
    )
    cam_cfg_offset_opengl.prim_path = "/World/CameraOffsetOpengl"
    camera_opengl = Camera(cam_cfg_offset_opengl)
    # -- World convention
    cam_cfg_offset_world = copy.deepcopy(camera_cfg)
    cam_cfg_offset_world.update_latest_camera_pose = True
    cam_cfg_offset_world.offset = CameraCfg.OffsetCfg(
        pos=POSITION,
        rot=QUAT_WORLD,
        convention="world",
    )
    cam_cfg_offset_world.prim_path = "/World/CameraOffsetWorld"
    camera_world = Camera(cam_cfg_offset_world)

    # play sim
    sim.reset()

    # retrieve camera pose using USD API
    prim_tf_ros = camera_ros._sensor_prims[0].ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    prim_tf_opengl = camera_opengl._sensor_prims[0].ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    prim_tf_world = camera_world._sensor_prims[0].ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    # convert them from column-major to row-major
    prim_tf_ros = np.transpose(prim_tf_ros)
    prim_tf_opengl = np.transpose(prim_tf_opengl)
    prim_tf_world = np.transpose(prim_tf_world)

    # check that all transforms are set correctly
    np.testing.assert_allclose(prim_tf_ros[0:3, 3], cam_cfg_offset_ros.offset.pos)
    np.testing.assert_allclose(prim_tf_opengl[0:3, 3], cam_cfg_offset_opengl.offset.pos)
    np.testing.assert_allclose(prim_tf_world[0:3, 3], cam_cfg_offset_world.offset.pos)
    # scipy's as_quat() returns xyzw format, which matches our config format
    np.testing.assert_allclose(
        tf.Rotation.from_matrix(prim_tf_ros[:3, :3]).as_quat(),
        cam_cfg_offset_opengl.offset.rot,
        rtol=1e-5,
    )
    np.testing.assert_allclose(
        tf.Rotation.from_matrix(prim_tf_opengl[:3, :3]).as_quat(),
        cam_cfg_offset_opengl.offset.rot,
        rtol=1e-5,
    )
    np.testing.assert_allclose(
        tf.Rotation.from_matrix(prim_tf_world[:3, :3]).as_quat(),
        cam_cfg_offset_opengl.offset.rot,
        rtol=1e-5,
    )

    # check if transform correctly set in output
    np.testing.assert_allclose(camera_ros.data.pos_w[0].cpu().numpy(), cam_cfg_offset_ros.offset.pos, rtol=1e-5)
    _assert_quat_close(camera_ros.data.quat_w_ros[0], QUAT_ROS, rtol=1e-5, atol=1e-5)
    _assert_quat_close(camera_ros.data.quat_w_opengl[0], QUAT_OPENGL, rtol=1e-5, atol=1e-5)
    _assert_quat_close(camera_ros.data.quat_w_world[0], QUAT_WORLD, rtol=1e-5, atol=1e-5)


def test_camera_init_intrinsic_matrix(setup_sim_camera):
    """Test camera initialization from intrinsic matrix."""
    sim, camera_cfg, dt = setup_sim_camera
    # get the first camera
    camera_1 = Camera(cfg=camera_cfg)
    # get intrinsic matrix
    sim.reset()
    intrinsic_matrix = camera_1.data.intrinsic_matrices[0].cpu().flatten().tolist()
    teardown(sim)
    # reinit the first camera
    sim, camera_cfg, dt = setup()
    camera_1 = Camera(cfg=camera_cfg)
    # initialize from intrinsic matrix
    intrinsic_camera_cfg = CameraCfg(
        height=HEIGHT,
        width=WIDTH,
        prim_path="/World/Camera_2",
        update_period=0,
        data_types=["distance_to_image_plane"],
        spawn=sim_utils.PinholeCameraCfg.from_intrinsic_matrix(
            intrinsic_matrix=intrinsic_matrix,
            width=WIDTH,
            height=HEIGHT,
            focal_length=24.0,
            focus_distance=400.0,
            clipping_range=(0.1, 1.0e5),
        ),
    )
    camera_2 = Camera(cfg=intrinsic_camera_cfg)

    # play sim
    sim.reset()

    # update cameras
    camera_1.update(dt)
    camera_2.update(dt)

    # check image data
    torch.testing.assert_close(
        camera_1.data.output["distance_to_image_plane"],
        camera_2.data.output["distance_to_image_plane"],
        rtol=5e-3,
        atol=1e-4,
    )
    # check that both intrinsic matrices are the same
    torch.testing.assert_close(
        camera_1.data.intrinsic_matrices[0],
        camera_2.data.intrinsic_matrices[0],
        rtol=5e-3,
        atol=1e-4,
    )


def test_camera_set_world_poses(setup_sim_camera):
    """Pose writes refresh poses and pixels on the next lazy read, without advancing simulation.

    Uses the default ``update_latest_camera_pose=False``: pose writes must reach the buffers regardless.
    """
    sim, camera_cfg, dt = setup_sim_camera
    # init camera
    camera = Camera(camera_cfg)
    # play sim
    sim.reset()
    camera.data
    frame = camera.frame.torch.clone()

    position = np.asarray([POSITION], dtype=np.float32)
    orientation = np.asarray([QUAT_WORLD], dtype=np.float32)
    # set new pose
    camera.set_world_poses(position, orientation, convention="world")

    # check if transform correctly set in output
    np.testing.assert_allclose(camera.data.pos_w.warp.numpy(), position)
    _assert_quat_close(camera.data.quat_w_world.warp.numpy(), orientation, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(camera.frame.torch, frame + 1)

    # set a pose from eye/target
    eyes_np = np.asarray([POSITION], dtype=np.float32)
    targets_np = np.asarray([[0.0, 0.0, 0.0]], dtype=np.float32)
    eyes = torch.tensor(eyes_np, dtype=torch.float32, device=camera.device)
    quat_ros_gt = torch.tensor([QUAT_ROS], dtype=torch.float32, device=camera.device)
    camera.set_world_poses_from_view(eyes_np, targets_np)

    # check if transform correctly set in output
    torch.testing.assert_close(camera.data.pos_w.torch, eyes)
    _assert_quat_close(camera.data.quat_w_ros.torch, quat_ros_gt)
    torch.testing.assert_close(camera.frame.torch, frame + 2)


def test_intrinsic_matrix(setup_sim_camera):
    """Runtime calibration changes pixels without USD authoring and can be restored."""
    sim, camera_cfg, dt = setup_sim_camera
    camera_cfg.update_latest_camera_pose = True
    camera_cfg.offset = CameraCfg.OffsetCfg(pos=(0.0, 0.0, 15.0), convention="opengl")
    target = sim_utils.CuboidCfg(size=(1.0, 1.0, 1.0))
    target.func("/World/CalibrationTarget", target, translation=(0.0, 0.0, 10.0))
    camera = Camera(camera_cfg)
    sim.reset()

    def width():
        for _ in range(4):
            sim.step()
            camera.update(dt, force_recompute=True)
        depth = camera.data.output["distance_to_image_plane"].torch[..., 0]
        return ((depth > 4.0) & (depth < 6.0)).any(dim=1).sum(dim=1).float()

    before = width()
    assert (before > 20).all()
    original = camera.data.intrinsic_matrices.torch.clone()
    wider = original.clone()
    wider[:, 0, 0] *= 0.5
    wider[:, 1, 1] *= 0.5
    authored = [attr.Get() for attr in camera._sensor_prims[0].GetPrim().GetAttributes()]
    camera.set_intrinsic_matrices(wider)
    torch.testing.assert_close(width(), before * 0.5, atol=2.0, rtol=0.0)
    torch.testing.assert_close(camera.data.intrinsic_matrices.torch, wider)
    assert [attr.Get() for attr in camera._sensor_prims[0].GetPrim().GetAttributes()] == authored

    camera.set_intrinsic_matrices(original)
    torch.testing.assert_close(width(), before)


def test_camera_resolution_albedo_only(setup_sim_camera):
    """Test albedo-only cameras produce albedo content with the correct shape and dtype."""
    # Add all types
    sim, camera_cfg, dt = setup_sim_camera
    camera_cfg.data_types = ["albedo"]
    # Create camera
    camera = Camera(camera_cfg)

    # Play sim
    sim.reset()

    camera.update(dt)

    # expected sizes
    hw_4c_shape = (1, camera_cfg.height, camera_cfg.width, 4)
    # access image data and compare shapes
    output = camera.data.output
    assert output["albedo"].shape == hw_4c_shape
    # access image data and compare dtype
    assert output["albedo"].dtype == wp.uint8
    # albedo is still produced when it is the only color-like output requested
    assert (output["albedo"] / 255.0).mean() > 0.0


@pytest.mark.parametrize(
    "data_type",
    ["simple_shading_constant_diffuse", "simple_shading_diffuse_mdl", "simple_shading_full_mdl"],
)
def test_camera_resolution_simple_shading_only(setup_sim_camera, data_type):
    """Test camera resolution is correctly set for simple shading only."""
    # Add all types
    sim, camera_cfg, dt = setup_sim_camera
    camera_cfg.data_types = [data_type]
    # Create camera
    camera = Camera(camera_cfg)

    # Play sim
    sim.reset()

    camera.update(dt)

    # expected sizes
    hw_3c_shape = (1, camera_cfg.height, camera_cfg.width, 3)
    # access image data and compare shapes
    output = camera.data.output
    assert output[data_type].shape == hw_3c_shape
    # access image data and compare dtype
    assert output[data_type].dtype == wp.uint8


def setup_with_device(device, num_envs: int = 1) -> tuple[sim_utils.SimulationContext, CameraCfg, float]:
    camera_cfg = CameraCfg(
        height=128,
        width=256,
        offset=CameraCfg.OffsetCfg(pos=(0.0, 0.0, 4.0), rot=(0.0, 1.0, 0.0, 0.0), convention="ros"),
        prim_path="/World/Camera",
        update_period=0,
        data_types=["rgb", "distance_to_camera"],
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=24.0, focus_distance=400.0, horizontal_aperture=20.955, clipping_range=(0.1, 1.0e5)
        ),
    )
    sim_utils.create_new_stage()
    dt = 0.01
    sim_cfg = sim_utils.SimulationCfg(dt=dt, device=device, physics=OvPhysxCfg())
    sim = sim_utils.SimulationContext(sim_cfg)
    if num_envs > 1:
        # A camera outside the environment namespace has one shared row, so give each environment its own.
        camera_cfg.prim_path = "/World/envs/env_.*/CameraSensor"
        _populate_scene(num_envs, [camera_cfg])
    else:
        _populate_scene()
    return sim, camera_cfg, dt


@pytest.fixture(scope="function")
def setup_camera_device(device):
    """Fixture with explicit device parametrization for GPU testing."""
    sim, camera_cfg, dt = setup_with_device(device)
    yield sim, camera_cfg, dt
    teardown(sim)


@pytest.fixture(scope="function")
def setup_multi_env_camera(device):
    """Fixture with one camera in each of nine environments."""
    sim, camera_cfg, dt = setup_with_device(device, num_envs=9)
    yield sim, camera_cfg, dt
    teardown(sim)


# OVRTX renders on the simulation device, so the rendering tests need a GPU.
@pytest.mark.parametrize("device", test_devices(DeviceScope.DEFAULT_CUDA))
def test_camera_multi_regex_init(setup_multi_env_camera, device, monkeypatch):
    """Test multi-camera initialization with regex prim paths and content validation."""
    sim, camera_cfg, dt = setup_multi_env_camera

    num_cameras = 9
    camera = Camera(camera_cfg)

    sim.reset()

    assert camera.is_initialized
    camera.frame.torch.fill_(7)
    camera.reset(slice(1, None, 2))
    torch.testing.assert_close(camera.frame.torch[::2], torch.full((5,), 7, device=device, dtype=torch.int64))
    torch.testing.assert_close(camera.frame.torch[1::2], torch.zeros(4, device=device, dtype=torch.int64))
    # a mask on another device resets the same rows; strict launches reject a CPU array on CUDA
    camera.frame.torch.fill_(7)
    with pytest.MonkeyPatch.context() as strict:
        strict.setattr(wp.config, "launch_array_access_mode", wp.config.LaunchArrayAccessMode.STRICT)
        camera.reset(env_mask=wp.array([i == 0 for i in range(num_cameras)], dtype=wp.bool, device="cpu"))
    assert camera.frame.torch.tolist() == [0] + [7] * (num_cameras - 1)
    assert isinstance(camera._sensor_prims[0], UsdGeom.Camera)

    assert camera.data.pos_w.torch.shape == (num_cameras, 3)
    assert camera.data.quat_w_ros.torch.shape == (num_cameras, 4)
    assert camera.data.quat_w_world.torch.shape == (num_cameras, 4)
    assert camera.data.quat_w_opengl.torch.shape == (num_cameras, 4)
    assert camera.data.intrinsic_matrices.torch.shape == (num_cameras, 3, 3)
    assert camera.data.image_shape == (camera_cfg.height, camera_cfg.width)

    for _ in range(10):
        sim.step()
        camera.update(dt)
        for im_type, im_data in camera.data.output.items():
            if im_type == "rgb":
                assert im_data.shape == (num_cameras, camera_cfg.height, camera_cfg.width, 3)
                for i in range(4):
                    assert (im_data[i] / 255.0).mean() > 0.0
            elif im_type == "distance_to_camera":
                assert im_data.shape == (num_cameras, camera_cfg.height, camera_cfg.width, 1)
                for i in range(4):
                    assert im_data[i].mean() > 0.0
    # an rgb request without rgba is still served (through the rgba buffer)
    assert camera.data.output["rgb"].dtype == wp.uint8
    # Distinct selected rows must reach the matching camera rows, regardless of bucket order.
    matrices = camera.data.intrinsic_matrices.torch[[8, 0, 4]].clone()
    matrices[:, 0, 0] = matrices[:, 1, 1] = torch.tensor([100.0, 200.0, 300.0], device=device)
    handed = {}
    update = camera._renderer.update_camera_intrinsics

    def record(render_data, intrinsics, parameters):
        # The camera reuses this storage on the next call, so keep a host copy.
        handed["parameters"] = parameters.numpy().copy()
        update(render_data, intrinsics, parameters)

    monkeypatch.setattr(camera._renderer, "update_camera_intrinsics", record)
    camera.set_intrinsic_matrices(matrices, env_ids=[8, 0, 4])
    torch.testing.assert_close(camera.data.intrinsic_matrices.torch[[8, 0, 4]], matrices)
    # The renderer must receive the projection that reproduces each selected row.
    focal, horizontal_aperture = handed["parameters"][:2, [8, 0, 4]]
    assert (camera_cfg.width * focal / horizontal_aperture).tolist() == pytest.approx(matrices[:, 0, 0].tolist())
    del camera


@pytest.mark.parametrize("device", test_devices(DeviceScope.DEFAULT_CUDA))
def test_camera_all_annotators(setup_camera_device, device):
    """Test all supported annotators produce correct shapes, dtypes, content, and info.

    Uses the default (colorized) segmentation, and checks that normals have unit length.
    """
    sim, camera_cfg, dt = setup_camera_device
    all_annotator_types = [
        "rgb",
        "rgba",
        "albedo",
        "depth",
        "distance_to_camera",
        "distance_to_image_plane",
        "normals",
        "motion_vectors",
        "semantic_segmentation",
        "instance_segmentation",
    ]

    num_cameras = 9
    for i in range(num_cameras):
        sim_utils.create_prim(f"/World/Origin_{i}", "Xform")

    camera_cfg = copy.deepcopy(camera_cfg)
    camera_cfg.data_types = all_annotator_types
    camera_cfg.prim_path = "/World/Origin_[^/]*/CameraSensor"
    camera = Camera(camera_cfg)

    sim.reset()

    assert camera.is_initialized
    assert sorted(camera.data.output.keys()) == sorted(all_annotator_types)

    for _ in range(10):
        sim.step()
        camera.update(dt)
        for data_type, im_data in camera.data.output.items():
            if data_type in ["rgb", "normals"]:
                assert im_data.shape == (num_cameras, camera_cfg.height, camera_cfg.width, 3)
                if data_type == "normals":
                    for i in range(4):
                        assert im_data[i].mean() > 0.0
                    norms = torch.linalg.norm(im_data, dim=-1)
                    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-9)
            elif data_type in [
                "rgba",
                "albedo",
                "semantic_segmentation",
                "instance_segmentation",
            ]:
                assert im_data.shape == (num_cameras, camera_cfg.height, camera_cfg.width, 4)
                for i in range(num_cameras):
                    assert (im_data[i] / 255.0).mean() > 0.0
            elif data_type in ["motion_vectors"]:
                assert im_data.shape == (num_cameras, camera_cfg.height, camera_cfg.width, 2)
                for i in range(num_cameras):
                    assert im_data[i].mean() != 0.0
            elif data_type in ["depth", "distance_to_camera", "distance_to_image_plane"]:
                assert im_data.shape == (num_cameras, camera_cfg.height, camera_cfg.width, 1)
                for i in range(num_cameras):
                    assert im_data[i].mean() > 0.0

    output = camera.data.output
    info = camera.data.info
    assert output["rgb"].dtype == wp.uint8
    assert output["rgba"].dtype == wp.uint8
    assert output["albedo"].dtype == wp.uint8
    assert output["depth"].dtype == wp.float32
    assert output["distance_to_camera"].dtype == wp.float32
    assert output["distance_to_image_plane"].dtype == wp.float32
    assert output["normals"].dtype == wp.float32
    assert output["motion_vectors"].dtype == wp.float32
    assert output["semantic_segmentation"].dtype == wp.uint8
    assert output["instance_segmentation"].dtype == wp.uint8
    assert isinstance(info["semantic_segmentation"], dict)
    assert isinstance(info["instance_segmentation"], dict)

    del camera


@pytest.mark.parametrize("device", test_devices(DeviceScope.DEFAULT_CUDA))
def test_camera_segmentation_non_colorize(setup_camera_device, device):
    """Test segmentation outputs with colorization disabled produce correct dtypes and info."""
    sim, camera_cfg, dt = setup_camera_device
    num_cameras = 9
    for i in range(num_cameras):
        sim_utils.create_prim(f"/World/Origin_{i}", "Xform")

    camera_cfg = copy.deepcopy(camera_cfg)
    camera_cfg.data_types = ["semantic_segmentation", "instance_segmentation"]
    camera_cfg.prim_path = "/World/Origin_[^/]*/CameraSensor"
    camera_cfg.renderer_cfg.colorize_semantic_segmentation = False
    camera_cfg.renderer_cfg.colorize_instance_segmentation = False
    camera = Camera(camera_cfg)

    sim.reset()

    for _ in range(5):
        sim.step()
        camera.update(dt)

    for seg_type in camera_cfg.data_types:
        assert camera.data.output[seg_type].shape == (num_cameras, camera_cfg.height, camera_cfg.width, 1)
        assert camera.data.output[seg_type].dtype == wp.int32
        assert isinstance(camera.data.info[seg_type], dict)
        # Scene objects must produce non-zero IDs, so a dropped buffer copy cannot pass.
        assert (camera.data.output[seg_type].torch != 0).any()

    del camera


@pytest.mark.parametrize("device", test_devices(DeviceScope.DEFAULT_CUDA))
def test_camera_data_types_ordering(setup_camera_device, device):
    """Test that requesting specific data types produces the expected output keys."""
    sim, camera_cfg, dt = setup_camera_device
    camera_cfg_distance = copy.deepcopy(camera_cfg)
    camera_cfg_distance.data_types = ["distance_to_camera"]
    camera_cfg_distance.prim_path = "/World/CameraDistance"
    camera_distance = Camera(camera_cfg_distance)

    camera_cfg_depth = copy.deepcopy(camera_cfg)
    camera_cfg_depth.data_types = ["depth"]
    camera_cfg_depth.prim_path = "/World/CameraDepth"
    camera_depth = Camera(camera_cfg_depth)

    camera_cfg_both = copy.deepcopy(camera_cfg)
    camera_cfg_both.data_types = ["distance_to_camera", "depth"]
    camera_cfg_both.prim_path = "/World/CameraBoth"
    camera_both = Camera(camera_cfg_both)

    sim.reset()

    assert camera_distance.is_initialized
    assert camera_depth.is_initialized
    assert camera_both.is_initialized
    assert list(camera_distance.data.output.keys()) == ["distance_to_camera"]
    assert list(camera_depth.data.output.keys()) == ["depth"]
    assert list(camera_both.data.output.keys()) == ["depth", "distance_to_camera"]

    del camera_distance
    del camera_depth
    del camera_both


def test_camera_captures_with_legacy_renderer_handle(setup_sim_camera):
    """An object-returning custom renderer can still publish a frame and release the capture."""
    from isaaclab_ov.renderers.ovrtx_renderer import OVRTXRenderer

    class LegacyRenderer(OVRTXRenderer):
        def create_render_data(self, spec):
            path = super().create_render_data(spec)
            return self._camera_render_data[path]

    sim, cfg, dt = setup_sim_camera
    cfg.renderer_cfg.class_type = LegacyRenderer
    cfg.offset = CameraCfg.OffsetCfg(pos=POSITION, rot=QUAT_ROS)
    camera = Camera(cfg)
    with pytest.warns(FutureWarning) as warnings:
        sim.reset()
        sim.step()
        camera.update(dt)
        depth = camera.data.output["distance_to_image_plane"].torch
        assert torch.isfinite(depth).any()
        camera._invalidate_initialize_callback(None)
    assert any("LegacyRenderer.create_render_data() returned a legacy handle" in str(w.message) for w in warnings)
    assert not camera._renderer._camera_render_data


def test_camera_raises_on_unsupported_data_types(setup_sim_camera):
    """Test Camera rejects data types its runtime renderer cannot produce."""
    from isaaclab.renderers import RendererCfg
    from isaaclab.renderers.base_renderer import BaseRenderer

    sim, camera_cfg, dt = setup_sim_camera
    camera_cfg = copy.deepcopy(camera_cfg)
    camera_cfg.data_types = ["rgba", "depth", "normals"]

    from isaaclab.sensors.camera.camera_data import RenderBufferKind, RenderBufferSpec

    class _PartialRenderer(BaseRenderer):
        """Publishes only ``rgba`` in its supported-output contract."""

        def supported_output_types(self):
            return {RenderBufferKind.RGBA: RenderBufferSpec(4, wp.uint8)}

        def prepare_stage(self, stage, num_envs):
            pass

        def create_render_data(self, spec):
            return "/Render/Camera"

        def set_outputs(self, render_data, output_data):
            pass

        def update_transforms(self):
            pass

        def update_geometries(self):
            pass

        def update_camera(self, render_data, positions, orientations, intrinsics):
            pass

        def render(self, render_data):
            pass

        def read_output(self, render_data, camera_data):
            pass

        def cleanup(self, render_data):
            pass

    # A named renderer type keeps CameraCfg from replacing the cfg with the default renderer.
    camera_cfg.renderer_cfg = RendererCfg(class_type=_PartialRenderer, renderer_type="partial")
    camera = Camera(camera_cfg)
    with pytest.raises(ValueError, match="_PartialRenderer") as exc_info:
        sim.reset()
    assert "Hint:" not in str(exc_info.value)

    del camera


def test_camera_raises_on_instance_segmentation_fast(setup_sim_camera):
    """Camera raises ValueError when the renamed data type 'instance_segmentation_fast' is used."""
    sim, camera_cfg, dt = setup_sim_camera
    camera_cfg = copy.deepcopy(camera_cfg)
    camera_cfg.data_types = ["instance_segmentation_fast"]
    with pytest.raises(ValueError, match="instance_segmentation"):
        Camera(camera_cfg)


def test_camera_invalidate_before_initialize(setup_sim_camera):
    """Invalidation on a camera that never initialized does not raise."""
    _, camera_cfg, _ = setup_sim_camera
    camera = Camera(replace(camera_cfg, prim_path="/World/NeverInitialized", spawn=None))
    try:
        assert camera._view is None
        camera._invalidate_initialize_callback(None)
    finally:
        del camera


def _populate_scene(num_envs: int = 1, sensor_cfgs: list[CameraCfg] | None = None):
    """Add prims to the scene, with ``num_envs`` environments for the ``sensor_cfgs`` declarations."""
    # Ground-plane
    cfg = sim_utils.GroundPlaneCfg()
    cfg.func("/World/defaultGroundPlane", cfg)
    # Lights
    cfg = sim_utils.SphereLightCfg()
    cfg.func("/World/Light/GreySphere", cfg, translation=(4.5, 3.5, 10.0))
    cfg.func("/World/Light/WhiteSphere", cfg, translation=(-4.5, 3.5, 10.0))
    # The sphere lights do not reach OVRTX cameras inside environments; a dome light does.
    cfg = sim_utils.DomeLightCfg(intensity=2000.0)
    cfg.func("/World/Light/Dome", cfg)
    # Random objects
    random.seed(0)
    for i in range(10):
        # sample random position
        position = np.random.rand(3) - np.asarray([0.05, 0.05, -1.0])
        position *= np.asarray([1.5, 1.5, 0.5])
        # create prim
        prim_type = random.choice(["Cube", "Sphere", "Cylinder"])
        prim = sim_utils.create_prim(
            f"/World/Objects/Obj_{i:02d}",
            prim_type,
            translation=position,
            scale=(0.25, 0.25, 0.25),
            semantic_label=prim_type,
        )
        # cast to geom prim
        geom_prim = getattr(UsdGeom, prim_type)(prim)
        # set random color
        color = Gf.Vec3f(random.random(), random.random(), random.random())
        geom_prim.CreateDisplayColorAttr()
        geom_prim.GetDisplayColorAttr().Set([color])
        # add rigid body and collision properties using Isaac Lab schemas
        prim_path = f"/World/Objects/Obj_{i:02d}"
        sim_utils.apply_rigid_body_properties(prim_path, [sim_utils.UsdPhysicsRigidBodyCfg()], create_if_missing=True)
        sim_utils.apply_mass_properties(prim_path, [sim_utils.MassCfg(mass=5.0)], create_if_missing=True)
        sim_utils.apply_collision_properties(prim_path, [sim_utils.UsdPhysicsCollisionCfg()], create_if_missing=True)

    # These directly authored bodies share one scene. Declare them before native scene loading.
    sim = sim_utils.SimulationContext.instance()
    sim.get_or_create_backend(OVRTXRendererCfg())
    plan = cloner.clone_plan_from_env_0(
        cloner.CloneCfg(),
        [AssetBaseCfg(prim_path=path) for path in ("/World/Objects", "/World/defaultGroundPlane", "/World/Light")]
        + (sensor_cfgs or []),
        num_envs=num_envs,
        env_spacing=0.0,
    )
    cloner.replicate(plan)
