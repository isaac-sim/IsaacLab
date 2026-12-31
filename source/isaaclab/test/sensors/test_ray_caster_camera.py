# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

# ignore private usage of variables warning
# pyright: reportPrivateUsage=none

import copy

import numpy as np
import pytest
import torch

import isaaclab.sim as sim_utils
from isaaclab.sensors.ray_caster import RayCasterCamera, RayCasterCameraCfg, patterns
from isaaclab.terrains.trimesh.utils import make_plane
from isaaclab.terrains.utils import create_prim_from_mesh

pytest.importorskip("ovphysx")
from isaaclab_ov.physics import OvPhysxCfg  # noqa: E402

pytestmark = [pytest.mark.integration, pytest.mark.rendering, pytest.mark.ov]

# sample camera poses
POSITION = [2.5, 2.5, 2.5]
QUAT_ROS = [0.33985114, 0.82047325, -0.42470819, -0.17591989]
QUAT_OPENGL = [0.17591988, 0.42470818, 0.82047324, 0.33985113]
QUAT_WORLD = [-0.27984815, -0.1159169, 0.88047623, -0.3647052]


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


DEBUG_PLOTS = False


def setup() -> tuple[sim_utils.SimulationContext, RayCasterCameraCfg, float]:
    # Create a blank new stage
    camera_pattern_cfg = patterns.PinholeCameraPatternCfg(
        focal_length=24.0,
        horizontal_aperture=20.955,
        height=480,
        width=640,
    )
    camera_cfg = RayCasterCameraCfg(
        prim_path="/World/Camera",
        mesh_prim_paths=["/World/defaultGroundPlane"],
        update_period=0,
        offset=RayCasterCameraCfg.OffsetCfg(pos=(0.0, 0.0, 0.0), rot=(0.0, 0.0, 0.0, 1.0), convention="world"),
        debug_vis=False,
        pattern_cfg=camera_pattern_cfg,
        data_types=[
            "distance_to_image_plane",
        ],
    )
    # Create a new stage
    sim_utils.create_new_stage()
    # create xform because placement of camera directly under world is not supported
    sim_utils.create_prim("/World/Camera", "Xform")
    # Simulation time-step
    dt = 0.01
    sim_cfg = sim_utils.SimulationCfg(dt=dt, physics=OvPhysxCfg())
    sim = sim_utils.SimulationContext(sim_cfg)
    # Ground-plane with visual material for RTX rendering compatibility
    mesh = make_plane(size=(100, 100), height=0.0, center_zero=True)
    visual_material = sim_utils.PreviewSurfaceCfg(diffuse_color=(0.5, 0.5, 0.5))
    create_prim_from_mesh("/World/defaultGroundPlane", mesh, visual_material=visual_material)
    # Add lighting for RTX rendering
    light_cfg = sim_utils.DomeLightCfg(intensity=2000.0)
    light_cfg.func("/World/Light", light_cfg)
    return sim, camera_cfg, dt


def teardown(sim: sim_utils.SimulationContext):
    # Teardown
    # stop simulation
    sim.stop()
    # clear the stage
    sim.close()


@pytest.fixture
def setup_sim():
    """Setup and teardown for each test."""
    sim, camera_cfg, dt = setup()
    yield sim, camera_cfg, dt
    teardown(sim)


@pytest.mark.isaacsim_ci
def test_camera_init(setup_sim):
    """Test camera initialization, shared mesh loading, and frame counting."""
    sim, camera_cfg, dt = setup_sim
    # Create camera
    camera = RayCasterCamera(cfg=camera_cfg, sim=sim)
    # -- second camera with a different prim path
    cam_cfg_2 = copy.deepcopy(camera_cfg)
    cam_cfg_2.prim_path = "/World/Camera_2"
    sim_utils.create_prim("/World/Camera_2", "Xform")
    camera_2 = RayCasterCamera(cam_cfg_2, sim)
    # Play sim
    sim.reset()
    # Check if camera is initialized
    assert camera.is_initialized
    assert torch.all(camera.frame == 0), "Frame must start at 0"
    assert "Ray-Caster-Camera" in str(camera)
    # Check buffers that exist and have correct shapes
    assert camera.data.pos_w.torch.shape == (1, 3)
    assert camera.data.quat_w_ros.torch.shape == (1, 4)
    assert camera.data.quat_w_world.torch.shape == (1, 4)
    assert camera.data.quat_w_opengl.torch.shape == (1, 4)
    assert camera.data.intrinsic_matrices.torch.shape == (1, 3, 3)
    assert camera.data.image_shape == (camera_cfg.pattern_cfg.height, camera_cfg.pattern_cfg.width)
    assert camera.data.info == {camera_cfg.data_types[0]: None}

    # both cameras share one cached ground mesh and must see it identically from the same pose
    mesh_keys = [key for key in camera.meshes if key[0] == camera_cfg.mesh_prim_paths[0]]
    assert len(mesh_keys) == 1
    eyes = torch.tensor([POSITION], dtype=torch.float32, device=camera.device)
    targets = torch.zeros_like(eyes)
    for cam in (camera, camera_2):
        cam.set_world_poses_from_view(eyes.clone(), targets.clone())
        cam.update(dt, force_recompute=True)
    depth_1 = camera.data.output["distance_to_image_plane"].torch
    # the optical axis hits the ground at the origin, so the center depth is the eye-to-origin distance
    center_row, center_col = camera_cfg.pattern_cfg.height // 2, camera_cfg.pattern_cfg.width // 2
    assert depth_1[0, center_row, center_col, 0].item() == pytest.approx(float(np.linalg.norm(POSITION)), abs=0.02)
    torch.testing.assert_close(camera_2.data.output["distance_to_image_plane"].torch, depth_1)

    # check the camera reset
    camera.reset()
    assert torch.all(camera.frame == 0)
    # Simulate physics
    n_steps = 7
    for step in range(1, n_steps + 1):
        sim.step()
        camera.update(dt, force_recompute=True)
        camera_2.update(dt)
        assert camera.frame[0].item() == step, f"Frame must be {step} after {step} update(s)"
        # check image data
        for cam in [camera, camera_2]:
            for im_data in cam.data.output.values():
                assert im_data.shape == (1, camera_cfg.pattern_cfg.height, camera_cfg.pattern_cfg.width, 1)

    # Partial reset: only env 0 (single-env camera, but API accepts env_ids)
    camera.reset(env_ids=[0])
    assert camera.frame[0].item() == 0, "Frame must be 0 after reset(env_ids=[0])"

    # Full reset
    for _ in range(3):
        sim.step()
        camera.update(dt, force_recompute=True)
    camera.reset()
    assert torch.all(camera.frame == 0), "Frame must be 0 after full reset()"


@pytest.mark.isaacsim_ci
def test_depth_clipping(setup_sim):
    """Test depth clipping.

    .. note::

        This test is the same for all camera models to enforce the same clipping behavior.
    """
    sim, camera_cfg, dt = setup_sim
    sim_utils.create_prim("/World/CameraZero", "Xform")
    sim_utils.create_prim("/World/CameraNone", "Xform")
    sim_utils.create_prim("/World/CameraMax", "Xform")

    # get camera cfgs
    camera_cfg_zero = RayCasterCameraCfg(
        prim_path="/World/CameraZero",
        mesh_prim_paths=["/World/defaultGroundPlane"],
        offset=RayCasterCameraCfg.OffsetCfg(pos=(2.5, 2.5, 6.0), rot=(0.0, 0.1305, 0.0, 0.9914449), convention="world"),
        pattern_cfg=patterns.PinholeCameraPatternCfg().from_intrinsic_matrix(
            focal_length=38.0,
            intrinsic_matrix=[380.08, 0.0, 467.79, 0.0, 380.08, 262.05, 0.0, 0.0, 1.0],
            height=540,
            width=960,
        ),
        max_distance=10.0,
        data_types=["distance_to_image_plane", "distance_to_camera"],
        depth_clipping_behavior="zero",
    )
    camera_zero = RayCasterCamera(camera_cfg_zero, sim)

    camera_cfg_none = copy.deepcopy(camera_cfg_zero)
    camera_cfg_none.prim_path = "/World/CameraNone"
    camera_cfg_none.depth_clipping_behavior = "none"
    camera_none = RayCasterCamera(camera_cfg_none, sim)

    camera_cfg_max = copy.deepcopy(camera_cfg_zero)
    camera_cfg_max.prim_path = "/World/CameraMax"
    camera_cfg_max.depth_clipping_behavior = "max"
    camera_max = RayCasterCamera(camera_cfg_max, sim)

    # Play sim
    sim.reset()

    camera_zero.update(dt)
    camera_none.update(dt)
    camera_max.update(dt)

    for data_type in camera_cfg_zero.data_types:
        unclipped = camera_none.data.output[data_type].torch
        assert not torch.isnan(unclipped).any()
        missed = torch.isinf(unclipped)
        assert missed.any()
        assert unclipped[torch.isfinite(unclipped)].max() > camera_cfg_zero.max_distance
        for camera, fill in ((camera_zero, 0.0), (camera_max, camera_cfg_zero.max_distance)):
            clipped = camera.data.output[data_type].torch
            assert torch.isfinite(clipped).all()
            assert (clipped[missed] == fill).all()
            assert clipped.max() <= camera_cfg_zero.max_distance


@pytest.mark.isaacsim_ci
def test_camera_init_offset(setup_sim):
    """Test camera initialization with offset using different conventions."""
    sim, camera_cfg, dt = setup_sim
    # define the same offset in all conventions
    # -- ROS convention
    cam_cfg_offset_ros = copy.deepcopy(camera_cfg)
    cam_cfg_offset_ros.offset = RayCasterCameraCfg.OffsetCfg(
        pos=(POSITION[0], POSITION[1], POSITION[2]),
        rot=(QUAT_ROS[0], QUAT_ROS[1], QUAT_ROS[2], QUAT_ROS[3]),
        convention="ros",
    )
    sim_utils.create_prim("/World/CameraOffsetRos", "Xform")
    cam_cfg_offset_ros.prim_path = "/World/CameraOffsetRos"
    camera_ros = RayCasterCamera(cam_cfg_offset_ros, sim)
    # -- OpenGL convention
    cam_cfg_offset_opengl = copy.deepcopy(camera_cfg)
    cam_cfg_offset_opengl.offset = RayCasterCameraCfg.OffsetCfg(
        pos=(POSITION[0], POSITION[1], POSITION[2]),
        rot=(QUAT_OPENGL[0], QUAT_OPENGL[1], QUAT_OPENGL[2], QUAT_OPENGL[3]),
        convention="opengl",
    )
    sim_utils.create_prim("/World/CameraOffsetOpengl", "Xform")
    cam_cfg_offset_opengl.prim_path = "/World/CameraOffsetOpengl"
    camera_opengl = RayCasterCamera(cam_cfg_offset_opengl, sim)
    # -- World convention
    cam_cfg_offset_world = copy.deepcopy(camera_cfg)
    cam_cfg_offset_world.offset = RayCasterCameraCfg.OffsetCfg(
        pos=(POSITION[0], POSITION[1], POSITION[2]),
        rot=(QUAT_WORLD[0], QUAT_WORLD[1], QUAT_WORLD[2], QUAT_WORLD[3]),
        convention="world",
    )
    sim_utils.create_prim("/World/CameraOffsetWorld", "Xform")
    cam_cfg_offset_world.prim_path = "/World/CameraOffsetWorld"
    camera_world = RayCasterCamera(cam_cfg_offset_world, sim)

    # play sim
    sim.reset()

    # update cameras
    camera_world.update(dt)
    camera_opengl.update(dt)
    camera_ros.update(dt)

    # check that all transforms are set correctly
    np.testing.assert_allclose(camera_ros.data.pos_w.torch[0].cpu().numpy(), cam_cfg_offset_ros.offset.pos)
    np.testing.assert_allclose(camera_opengl.data.pos_w.torch[0].cpu().numpy(), cam_cfg_offset_opengl.offset.pos)
    np.testing.assert_allclose(camera_world.data.pos_w.torch[0].cpu().numpy(), cam_cfg_offset_world.offset.pos)

    # check if transform correctly set in output
    np.testing.assert_allclose(camera_ros.data.pos_w[0].cpu().numpy(), cam_cfg_offset_ros.offset.pos, rtol=1e-5)
    _assert_quat_close(camera_ros.data.quat_w_ros[0], QUAT_ROS, rtol=1e-5, atol=1e-5)
    _assert_quat_close(camera_ros.data.quat_w_opengl[0], QUAT_OPENGL, rtol=1e-5, atol=1e-5)
    _assert_quat_close(camera_ros.data.quat_w_world[0], QUAT_WORLD, rtol=1e-5, atol=1e-5)


@pytest.mark.isaacsim_ci
def test_camera_init_intrinsic_matrix(setup_sim):
    """Test camera initialization from intrinsic matrix."""
    sim, camera_cfg, dt = setup_sim
    # get the first camera
    camera_1 = RayCasterCamera(cfg=camera_cfg, sim=sim)
    # get intrinsic matrix
    sim.reset()
    intrinsic_matrix = camera_1.data.intrinsic_matrices.torch[0].cpu().flatten().tolist()
    teardown(sim)
    # reinit the first camera
    sim, camera_cfg, dt = setup()
    camera_1 = RayCasterCamera(cfg=camera_cfg, sim=sim)
    # initialize from intrinsic matrix
    intrinsic_camera_cfg = RayCasterCameraCfg(
        prim_path="/World/Camera",
        mesh_prim_paths=["/World/defaultGroundPlane"],
        update_period=0,
        offset=RayCasterCameraCfg.OffsetCfg(pos=(0.0, 0.0, 0.0), rot=(0.0, 0.0, 0.0, 1.0), convention="world"),
        debug_vis=False,
        pattern_cfg=patterns.PinholeCameraPatternCfg.from_intrinsic_matrix(
            intrinsic_matrix=intrinsic_matrix,
            height=camera_cfg.pattern_cfg.height,
            width=camera_cfg.pattern_cfg.width,
            focal_length=camera_cfg.pattern_cfg.focal_length,
        ),
        data_types=[
            "distance_to_image_plane",
        ],
    )
    camera_2 = RayCasterCamera(cfg=intrinsic_camera_cfg, sim=sim)

    # play sim
    sim.reset()
    sim.play()

    # update cameras
    camera_1.update(dt)
    camera_2.update(dt)

    # check image data
    torch.testing.assert_close(
        camera_1.data.output["distance_to_image_plane"].torch,
        camera_2.data.output["distance_to_image_plane"].torch,
    )
    # check that both intrinsic matrices are the same
    torch.testing.assert_close(
        camera_1.data.intrinsic_matrices.torch[0],
        camera_2.data.intrinsic_matrices.torch[0],
    )
    # the fixture only closes the first simulation
    teardown(sim)


@pytest.mark.isaacsim_ci
def test_camera_set_world_poses(setup_sim):
    """Test camera functions to set specific world poses directly and from view."""
    sim, camera_cfg, dt = setup_sim
    camera = RayCasterCamera(camera_cfg, sim)
    # play sim
    sim.reset()

    # convert to torch tensors
    position = torch.tensor([POSITION], dtype=torch.float32, device=camera.device)
    orientation = torch.tensor([QUAT_WORLD], dtype=torch.float32, device=camera.device)
    # set new pose
    camera.set_world_poses(position.clone(), orientation.clone(), convention="world")

    # check if transform correctly set in output
    torch.testing.assert_close(camera.data.pos_w.torch, position)
    torch.testing.assert_close(camera.data.quat_w_world.torch, orientation)

    # set a pose from eye/target
    eyes = torch.tensor([POSITION], dtype=torch.float32, device=camera.device)
    targets = torch.tensor([[0.0, 0.0, 0.0]], dtype=torch.float32, device=camera.device)
    quat_ros_gt = torch.tensor([QUAT_ROS], dtype=torch.float32, device=camera.device)
    camera.set_world_poses_from_view(eyes.clone(), targets.clone())

    # check if transform correctly set in output
    torch.testing.assert_close(camera.data.pos_w.torch, eyes)
    _assert_quat_close(camera.data.quat_w_ros, quat_ros_gt)


@pytest.mark.isaacsim_ci
def test_depth_clipping_d2ip_and_d2c_are_independent(setup_sim):
    """Clipping distance_to_image_plane must not corrupt distance_to_camera and vice versa.

    Both are derived from the same raw ray_distance buffer. If that buffer is modified
    in-place by one clipping pass it would corrupt the other. This test verifies that
    requesting both data types simultaneously gives results consistent with requesting
    each one alone.
    """
    sim, camera_cfg, dt = setup_sim

    base_cfg = RayCasterCameraCfg(
        prim_path="/World/Camera",
        mesh_prim_paths=["/World/defaultGroundPlane"],
        offset=RayCasterCameraCfg.OffsetCfg(pos=(2.5, 2.5, 6.0), rot=(0.0, 0.1305, 0.0, 0.9914449), convention="world"),
        pattern_cfg=patterns.PinholeCameraPatternCfg.from_intrinsic_matrix(
            focal_length=38.0,
            intrinsic_matrix=[380.08, 0.0, 467.79, 0.0, 380.08, 262.05, 0.0, 0.0, 1.0],
            height=540,
            width=960,
        ),
        max_distance=5.0,
        data_types=["distance_to_image_plane", "distance_to_camera"],
        depth_clipping_behavior="max",
        update_period=0,
    )

    # Camera requesting both data types simultaneously
    sim_utils.create_prim("/World/CameraJoint", "Xform")
    cfg_joint = copy.deepcopy(base_cfg)
    cfg_joint.prim_path = "/World/CameraJoint"
    cam_joint = RayCasterCamera(cfg_joint, sim)

    # Camera requesting only d2ip
    sim_utils.create_prim("/World/CameraD2IP", "Xform")
    cfg_d2ip = copy.deepcopy(base_cfg)
    cfg_d2ip.prim_path = "/World/CameraD2IP"
    cfg_d2ip.data_types = ["distance_to_image_plane"]
    cam_d2ip = RayCasterCamera(cfg_d2ip, sim)

    # Camera requesting only d2c
    sim_utils.create_prim("/World/CameraD2C", "Xform")
    cfg_d2c = copy.deepcopy(base_cfg)
    cfg_d2c.prim_path = "/World/CameraD2C"
    cfg_d2c.data_types = ["distance_to_camera"]
    cam_d2c = RayCasterCamera(cfg_d2c, sim)

    sim.reset()

    cam_joint.update(dt)
    cam_d2ip.update(dt)
    cam_d2c.update(dt)

    d2ip_joint = cam_joint.data.output["distance_to_image_plane"].torch
    d2c_joint = cam_joint.data.output["distance_to_camera"].torch
    d2ip_solo = cam_d2ip.data.output["distance_to_image_plane"].torch
    d2c_solo = cam_d2c.data.output["distance_to_camera"].torch

    # Joint camera must match solo cameras (clipping one must not affect the other)
    torch.testing.assert_close(d2ip_joint, d2ip_solo, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(d2c_joint, d2c_solo, atol=1e-5, rtol=1e-5)

    # Both should be clipped to max_distance (camera is 6 m above ground, max_distance=5 m)
    assert d2ip_joint.max().item() <= base_cfg.max_distance + 1e-4
    assert d2c_joint.max().item() <= base_cfg.max_distance + 1e-4


@pytest.mark.isaacsim_ci
def test_set_intrinsic_matrices_updates_output(setup_sim):
    """Depth output must change when intrinsics are updated via set_intrinsic_matrices().

    This tests that the warp view refresh in set_intrinsic_matrices() actually takes
    effect: stale warp views would cause subsequent images to use the old ray pattern.
    """
    sim, camera_cfg, dt = setup_sim

    # Place camera looking straight down at the ground
    camera_cfg = copy.deepcopy(camera_cfg)
    camera_cfg.pattern_cfg.height = 240
    camera_cfg.pattern_cfg.width = 320
    camera_cfg.offset = RayCasterCameraCfg.OffsetCfg(pos=(0.0, 0.0, 5.0), rot=(0.0, 0.0, 0.0, 1.0), convention="world")
    camera_cfg.data_types = ["distance_to_camera"]
    camera = RayCasterCamera(cfg=camera_cfg, sim=sim)
    sim.reset()

    # Capture output with default focal length (24 mm → 20.955 mm aperture)
    for _ in range(3):
        sim.step()
        camera.update(dt)
    output_before = camera.data.output["distance_to_camera"].torch.clone()

    # Change to a non-square, off-center calibration (obtained from a realsense camera at 320x240 resolution)
    rs_intrinsic_matrix = [229.31640625, 0.0, 164.810546875, 0.0, 229.826171875, 122.1650390625, 0.0, 0.0, 1.0]
    rs_intrinsic_matrix = torch.tensor(rs_intrinsic_matrix, device=camera.device).reshape(3, 3).unsqueeze(0)
    camera.set_intrinsic_matrices(rs_intrinsic_matrix.clone(), focal_length=1.0)

    for _ in range(3):
        sim.step()
        camera.update(dt)
        # Check that the matrix reads back unchanged
        torch.testing.assert_close(rs_intrinsic_matrix, camera.data.intrinsic_matrices.torch)
    output_after = camera.data.output["distance_to_camera"].torch.clone()

    # Outputs must differ after intrinsics change (different ray angles → different depths)
    assert not torch.allclose(output_before, output_after, atol=1e-3), (
        "Depth output must change when intrinsic matrix is updated; unchanged output indicates stale warp ray buffers."
    )
    # With depth_clipping_behavior="none" (default), missed rays produce inf — that is valid.
    # No NaN values must appear; where rays hit, depth must be positive.
    assert not torch.any(torch.isnan(output_after)), "Expected no NaN values in depth output after intrinsics update"
    if torch.any(torch.isfinite(output_after)):
        assert output_after[torch.isfinite(output_after)].min() > 0
