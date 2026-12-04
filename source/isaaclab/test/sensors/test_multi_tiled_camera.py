# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

# ignore private usage of variables warning
# pyright: reportPrivateUsage=none

import random

import numpy as np
import pytest
import torch
from flaky import flaky

pytest.importorskip("ovrtx")
pytest.importorskip("ovphysx")

from isaaclab_ov.physics import OvPhysxCfg  # noqa: E402
from isaaclab_ov.renderers import OVRTXRendererCfg  # noqa: E402

from pxr import UsdGeom  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.assets import RigidObjectCfg  # noqa: E402
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg  # noqa: E402
from isaaclab.sensors.camera import TiledCameraCfg  # noqa: E402
from isaaclab.test.utils import launch_test_simulation  # noqa: E402
from isaaclab.utils import configclass  # noqa: E402

launch_test_simulation(cfg=OvPhysxCfg(), enable_cameras=True)

# Deprecation warnings from TiledCamera/TiledCameraCfg are expected in this file;
# the deprecation mechanism itself is validated in test_tiled_camera.py.
pytestmark = [
    pytest.mark.integration,
    pytest.mark.rendering,
    pytest.mark.ov,
    pytest.mark.filterwarnings("ignore::DeprecationWarning"),
]


def _make_tiled_camera_cfg(
    prim_path: str,
    height: int = 128,
    width: int = 256,
    pos: tuple[float, float, float] = (0.0, 0.0, 4.0),
    rot: tuple[float, float, float, float] = (0.0, 1.0, 0.0, 0.0),
) -> TiledCameraCfg:
    return TiledCameraCfg(
        height=height,
        width=width,
        offset=TiledCameraCfg.OffsetCfg(pos=pos, rot=rot, convention="ros"),
        prim_path=prim_path,
        update_period=0,
        data_types=["rgb", "distance_to_camera"],
        renderer_cfg=OVRTXRendererCfg(),
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=24.0, focus_distance=400.0, horizontal_aperture=20.955, clipping_range=(0.1, 1.0e5)
        ),
    )


@configclass
class _BaseMultiCameraSceneCfg(InteractiveSceneCfg):
    cube: RigidObjectCfg = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Cube",
        spawn=sim_utils.CuboidCfg(
            size=(1.0, 1.0, 1.0),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.8, 0.2, 0.2)),
            rigid_props=sim_utils.UsdPhysicsRigidBodyCfg(kinematic_enabled=True),
            mass_props=sim_utils.MassCfg(mass=1.0),
            collision_props=sim_utils.UsdPhysicsCollisionCfg(),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, 0.5)),
    )


@configclass
class _DifferentResolutionSceneCfg(_BaseMultiCameraSceneCfg):
    camera_0: TiledCameraCfg = _make_tiled_camera_cfg("{ENV_REGEX_NS}/CameraSensor_0", height=16, width=16)
    camera_1: TiledCameraCfg = _make_tiled_camera_cfg("{ENV_REGEX_NS}/CameraSensor_1", height=32, width=64)


@configclass
class _DifferentPoseSceneCfg(_BaseMultiCameraSceneCfg):
    camera_0: TiledCameraCfg = _make_tiled_camera_cfg("{ENV_REGEX_NS}/CameraSensor_0", pos=(0.0, 0.0, 4.0))
    camera_1: TiledCameraCfg = _make_tiled_camera_cfg("{ENV_REGEX_NS}/CameraSensor_1", pos=(0.2, 0.0, 2.0))
    camera_2: TiledCameraCfg = _make_tiled_camera_cfg("{ENV_REGEX_NS}/CameraSensor_2", pos=(0.0, 0.2, 2.8))


def _create_sim_and_scene(scene_cfg: InteractiveSceneCfg):
    sim_utils.create_new_stage()
    dt = 0.01
    sim_cfg = sim_utils.SimulationCfg(dt=dt, device="cuda:0", physics=OvPhysxCfg())
    sim = sim_utils.SimulationContext(sim_cfg)
    _populate_lights()
    scene = InteractiveScene(scene_cfg)
    return sim, scene, dt


@pytest.fixture(autouse=True)
def _cleanup_sim():
    yield
    sim = sim_utils.SimulationContext.instance()
    if sim is not None:
        sim.stop()
        sim.clear_instance()


@flaky(max_runs=3, min_passes=1)
def test_different_resolution_multi_tiled_camera():
    """Test multiple tiled cameras with different resolutions."""
    num_cameras_per_tiled_camera = 6
    sim, scene, dt = _create_sim_and_scene(
        _DifferentResolutionSceneCfg(num_envs=num_cameras_per_tiled_camera, env_spacing=3.0)
    )
    tiled_cameras = [scene["camera_0"], scene["camera_1"]]

    sim.reset()

    for i, camera in enumerate(tiled_cameras):
        assert camera.is_initialized
        assert len(camera._sensor_prims) == num_cameras_per_tiled_camera
        assert camera._sensor_prims[0].GetPath().pathString == f"/World/envs/env_0/CameraSensor_{i}"
        assert isinstance(camera._sensor_prims[0], UsdGeom.Camera)

    for camera in tiled_cameras:
        assert camera.data.pos_w.torch.shape == (num_cameras_per_tiled_camera, 3)
        assert camera.data.quat_w_ros.torch.shape == (num_cameras_per_tiled_camera, 4)
        assert camera.data.quat_w_world.torch.shape == (num_cameras_per_tiled_camera, 4)
        assert camera.data.quat_w_opengl.torch.shape == (num_cameras_per_tiled_camera, 4)
        assert camera.data.intrinsic_matrices.torch.shape == (num_cameras_per_tiled_camera, 3, 3)
        assert camera.data.image_shape == (camera.cfg.height, camera.cfg.width)

    for _ in range(5):
        sim.step()
        scene.update(dt)
        for camera in tiled_cameras:
            for data_type, im_data in camera.data.output.items():
                if data_type == "rgb":
                    im_data = im_data.clone() / 255.0
                    assert im_data.shape == (num_cameras_per_tiled_camera, camera.cfg.height, camera.cfg.width, 3)
                    for j in range(num_cameras_per_tiled_camera):
                        assert (im_data[j]).mean().item() > 0.0
                elif data_type == "distance_to_camera":
                    im_data = im_data.clone()
                    assert im_data.shape == (num_cameras_per_tiled_camera, camera.cfg.height, camera.cfg.width, 1)
                    for j in range(num_cameras_per_tiled_camera):
                        assert im_data[j].mean().item() > 0.0

    del tiled_cameras, scene


@flaky(max_runs=3, min_passes=1)
def test_frame_different_poses_multi_tiled_camera():
    """Test multiple tiled cameras placed at different poses render different images."""
    num_cameras_per_tiled_camera = 4
    sim, scene, dt = _create_sim_and_scene(
        _DifferentPoseSceneCfg(num_envs=num_cameras_per_tiled_camera, env_spacing=3.0)
    )
    tiled_cameras = [scene["camera_0"], scene["camera_1"], scene["camera_2"]]

    sim.reset()
    assert all(camera._renderer is tiled_cameras[0]._renderer for camera in tiled_cameras), (
        "Cameras with equal renderer configs should share one renderer instance."
    )

    for _ in range(5):
        rgbs = []
        distances = []

        sim.step()
        scene.update(dt)
        for camera in tiled_cameras:
            for data_type, im_data in camera.data.output.items():
                if data_type == "rgb":
                    im_data = im_data.clone() / 255.0
                    assert im_data.shape == (num_cameras_per_tiled_camera, camera.cfg.height, camera.cfg.width, 3)
                    for j in range(num_cameras_per_tiled_camera):
                        assert (im_data[j]).mean().item() > 0.0
                    rgbs.append(im_data)
                elif data_type == "distance_to_camera":
                    im_data = im_data.clone()
                    im_data[torch.isinf(im_data)] = 0
                    assert im_data.shape == (num_cameras_per_tiled_camera, camera.cfg.height, camera.cfg.width, 1)
                    for j in range(num_cameras_per_tiled_camera):
                        assert im_data[j].mean().item() > 0.0
                    distances.append(im_data)

        for i in range(1, len(tiled_cameras)):
            assert torch.abs(rgbs[0] - rgbs[i]).mean() > 0.01
            assert torch.abs(distances[0] - distances[i]).mean() > 0.01

    del tiled_cameras, scene


def _populate_lights():
    """Add lights to the scene."""
    random.seed(0)
    np.random.seed(0)
    dome = sim_utils.DomeLightCfg(intensity=1500.0, color=(0.8, 0.8, 0.8))
    dome.func("/World/Light/Dome", dome)
    sphere = sim_utils.SphereLightCfg(intensity=5000.0)
    sphere.func("/World/Light/GreySphere", sphere, translation=(4.5, 3.5, 10.0))
