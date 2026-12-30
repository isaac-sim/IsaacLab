# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

# ignore private usage of variables warning
# pyright: reportPrivateUsage=none

import copy
import functools
from collections.abc import Callable

import numpy as np
import pytest
import torch

import isaaclab.sim as sim_utils
from isaaclab import cloner as lab_cloner
from isaaclab.assets import AssetBaseCfg
from isaaclab.cloner import ClonePlan, PrototypeWorldTopology
from isaaclab.sensors.camera import Camera
from isaaclab.sensors.camera import CameraCfg as _CameraCfg
from isaaclab.sensors.ray_caster import MultiMeshRayCasterCamera, MultiMeshRayCasterCameraCfg, patterns
from isaaclab.sim import PinholeCameraCfg, SpawnerCfg
from isaaclab.terrains.trimesh.utils import make_plane
from isaaclab.terrains.utils import create_prim_from_mesh
from isaaclab.test.utils import launch_test_simulation

from isaaclab_assets.robots.anymal import ANYMAL_C_CFG
from isaaclab_assets.robots.spot import SPOT_CFG

pytest.importorskip("ovphysx")
pytest.importorskip("ovrtx")
from isaaclab_ov.physics import OvPhysxCfg  # noqa: E402
from isaaclab_ov.renderers import OVRTXRendererCfg  # noqa: E402

launch_test_simulation(cfg={"physics": OvPhysxCfg(), "renderer": OVRTXRendererCfg()})

CameraCfg = functools.partial(_CameraCfg, renderer_cfg=OVRTXRendererCfg())
CameraCfg.OffsetCfg = _CameraCfg.OffsetCfg

pytestmark = [pytest.mark.integration, pytest.mark.rendering, pytest.mark.ov]

# sample camera poses (quaternions in xyzw format)
POSITION = [2.5, 2.5, 2.5]
QUAT_ROS = [0.33985114, 0.82047325, -0.42470819, -0.17591989]
QUAT_OPENGL = [0.17591988, 0.42470818, 0.82047324, 0.33985113]
QUAT_WORLD = [-0.27984815, -0.1159169, 0.88047623, -0.3647052]
MESH_ID_GROUND = 0
MESH_ID_OBJECT = 1
MESH_ID_ROBOT_MIN = 2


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


@pytest.fixture(scope="function")
def setup_simulation():
    """Fixture to set up and tear down the simulation environment."""
    # Create a new stage
    sim_utils.create_new_stage()
    # Simulation time-step
    dt = 0.01
    sim_cfg = sim_utils.SimulationCfg(dt=dt, physics=OvPhysxCfg())
    sim: sim_utils.SimulationContext = sim_utils.SimulationContext(sim_cfg)
    # Ground-plane
    mesh = make_plane(size=(100, 100), height=0.0, center_zero=True)
    create_prim_from_mesh("/World/defaultGroundPlane", mesh)

    camera_cfg = MultiMeshRayCasterCameraCfg(
        prim_path="/World/Camera",
        mesh_prim_paths=["/World/defaultGroundPlane"],
        update_period=0,
        offset=MultiMeshRayCasterCameraCfg.OffsetCfg(pos=(0.0, 0.0, 0.0), rot=(0.0, 0.0, 0.0, 1.0), convention="world"),
        debug_vis=False,
        pattern_cfg=patterns.PinholeCameraPatternCfg(
            focal_length=24.0,
            horizontal_aperture=20.955,
            height=480,
            width=640,
        ),
        data_types=["distance_to_image_plane"],
    )

    # create xform because placement of camera directly under world is not supported
    sim_utils.create_prim("/World/Camera", "Xform")

    yield sim, dt, camera_cfg

    # Cleanup
    # stop simulation
    sim.stop()
    # clear the stage
    sim.clear_instance()


@pytest.mark.isaacsim_ci
def test_camera_init(setup_simulation):
    """Test camera initialization and that image mesh ids identify the hit mesh."""
    sim, dt, camera_cfg = setup_simulation

    camera_cfg = copy.deepcopy(camera_cfg)
    camera_cfg.update_mesh_ids = True
    camera_cfg.data_types = ["distance_to_camera"]
    # Create camera
    camera = MultiMeshRayCasterCamera(cfg=camera_cfg, sim=sim)
    # Play sim
    sim.reset()
    # Check if camera is initialized
    assert camera.is_initialized
    # Check buffers that exists and have correct shapes
    assert camera.data.pos_w.torch.shape == (1, 3)
    assert camera.data.quat_w_ros.torch.shape == (1, 4)
    assert camera.data.quat_w_world.torch.shape == (1, 4)
    assert camera.data.quat_w_opengl.torch.shape == (1, 4)
    assert camera.data.intrinsic_matrices.torch.shape == (1, 3, 3)
    assert camera.data.image_shape == (camera_cfg.pattern_cfg.height, camera_cfg.pattern_cfg.width)
    assert camera.data.info == {camera_cfg.data_types[0]: None}
    # Simulate physics
    for _ in range(10):
        # perform rendering
        sim.step()
        # update camera
        camera.update(dt)
        # check image data
        for im_data in camera.data.output.values():
            assert im_data.shape == (1, camera_cfg.pattern_cfg.height, camera_cfg.pattern_cfg.width, 1)

    assert camera.data.image_mesh_ids is not None, "image_mesh_ids should not be None when update_mesh_ids=True"
    mesh_ids = camera.data.image_mesh_ids.torch  # shape (N, H, W, 1), dtype torch.int16
    assert mesh_ids.shape[-1] == 1
    assert mesh_ids.dtype == torch.int16

    # Identify actual hits via distance < inf. This relies on depth_clipping_behavior="none"
    # (the default), which leaves missed rays at the Warp-kernel fill value of inf.
    # Under "max" clipping, missed rays would be clamped to a finite max_distance, making
    # the inf comparison incorrect.
    hit_mask = camera.data.output["distance_to_camera"].torch[0, :, :, 0] < float("inf")
    assert hit_mask.any(), "Expected at least some rays to hit the ground plane"

    # All hits against the single registered mesh must carry the ground mesh id.
    hit_mesh_ids = mesh_ids[0, :, :, 0][hit_mask]
    assert torch.all(hit_mesh_ids == MESH_ID_GROUND), (
        f"All hits against the single ground mesh must have mesh_id={MESH_ID_GROUND}, got: {hit_mesh_ids.unique()}"
    )

    del camera


@pytest.mark.isaacsim_ci
def test_camera_set_world_poses(setup_simulation):
    """Test camera functions to set specific world poses directly and from view."""
    sim, dt, camera_cfg = setup_simulation

    camera = MultiMeshRayCasterCamera(camera_cfg, sim)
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
    _assert_quat_close(camera.data.quat_w_ros.torch, quat_ros_gt)

    del camera


def _create_heterogeneous_clone_scene(sim: sim_utils.SimulationContext, num_envs: int) -> torch.Tensor:
    """Create alternating Spot/ANYmal and cube/sphere cloned environments."""
    stage = sim_utils.get_current_stage()
    env_fmt = "/World/envs/env_{}"
    env_ids = np.arange(num_envs, dtype=np.int64)
    env_origins, _ = lab_cloner.grid_transforms(num_envs, spacing=4.0)

    sim_utils.create_prim("/World/envs", "Xform", stage=stage)
    for env_id, origin in enumerate(env_origins):
        sim_utils.create_prim(env_fmt.format(env_id), "Xform", translation=tuple(origin), stage=stage)
        sim_utils.create_prim(env_fmt.format(env_id) + "/RayCasterCamera", "Xform", stage=stage)

    robot_mask = np.zeros((2, num_envs), dtype=np.bool_)
    robot_mask[0, 0::2] = True
    robot_mask[1, 1::2] = True
    object_mask = robot_mask.copy()

    spot_spawn = copy.deepcopy(SPOT_CFG.spawn)
    anymal_spawn = copy.deepcopy(ANYMAL_C_CFG.spawn)
    spot_spawn.func(env_fmt.format(0) + "/Robot", spot_spawn, translation=SPOT_CFG.init_state.pos)
    anymal_spawn.func(env_fmt.format(1) + "/Robot", anymal_spawn, translation=ANYMAL_C_CFG.init_state.pos)

    cube_cfg = sim_utils.CuboidCfg(
        size=(0.35, 0.25, 0.25),
        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.7, 0.2, 0.2)),
    )
    sphere_cfg = sim_utils.SphereCfg(
        radius=0.18,
        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.2, 0.2, 0.7)),
    )
    cube_spawn = cube_cfg.func
    sphere_spawn = sphere_cfg.func
    assert isinstance(cube_spawn, Callable)
    assert isinstance(sphere_spawn, Callable)
    cube_spawn(env_fmt.format(0) + "/Object", cube_cfg, translation=(0.45, 0.0, 0.25))
    sphere_spawn(env_fmt.format(1) + "/Object", sphere_cfg, translation=(0.45, 0.0, 0.25))

    lab_cloner.usd_replicate(
        stage,
        [env_fmt.format(i) + f"/{asset_name}" for asset_name in ("Robot", "Object") for i in range(2)],
        [env_fmt + "/Robot", env_fmt + "/Robot", env_fmt + "/Object", env_fmt + "/Object"],
        env_ids,
        mask=np.concatenate((robot_mask, object_mask), axis=0),
    )

    plan = ClonePlan(
        PrototypeWorldTopology(
            num_asset_prototypes=4,
            world_prototypes=np.array([0, 2, 0, 3, 1, 2, 1, 3]),
            world_prototype_starts=np.array([0, 0, 2, 4, 6, 8]),
            world_prototype_layout=robot_mask.argmax(axis=0) * 2 + object_mask.argmax(axis=0),
        ),
        asset_cfgs=tuple(
            AssetBaseCfg(
                prim_path=f"{env_fmt.format('[^/]+')}/{name}",
                spawn=SpawnerCfg(spawn_path=f"{env_fmt.format(i)}/{name}"),
            )
            for name in ("Robot", "Object")
            for i in range(2)
        ),
        env_template=env_fmt,
        positions=env_origins,
    )
    sim.set_clone_plan(plan)
    return torch.as_tensor(env_origins, device=sim.device)


@pytest.mark.isaacsim_ci
def test_depth_output_equal_to_usd_camera_heterogeneous_scene(setup_simulation):
    """Compare ray-caster and USD depth cameras in a heterogeneous cloned scene.

    The scene contains 16 environments with alternating Spot / ANYmal-C robot
    prototypes and alternating cube / sphere objects.  The ray-caster consumes
    the same clone plan used to build the USD scene and should match the batched
    USD camera's stable ``distance_to_image_plane`` pixels for every environment.
    """
    sim, dt, _ = setup_simulation
    num_envs = 16
    env_origins = _create_heterogeneous_clone_scene(sim, num_envs)

    height, width = 96, 128
    camera_pattern_cfg = patterns.PinholeCameraPatternCfg(
        focal_length=24.0,
        horizontal_aperture=20.955,
        height=height,
        width=width,
    )
    mesh_prim_paths = [
        "/World/defaultGroundPlane",
        MultiMeshRayCasterCameraCfg.RaycastTargetCfg(
            prim_expr="{ENV_REGEX_NS}/Object",
            track_mesh_transforms=False,
        ),
        MultiMeshRayCasterCameraCfg.RaycastTargetCfg(
            prim_expr="{ENV_REGEX_NS}/Robot/[^/]+/visuals",
            track_mesh_transforms=True,
        ),
    ]
    camera_cfg_warp = MultiMeshRayCasterCameraCfg(
        prim_path="{ENV_REGEX_NS}/RayCasterCamera",
        mesh_prim_paths=mesh_prim_paths,
        update_period=0,
        debug_vis=False,
        pattern_cfg=camera_pattern_cfg,
        max_distance=25.0,
        data_types=["distance_to_image_plane"],
        depth_clipping_behavior="max",
        update_mesh_ids=True,
    )
    camera_warp = MultiMeshRayCasterCamera(camera_cfg_warp, sim)

    camera_cfg_usd = CameraCfg(
        height=height,
        width=width,
        prim_path="{ENV_REGEX_NS}/UsdCamera",
        update_period=0,
        data_types=["distance_to_image_plane"],
        spawn=PinholeCameraCfg(
            focal_length=24.0,
            focus_distance=400.0,
            horizontal_aperture=20.955,
            clipping_range=(0.01, 25.0),
        ),
    )
    camera_usd = Camera(camera_cfg_usd, sim)

    sim.reset()
    sim.play()

    eyes = env_origins + torch.tensor((1.8, -2.5, 2.5), dtype=torch.float32, device=sim.device)
    targets = env_origins + torch.tensor((0.0, 0.0, 0.0), dtype=torch.float32, device=sim.device)
    camera_warp.set_world_poses_from_view(eyes=eyes, targets=targets)
    camera_usd.set_world_poses_from_view(eyes=eyes.cpu().numpy(), targets=targets.cpu().numpy())

    for _ in range(5):
        sim.step_visualization()

    camera_usd.update(dt)
    camera_warp.update(dt)

    ray_depth = camera_warp.data.output["distance_to_image_plane"].torch
    usd_depth = camera_usd.data.output["distance_to_image_plane"].torch
    assert ray_depth.shape == (num_envs, height, width, 1)
    assert usd_depth.shape == ray_depth.shape
    depth_diff = (ray_depth - usd_depth).abs()
    mesh_ids_proxy = getattr(camera_warp.data, "image_mesh_ids", None)
    assert mesh_ids_proxy is not None
    mesh_ids = mesh_ids_proxy.torch
    assert torch.any(mesh_ids == MESH_ID_OBJECT), "Expected object pixels in the heterogeneous scene"
    assert torch.any(mesh_ids >= MESH_ID_ROBOT_MIN), "Expected robot pixels in the heterogeneous scene"

    # The RTX and ray-cast backends can disagree by a pixel along complex robot
    # silhouettes.  Compare the stable ground pixels after dilating object/robot
    # edges and depth discontinuities.
    target_mask = mesh_ids[..., 0] != 0
    discontinuity_mask = torch.zeros_like(target_mask)
    for depth in (ray_depth, usd_depth):
        depth_image = depth[..., 0]
        discontinuity_mask[:, 1:, :] |= (depth_image[:, 1:, :] - depth_image[:, :-1, :]).abs() > 0.3
        discontinuity_mask[:, :, 1:] |= (depth_image[:, :, 1:] - depth_image[:, :, :-1]).abs() > 0.3
    edge_mask = target_mask | discontinuity_mask
    silhouette_mask = torch.nn.functional.max_pool2d(
        edge_mask[:, None, :, :].float(), kernel_size=21, stride=1, padding=10
    ).to(dtype=torch.bool)
    stable_mask = ~silhouette_mask[:, 0, :, :, None]
    assert stable_mask.float().mean() > 0.7
    stable_ray_depth = ray_depth[stable_mask]
    stable_usd_depth = usd_depth[stable_mask]
    stable_depth_diff = depth_diff[stable_mask]
    stable_close = torch.isclose(stable_ray_depth, stable_usd_depth, atol=5e-5, rtol=5e-6)
    assert stable_close.float().mean() > 0.999
    assert torch.quantile(stable_depth_diff, 0.999) < 5.0e-5

    del camera_usd, camera_warp
