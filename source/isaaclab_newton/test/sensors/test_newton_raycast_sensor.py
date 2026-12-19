# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for the Newton BVH ray-cast sensor."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest
import torch
import warp as wp
from isaaclab_newton.physics import MJWarpSolverCfg, NewtonBuilderCfg, NewtonCfg
from isaaclab_newton.renderers import NewtonWarpRendererCfg
from isaaclab_newton.sensors import (
    LegacyMultiMeshRayCaster,
    LegacyMultiMeshRayCasterCamera,
    LegacyRayCasterCamera,
    NewtonRaycastSensor,
    NewtonRaycastSensorCfg,
)
from newton import ShapeFlags

import isaaclab.cloner as cloner
import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg, RigidObject, RigidObjectCfg
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
from isaaclab.sensors.camera import CameraCfg
from isaaclab.sensors.ray_caster import (
    MultiMeshRayCaster,
    MultiMeshRayCasterCamera,
    MultiMeshRayCasterCfg,
    RayCasterCamera,
    RayCasterCfg,
)
from isaaclab.sensors.ray_caster.patterns import GridPatternCfg
from isaaclab.sim import SimulationCfg
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass, replace
from isaaclab.utils.seed import configure_seed

SENSOR_HEIGHT = 2.0
RAY_OFFSET = 0.2
RAY_START_HEIGHT = SENSOR_HEIGHT - RAY_OFFSET


@configclass
class RaycastTestSceneCfg(InteractiveSceneCfg):
    """Scene with a ground plane, a floating sensor body, and a dynamic box."""

    env_spacing = 8.0
    terrain = TerrainImporterCfg(prim_path="/World/ground", terrain_type="plane")

    sensor_body = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/SensorBody",
        spawn=sim_utils.CuboidCfg(
            size=(0.1, 0.1, 0.1),
            rigid_props=sim_utils.UsdPhysicsRigidBodyCfg(),
            mass_props=sim_utils.MassCfg(mass=1.0),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, SENSOR_HEIGHT)),
    )

    box = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Box",
        spawn=sim_utils.CuboidCfg(
            size=(1.0, 1.0, 1.0),
            rigid_props=sim_utils.UsdPhysicsRigidBodyCfg(),
            mass_props=sim_utils.MassCfg(mass=1.0),
            collision_props=sim_utils.UsdPhysicsCollisionCfg(),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(3.0, 0.0, 0.5)),
    )

    raycast = NewtonRaycastSensorCfg(
        prim_path="{ENV_REGEX_NS}/SensorBody",
        # Start the rays below the carrier cube so they do not hit it.
        offset=NewtonRaycastSensorCfg.OffsetCfg(pos=(0.0, 0.0, -RAY_OFFSET)),
        pattern_cfg=GridPatternCfg(resolution=0.2, size=(0.4, 0.4)),
        ray_alignment="yaw",
        max_distance=100.0,
    )


@configclass
class GenericRaycastTestSceneCfg(RaycastTestSceneCfg):
    """Scene using the backend-dispatching ray-caster configuration.

    Sets the Newton-only ``global_world_only`` field on the base
    :class:`~isaaclab.sensors.RayCasterCfg` to verify it is honored after backend dispatch.
    """

    raycast = RayCasterCfg(
        prim_path="{ENV_REGEX_NS}/SensorBody",
        offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, -RAY_OFFSET)),
        pattern_cfg=GridPatternCfg(resolution=0.2, size=(0.4, 0.4)),
        ray_alignment="yaw",
        max_distance=100.0,
        mesh_prim_paths=["/World/ground"],
        global_world_only=True,
    )


@pytest.fixture(params=[True, False], ids=["cuda_graph", "eager"])
def sim(request):
    """Newton simulation context, with and without CUDA graphs."""
    sim_cfg = SimulationCfg(
        dt=1.0 / 100.0,
        gravity=(0.0, 0.0, 0.0),
        physics=NewtonCfg(
            solver_cfg=MJWarpSolverCfg(),
            use_cuda_graph=request.param,
        ),
    )
    with sim_utils.build_simulation_context(sim_cfg=sim_cfg) as sim:
        yield sim


def _step_and_read(sim, scene) -> NewtonRaycastSensor:
    sim.step()
    scene.update(sim.get_physics_dt())
    return scene["raycast"]


# Graph mode and ``global_world_only`` select independent branches, so each value is covered once.
@pytest.mark.parametrize(
    ("sim", "generic_cfg"),
    [pytest.param(True, False, id="cuda_graph-newton_cfg"), pytest.param(False, True, id="eager-generic_cfg")],
    indirect=["sim"],
)
def test_rays_hit_ground_plane(sim, generic_cfg):
    """All rays of a downward grid pattern hit the global-world ground at the sensor height.

    The generic row uses the backend-dispatching :class:`RayCasterCfg` with ``global_world_only=True``,
    which must select the Newton BVH implementation.
    """
    # Another consumer may acquire the shared builder before this sensor is constructed.
    builder = sim.get_or_create_backend(NewtonBuilderCfg(physics_cfg=sim.cfg.physics))
    scene_cfg = GenericRaycastTestSceneCfg(num_envs=2) if generic_cfg else RaycastTestSceneCfg(num_envs=2)
    scene_cfg.raycast.use_cuda_graph = sim.cfg.physics.use_cuda_graph
    scene = InteractiveScene(scene_cfg, sim)
    # A sensor limited to mesh_prim_paths adds its shape group to the BVH instead of every collider.
    expected_bvh_flags = ShapeFlags.VISIBLE if generic_cfg else ShapeFlags.VISIBLE | ShapeFlags.COLLIDE_SHAPES
    assert builder.default_bvh_cfg.shape_flags == expected_bvh_flags
    sim.reset()
    sensor = _step_and_read(sim, scene)

    hits = sensor.data.ray_hits_w.torch
    distances = sensor.data.ray_distances.torch
    normals = sensor.data.ray_normals_w.torch
    assert hits.shape == (2, sensor.num_rays, 3)
    torch.testing.assert_close(hits[..., 2], torch.zeros_like(hits[..., 2]), atol=1e-3, rtol=0)
    torch.testing.assert_close(distances, torch.full_like(distances, RAY_START_HEIGHT), atol=1e-3, rtol=0)
    expected_normal = torch.tensor([0.0, 0.0, 1.0], device=normals.device).expand_as(normals)
    torch.testing.assert_close(normals, expected_normal, atol=1e-3, rtol=0)

    # Sharing the local pattern must not couple per-environment poses or reset drift.
    carrier = scene["sensor_body"]
    pose = carrier.data.root_link_pose_w.torch.clone()
    pose[0, 2] += 0.5
    carrier.write_root_pose_to_sim_index(root_pose=pose)
    sensor.cfg.ray_cast_drift_range = {"z": (0.15, 0.15)}
    sensor.reset(env_ids=[0])
    data = sensor.data
    torch.testing.assert_close(data.ray_hits_w.torch[0, :, 2], torch.full_like(distances[0], 0.15))
    torch.testing.assert_close(data.ray_hits_w.torch[1, :, 2], torch.zeros_like(distances[1]), atol=1e-3, rtol=0)
    expected_distances = torch.full_like(distances, RAY_START_HEIGHT)
    expected_distances[0] += 0.5
    torch.testing.assert_close(data.ray_distances.torch, expected_distances, atol=1e-3, rtol=0)
    if generic_cfg:
        assert isinstance(sensor, NewtonRaycastSensor)
        # Camera and multi-mesh factories retain their explicit legacy implementations.
        assert RayCasterCamera.resolve_class() is LegacyRayCasterCamera
        assert MultiMeshRayCaster.resolve_class() is LegacyMultiMeshRayCaster
        assert MultiMeshRayCasterCamera.resolve_class() is LegacyMultiMeshRayCasterCamera


# The legacy adapter does not use the Newton manager graph.
@pytest.mark.parametrize("sim", [pytest.param(False, id="eager")], indirect=True)
def test_legacy_multi_mesh_tracks_ad_hoc_regex_target(sim):
    """Separate target meshes on one body follow its live pose without duplicate body bindings."""
    obstacle_cfg = sim_utils.CuboidCfg(
        size=(1.0, 1.0, 1.0),
        rigid_props=sim_utils.UsdPhysicsRigidBodyCfg(kinematic_enabled=True),
        mass_props=sim_utils.MassCfg(mass=1.0),
        collision_props=sim_utils.UsdPhysicsCollisionCfg(),
    )
    obstacle = RigidObject(RigidObjectCfg(prim_path="/World/Origin_00/Obstacle", spawn=obstacle_cfg), sim)
    part_cfg = sim_utils.CuboidCfg(size=(0.5, 0.5, 0.5))
    for index, x in enumerate((-0.75, 0.75)):
        part_cfg.func(f"/World/Origin_00/Obstacle/part_{index}", part_cfg, translation=(x, 0.0, 0.0))

    sensor_cfg = MultiMeshRayCasterCfg(
        prim_path="/World/Origin_[^/]+/Obstacle",
        mesh_prim_paths=[
            MultiMeshRayCasterCfg.RaycastTargetCfg(
                prim_expr="/World/Origin_[^/]+/Obstacle/part_[01]",
                track_mesh_transforms=True,
            )
        ],
        offset=MultiMeshRayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 2.0)),
        pattern_cfg=GridPatternCfg(resolution=1.5, size=(1.5, 0.0)),
    )
    sensor = MultiMeshRayCaster(sensor_cfg, sim)

    plan = cloner.clone_plan_from_env_0(
        cloner.CloneCfg(), (AssetBaseCfg(prim_path="/World/Origin_00/Obstacle"),), 1, 0.0
    )
    cloner.replicate(plan)
    sim.reset()
    sensor.update(sim.get_physics_dt(), force_recompute=True)

    assert sensor.num_instances == 1
    expected = torch.tensor([[[-0.75, 0.0, 0.25], [0.75, 0.0, 0.25]]], device=sim.device)
    torch.testing.assert_close(sensor.data.ray_hits_w.torch, expected)

    pose = obstacle.data.root_link_pose_w.torch.clone()
    translation = torch.tensor([0.5, 0.0, 0.5], device=sim.device)
    pose[:, :3] += translation
    obstacle.write_root_link_pose_to_sim_index(root_pose=pose)
    sensor.reset()
    expected += translation
    torch.testing.assert_close(sensor.data.ray_hits_w.torch, expected)
    torch.testing.assert_close(sensor.data.pos_w.torch, pose[:, :3])


@pytest.mark.parametrize("sim", [pytest.param(False, id="eager")], indirect=True)
def test_partial_reset_resamples_drift_of_selected_envs_only(sim):
    """A replayed masked reset resamples the drift of the selected environments only."""
    scene_cfg = RaycastTestSceneCfg(num_envs=3)
    scene_cfg.raycast.drift_range = (0.01, 0.05)
    scene_cfg.raycast.ray_cast_drift_range = {"z": (0.1, 0.2)}
    scene = InteractiveScene(scene_cfg, sim)
    sim.reset()
    sensor: NewtonRaycastSensor = scene["raycast"]
    sensor.reset()

    # The masked reset records into a CUDA graph without allocating (the disabled memory pool makes an
    # allocation raise), and every replay draws new drift for the masked environment only.
    env_mask = wp.array([True, False, False], dtype=wp.bool, device=sensor.device)
    with wp.ScopedMempool(sensor.device, False), wp.ScopedCapture(sensor.device) as capture:
        sensor.reset(env_mask=env_mask)
    for _ in range(2):
        drift = sensor.drift.torch.clone()
        ray_cast_drift = sensor.ray_cast_drift.torch.clone()
        wp.capture_launch(capture.graph)
        torch.testing.assert_close(sensor.drift.torch[1:], drift[1:])
        torch.testing.assert_close(sensor.ray_cast_drift.torch[1:], ray_cast_drift[1:])
        assert not torch.allclose(sensor.drift.torch[0], drift[0])
        assert not torch.allclose(sensor.ray_cast_drift.torch[0, 2], ray_cast_drift[0, 2])
    assert ((sensor.drift.torch >= 0.01) & (sensor.drift.torch <= 0.05)).all()
    assert ((sensor.ray_cast_drift.torch[:, 2] >= 0.1) & (sensor.ray_cast_drift.torch[:, 2] <= 0.2)).all()


@pytest.mark.parametrize("sim", [pytest.param(False, id="eager")], indirect=True)
def test_drift_follows_the_environment_seed(sim):
    """The environment seed fixes each ray caster's drift sequence when its rays initialize; resets advance it.

    Resets do not draw from torch's generator, and new storage, as after a simulation stop and play, starts the
    drift sequence again. Two ray casters on the same prim at different offsets draw different drift, and a ray
    caster on the same prim at the same offset, as in a second environment instance, repeats the drift.
    """
    scene_cfg = RaycastTestSceneCfg(num_envs=2)
    scene_cfg.raycast.drift_range = (0.01, 0.05)
    twin_offset = NewtonRaycastSensorCfg.OffsetCfg(pos=(0.1, 0.0, -RAY_OFFSET))
    scene_cfg.raycast_twin = replace(scene_cfg.raycast, offset=twin_offset)
    scene_cfg.raycast_copy = scene_cfg.raycast.copy()
    scene = InteractiveScene(scene_cfg, sim)
    configure_seed(123)
    sim.reset()
    sensor: NewtonRaycastSensor = scene["raycast"]
    twin: NewtonRaycastSensor = scene["raycast_twin"]

    state = torch.cuda.get_rng_state(sensor.device)
    sensor.reset()
    first = sensor.drift.torch.clone()
    twin.reset()
    assert not torch.allclose(twin.drift.torch, first)
    scene["raycast_copy"].reset()
    torch.testing.assert_close(scene["raycast_copy"].drift.torch, first)
    sensor.reset()
    assert not torch.allclose(sensor.drift.torch, first)
    sensor._initialize_rays_impl()
    sensor.reset()
    torch.testing.assert_close(sensor.drift.torch, first)
    assert ((first >= 0.01) & (first <= 0.05)).all()
    assert torch.equal(torch.cuda.get_rng_state(sensor.device), state)


@configclass
class MultiMeshTargetSceneCfg(RaycastTestSceneCfg):
    """Read the same box through a static target and a tracked target."""

    scanner = MultiMeshRayCasterCfg(
        prim_path="{ENV_REGEX_NS}/SensorBody",
        offset=MultiMeshRayCasterCfg.OffsetCfg(pos=(3.0, 0.0, -RAY_OFFSET)),
        mesh_prim_paths=[
            MultiMeshRayCasterCfg.RaycastTargetCfg(prim_expr="{ENV_REGEX_NS}/Box", track_mesh_transforms=False)
        ],
        pattern_cfg=GridPatternCfg(resolution=1.0, size=(0.0, 0.0)),
        ray_alignment="world",
    )
    fixed_scanner = scanner.replace(
        prim_path="{ENV_REGEX_NS}", offset=MultiMeshRayCasterCfg.OffsetCfg(pos=(3.0, 0.0, RAY_START_HEIGHT))
    )
    tracked_scanner = scanner.replace(
        mesh_prim_paths=[MultiMeshRayCasterCfg.RaycastTargetCfg(prim_expr="{ENV_REGEX_NS}/Box")]
    )


# The legacy adapter does not use the Newton manager graph.
@pytest.mark.parametrize("sim", [pytest.param(False, id="eager")], indirect=True)
def test_legacy_multi_mesh_tracks_cloned_targets(sim):
    """Cloned targets keep their per-env bindings across writes and CUDA graph replay."""
    scene = InteractiveScene(MultiMeshTargetSceneCfg(num_envs=4), sim)
    sim.reset()
    sim.step()
    scene.update(sim.get_physics_dt())

    hits = scene["scanner"].data.ray_hits_w.torch[:, 0]
    box_top = scene["box"].data.root_pos_w.torch + torch.tensor([0.0, 0.0, 0.5], device=sim.device)
    torch.testing.assert_close(hits, box_top, atol=1e-3, rtol=0)
    fixed = scene["fixed_scanner"]
    torch.testing.assert_close(fixed.data.ray_hits_w.torch[:, 0], box_top, atol=1e-3, rtol=0)
    torch.testing.assert_close(fixed.data.pos_w.torch, scene.env_origins)
    tracked = scene["tracked_scanner"]
    torch.testing.assert_close(tracked.data.ray_hits_w.torch[:, 0], box_top, atol=1e-3, rtol=0)

    pose = scene["box"].data.root_link_pose_w.torch.clone()
    pose[:, 2] += torch.linspace(0.1, 0.4, scene.num_envs, device=sim.device)
    scene["box"].write_root_link_pose_to_sim_index(root_pose=pose)
    tracked.update(sim.get_physics_dt(), force_recompute=True)
    expected = pose[:, :3] + torch.tensor([0.0, 0.0, 0.5], device=sim.device)
    torch.testing.assert_close(tracked.data.ray_hits_w.torch[:, 0], expected, atol=1e-3, rtol=0)
    torch.testing.assert_close(scene["scanner"].data.ray_hits_w.torch[:, 0], box_top, atol=1e-3, rtol=0)

    # Replay must read the current body arrays after native publication.
    with wp.ScopedCapture(device=sim.device) as capture:
        tracked.update(sim.get_physics_dt(), force_recompute=True)
    pose[:, 2] += 0.2
    scene["box"].write_root_link_pose_to_sim_index(root_pose=pose)
    sim.forward()
    wp.capture_launch(capture.graph)
    expected[:, 2] += 0.2
    torch.testing.assert_close(tracked.data.ray_hits_w.torch[:, 0], expected, atol=1e-3, rtol=0)


def test_bvh_refit_tracks_moving_geometry(sim):
    """Sliding a box under the sensor changes the hits, proving the BVH refits live.

    After a carrier pose write, the first sensor read resolves pending FK for both hits and poses.
    """
    scene = InteractiveScene(RaycastTestSceneCfg(num_envs=1), sim)
    sim.reset()
    sensor = _step_and_read(sim, scene)
    torch.testing.assert_close(
        sensor.data.ray_distances.torch,
        torch.full_like(sensor.data.ray_distances.torch, RAY_START_HEIGHT),
        atol=1e-3,
        rtol=0,
    )

    # Move the box directly under the sensor: rays now hit its top face at z=1.
    box: RigidObject = scene["box"]
    pose = box.data.root_pose_w.torch.clone()
    pose[:, :2] = 0.0
    box.write_root_pose_to_sim_index(root_pose=pose)
    scene.write_data_to_sim()
    sensor = _step_and_read(sim, scene)

    distances = sensor.data.ray_distances.torch
    torch.testing.assert_close(distances, torch.full_like(distances, RAY_START_HEIGHT - 1.0), atol=1e-3, rtol=0)

    initial_distances = distances.clone()
    initial_positions = sensor.data.pos_w.torch.clone()

    # Lift the carrier: the first data read after the write must see the refreshed body_q.
    sensor_body: RigidObject = scene["sensor_body"]
    target_pose = sensor_body.data.root_link_pose_w.torch.clone()
    target_pose[:, 2] += 1.0
    sensor_body.write_root_pose_to_sim_index(root_pose=target_pose)
    sensor.reset()

    # Read the sensor first: no simulation step or FK-sensitive asset getter may hide stale body_q.
    distances = sensor.data.ray_distances.torch
    torch.testing.assert_close(distances, initial_distances + 1.0, atol=1e-3, rtol=0)

    # Shift the carrier sideways: the next sensor read must also refresh its mount pose.
    target_pose[:, 0] += 1.0
    sensor_body.write_root_pose_to_sim_index(root_pose=target_pose)

    sensor.reset()
    positions = sensor.data.pos_w.torch
    expected_positions = initial_positions.clone()
    expected_positions[:, 0] += 1.0
    expected_positions[:, 2] += 1.0
    torch.testing.assert_close(positions, expected_positions, atol=1e-3, rtol=0)


@configclass
class PrimPathFilterSceneCfg(RaycastTestSceneCfg):
    """Box under the sensor, seen by ray casters and cameras limited to the box or to the ground."""

    def __post_init__(self):
        self.box.init_state.pos = (0.0, 0.0, 0.5)
        ground, box = ["/World/ground"], ["{ENV_REGEX_NS}/Box"]
        self.ground_raycast = replace(self.raycast, mesh_prim_paths=ground)
        self.box_raycast = replace(self.raycast, mesh_prim_paths=box)
        camera = CameraCfg(
            prim_path="{ENV_REGEX_NS}/SensorBody/cam",
            width=8,
            height=8,
            data_types=["distance_to_image_plane"],
            renderer_cfg=NewtonWarpRendererCfg(),
            offset=CameraCfg.OffsetCfg(pos=(0.0, 0.0, -RAY_OFFSET), rot=(1.0, 0.0, 0.0, 0.0), convention="ros"),
            spawn=sim_utils.PinholeCameraCfg(clipping_range=(0.1, 2.0)),
        )
        self.camera = camera
        self.ground_camera = replace(
            camera,
            prim_path="{ENV_REGEX_NS}/SensorBody/ground_cam",
            renderer_cfg=NewtonWarpRendererCfg(visible_prim_paths=ground),
        )


@pytest.mark.parametrize("sim", [pytest.param(True, id="cuda_graph")], indirect=True)
def test_prim_paths_select_hit_geometry(sim):
    """mesh_prim_paths and visible_prim_paths limit ray casts and cameras to their geometry in every world.

    A hard reset keeps the selections, which are registered once when the sensors are constructed.
    """
    scene = InteractiveScene(PrimPathFilterSceneCfg(num_envs=2), sim)
    for _ in range(2):
        sim.reset()
        sim.step()
        scene.update(sim.get_physics_dt())

        for name, height in (("raycast", 1.0), ("ground_raycast", 0.0), ("box_raycast", 1.0)):
            distances = scene[name].data.ray_distances.torch
            expected = torch.full_like(distances, RAY_START_HEIGHT - height)
            torch.testing.assert_close(distances, expected, atol=1e-3, rtol=0)
        for name, height in (("camera", 1.0), ("ground_camera", 0.0)):
            # Corner rays of the ground camera reach past the far clip.
            depth = scene[name].data.output["distance_to_image_plane"].torch[:, 2:6, 2:6]
            torch.testing.assert_close(depth, torch.full_like(depth, RAY_START_HEIGHT - height), atol=1e-4, rtol=0)

        # Moving the box away leaves the box-only sensor without hits.
        box = scene["box"]
        pose = box.data.root_pose_w.torch.clone()
        pose[:, 0] += 3.0
        box.write_root_pose_to_sim_index(root_pose=pose)
        sim.step()
        scene.update(sim.get_physics_dt())
        assert torch.isinf(scene["box_raycast"].data.ray_distances.torch).all()


@pytest.mark.parametrize("sim", [pytest.param(False, id="eager")], indirect=True)
def test_prim_paths_without_shapes_raise(sim):
    """A ray caster fails at initialization when one of its mesh_prim_paths matches no collision shape."""
    scene_cfg = RaycastTestSceneCfg(num_envs=1)
    scene_cfg.raycast.mesh_prim_paths = ["/World/ground", "/World/missing"]
    scene = InteractiveScene(scene_cfg, sim)  # noqa: F841 (the scene owns the sensor)
    with pytest.raises(RuntimeError, match=r"No collision shapes found .* \['/World/missing'\]"):
        sim.reset()


@configclass
class RaycastCameraSceneCfg(RaycastTestSceneCfg):
    """Adds a downward-looking Newton tiled camera next to the ray-cast sensor."""

    camera = CameraCfg(
        prim_path="{ENV_REGEX_NS}/SensorBody/cam",
        width=64,
        height=48,
        data_types=["depth", "distance_to_image_plane", "distance_to_camera"],
        renderer_cfg=NewtonWarpRendererCfg(),
        offset=CameraCfg.OffsetCfg(pos=(0.0, 0.0, -RAY_OFFSET), rot=(1.0, 0.0, 0.0, 0.0), convention="ros"),
        spawn=sim_utils.PinholeCameraCfg(clipping_range=(0.1, 2.0)),
    )


def test_renderer_and_raycast_share_backend_with_independent_query_graphs(sim):
    """Independent queries preserve depth, clipping, and ray hits across pose writes and hard resets."""
    cfg = RaycastCameraSceneCfg(num_envs=1)
    cfg.raycast.use_cuda_graph = sim.cfg.physics.use_cuda_graph
    cfg.camera.renderer_cfg.use_cuda_graph = sim.cfg.physics.use_cuda_graph
    cfg.camera.update_latest_camera_pose = True
    cfg.camera.renderer_cfg.depth_clipping_behavior = "max" if sim.cfg.physics.use_cuda_graph else "none"
    scene = InteractiveScene(cfg, sim)
    y, x = torch.meshgrid(
        torch.arange(cfg.camera.height, device=sim.device),
        torch.arange(cfg.camera.width, device=sim.device),
        indexing="ij",
    )
    far_clip = cfg.camera.spawn.clipping_range[1]
    background = far_clip if cfg.camera.renderer_cfg.depth_clipping_behavior == "max" else 0.0
    for _ in range(2):
        sim.reset()
        sim.step()
        scene.update(sim.get_physics_dt())

        camera = scene["camera"]
        matrix = camera.data.intrinsic_matrices.torch[0]
        ray_length = torch.sqrt(
            1 + ((x + 0.5 - matrix[0, 2]) / matrix[0, 0]) ** 2 + ((y + 0.5 - matrix[1, 2]) / matrix[1, 1]) ** 2
        )
        for height in (RAY_START_HEIGHT, RAY_START_HEIGHT + 0.1):
            carrier = scene["sensor_body"]
            pose = carrier.data.root_link_pose_w.torch.clone()
            pose[:, 2] = height + RAY_OFFSET
            carrier.write_root_pose_to_sim_index(root_pose=pose)
            sim.step()
            scene.update(sim.get_physics_dt())

            # A downward camera sees constant planar depth; oblique rays travel farther to the ground.
            expected_ray = height * ray_length
            hit = expected_ray < far_clip
            assert hit.any() and (~hit).any()
            expected_plane = torch.where(hit, height, background)
            expected_ray = torch.where(hit, expected_ray, background)
            outputs = camera.data.output
            for name in ("depth", "distance_to_image_plane"):
                torch.testing.assert_close(outputs[name].torch[0, ..., 0], expected_plane, atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(
                outputs["distance_to_camera"].torch[0, ..., 0], expected_ray, atol=1e-5, rtol=1e-5
            )
            distances = scene["raycast"].data.ray_distances.torch
            torch.testing.assert_close(distances, torch.full_like(distances, height), atol=1e-3, rtol=0)

        camera, raycast = scene["camera"], scene["raycast"]
        assert camera._renderer.backend is raycast.backend is sim.backend_manager.backend
        assert (raycast._graph is not None) == cfg.raycast.use_cuda_graph
        assert (
            camera._renderer._camera_render_data[camera._render_data].graph is not None
        ) == cfg.camera.renderer_cfg.use_cuda_graph
