# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Lidar pose composition, return-layout, and reset contracts."""

from __future__ import annotations

import contextlib
import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import warp as wp
from isaaclab_ov.renderers import OVRTXLidarCfg
from isaaclab_ov.renderers.ovrtx_compat import requires_ovstage, uses_ovrtx_08

from isaaclab.utils import validate
from isaaclab.utils.warp import ProxyArray


def _lidar_cfg(**overrides) -> OVRTXLidarCfg:
    """Build a one-ray lidar config. ``overrides`` replace the valid defaults.

    ``max_returns`` is 1 so a slot-count case measures the firing pattern. The schema default is 2.
    """
    values = {
        "prim_path": "/World/envs/env_.*/Lidar",
        "azimuth_deg": [0.0],
        "elevation_deg": [0.0],
        "fire_time_ns": [0],
        "channel_id": [0],
        "max_returns": 1,
    }
    values.update(overrides)
    return OVRTXLidarCfg(**values)


def test_lidar_cfg_rejects_dropped_misses():
    """Compacted returns cannot be placed in their original ray slots."""
    with pytest.raises(ValueError, match="include_invalid_points=True"):
        validate(_lidar_cfg(include_invalid_points=False))


def test_lidar_cfg_rejects_a_non_positive_azimuth_step():
    """A rotary step of zero cannot divide the azimuth window."""
    with pytest.raises(ValueError, match="rot_pattern_firing_res_deg"):
        _lidar_cfg(rot_pattern_firing_res_deg=0.0)


@pytest.mark.parametrize(
    ("overrides", "expected"),
    [
        (
            {
                "scan_type": "solidState",
                "azimuth_deg": [0.0, 1.0],
                "elevation_deg": [0.0, 0.0],
                "fire_time_ns": [0, 0],
                "channel_id": [0, 1],
                "max_returns": 2,
            },
            4,
        ),
        (
            {
                "scan_type": "solidState",
                "azimuth_deg": [0.0, 1.0, 2.0],
                "elevation_deg": [0.0, 0.0, 0.0],
                "fire_time_ns": [0, 0, 0],
                "channel_id": [0, 1, 2],
                "tiled_subsampling": 2,
            },
            1,
        ),
        ({"scan_type": "rotary", "rot_pattern_firing_res_deg": 90.0}, 4),
        (
            {
                "scan_type": "rotary",
                "rot_pattern_firing_res_deg": 10.0,
                "valid_start_azimuth_deg": 350.0,
                "valid_end_azimuth_deg": 10.0,
            },
            2,
        ),
    ],
)
def test_lidar_scan_slot_count(overrides, expected):
    """A solid-state scan keeps one slot per pattern ray, and a rotary scan repeats that pattern."""
    assert _lidar_cfg(**overrides).num_rays() == expected


@pytest.mark.ov
def test_lidar_world_pose_composes_a_rotated_parent():
    """A parent yaw moves the offset off the world X axis."""
    pytest.importorskip("ovrtx")
    from isaaclab_ov.renderers.ovrtx_renderer import OVRTXLidarRenderData

    from isaaclab.sensors import LidarData

    half = math.sqrt(0.5)
    parent_pos = torch.tensor([[2.0, 3.0, 4.0]])
    parent_quat = torch.tensor([[0.0, 0.0, half, half]])
    parent = SimpleNamespace(
        get_world_poses=lambda: (SimpleNamespace(torch=parent_pos), SimpleNamespace(torch=parent_quat))
    )
    data = OVRTXLidarRenderData("Lidar", LidarData(1, 1, "cpu"), ["/Lidar"], 1)
    data.parent = parent
    data.local_pos = torch.tensor([[1.0, 0.0, 0.0]])
    data.local_quat = torch.tensor([[0.0, 0.0, 0.0, 1.0]])
    data.pos_w = ProxyArray(wp.empty(1, dtype=wp.vec3f, device="cpu"))
    data.quat_w = ProxyArray(wp.empty(1, dtype=wp.quatf, device="cpu"))

    position, orientation = data.world_poses()
    torch.testing.assert_close(position.torch, torch.tensor([[2.0, 4.0, 4.0]]))
    torch.testing.assert_close(orientation.torch, parent_quat)


@contextlib.contextmanager
def _mock_ovrtx_version(monkeypatch, raw_version: str):
    """Override the reported ``ovrtx`` package version for ``ovrtx_compat``."""
    from isaaclab_ov.renderers import ovrtx_compat

    real_version = ovrtx_compat.importlib.metadata.version
    with monkeypatch.context() as patch:
        patch.setattr(
            ovrtx_compat.importlib.metadata,
            "version",
            lambda name: raw_version if name == "ovrtx" else real_version(name),
        )
        patch.setattr(ovrtx_compat, "OVRTX_VERSION", ovrtx_compat._detect_ovrtx_version())
        yield


@pytest.mark.kitless
@pytest.mark.parametrize(
    ("raw_version", "harmonized"),
    [
        ("0.7.0.1794596436", False),
        ("0.8.0.dev1795501657+main.5271b279", True),
    ],
)
def test_spawn_lidar_authors_runtime_schema(monkeypatch, raw_version, harmonized):
    """Pre-release 0.8 builds select the harmonized OmniSensorLidar schema; 0.7 keeps OmniLidar."""
    from isaaclab_ov.renderers import ovrtx_lidar_sensor

    from pxr import Usd

    import isaaclab.sim as sim_utils

    stage = Usd.Stage.CreateInMemory()
    with _mock_ovrtx_version(monkeypatch, raw_version), sim_utils.use_stage(stage):
        prim = ovrtx_lidar_sensor.spawn_lidar(
            "/World/Lidar",
            _lidar_cfg(
                prim_path="/World/Lidar",
                frame_rate=(25.0, 2.0),
                elements_coords_type="SPHERICAL",
                output_frame_of_reference="WORLD",
                tiled_subsampling=0,
                return_processing_mode="directDetector",
            ),
        )

    schemas = tuple(prim.GetMetadata("apiSchemas").GetAddedOrExplicitItems())
    assert not prim.GetAttribute("cameraSensorType").IsValid()
    if harmonized:
        assert prim.GetTypeName() == "OmniSensorLidar"
        assert schemas == ("OmniSensorLidarGenericWpmAPI", "OmniSensorLidarGenericWpmFiringPatternAPI:p001")
        assert prim.GetAttribute("omni:sensor:modelName").Get() == "lidar.generic.wpm"
        assert prim.GetAttribute("omni:sensor:modelVendor").Get() == "nvidia"
        assert tuple(prim.GetAttribute("omni:sensor:frameRateHz").Get()) == (25.0, 2.0)
        assert prim.GetAttribute("omni:sensor:lidar:generic:wpm:elementsCoordsType").Get() == "spherical"
        assert prim.GetAttribute("omni:sensor:lidar:generic:wpm:outputFrameOfReference").Get() == "world"
        assert prim.GetAttribute("omni:sensor:lidar:generic:wpm:returnProcessingMode").Get() == "directDetector"
        assert prim.GetAttribute("omni:sensor:lidar:generic:wpm:tiledSubsampling").Get() == 1
    else:
        assert prim.GetTypeName() == "OmniLidar"
        assert schemas == ("OmniSensorGenericLidarWpmAPI", "OmniSensorGenericLidarWpmFiringPatternAPI:p001")
        assert prim.GetAttribute("omni:sensor:modelName").Get() == "LidarWpm"
        assert tuple(prim.GetAttribute("omni:sensor:frameRate").Get()) == (25.0, 2.0)
        assert prim.GetAttribute("omni:sensor:LidarWpm:elementsCoordsType").Get() == "SPHERICAL"
        assert prim.GetAttribute("omni:sensor:LidarWpm:outputFrameOfReference").Get() == "WORLD"
        assert prim.GetAttribute("omni:sensor:LidarWpm:returnProcessingMode").Get() == "directDetector"
        assert prim.GetAttribute("omni:sensor:LidarWpm:tiledSubSampling").Get() == 0


@pytest.mark.kitless
@pytest.mark.parametrize(
    ("raw_version", "layout"),
    [
        ("0.7.0.1794596436", "interleaved_2d"),
        ("0.7.0.1794596436", "interleaved_3d"),
        ("0.8.0.dev1796300399+main.a8c1467e", "planar_3d"),
    ],
)
def test_cpu_mapped_spherical_cloud_preserves_returns(monkeypatch, raw_version, layout):
    """Disambiguate three-ray interleaved 0.7 clouds from three-ray planar 0.8 clouds."""
    from isaaclab_ov.renderers.ovrtx_lidar import copy_tiled_point_cloud

    from isaaclab.sensors import LidarData

    class MappedCloud(dict):
        params = {"coordsType": np.array([1]), "tileStridePoints": np.array([3])}
        if layout != "interleaved_2d":
            params["tileCount"] = np.array([2])

    interleaved = np.array([[90.0, -30.0, 2.0], [10.0, 20.0, 3.0], [0.0, 0.0, 4.0]], dtype=np.float32)
    if layout == "planar_3d":
        coordinates = np.array([[[90.0, 10.0, 0.0], [-30.0, 20.0, 0.0], [2.0, 3.0, 4.0]]], dtype=np.float32)
        flags = np.array([[0x40, 0, 0x40]], dtype=np.uint8)
        intensity = np.array([[0.75, 1.0, 0.5]], dtype=np.float32)
    else:
        coordinates = interleaved[None, :, :] if layout == "interleaved_3d" else interleaved
        flags = np.array([0x40, 0, 0x40], dtype=np.int32)
        intensity = np.array([0.75, 1.0, 0.5], dtype=np.float32)
    cloud = MappedCloud(
        Coordinates=np.concatenate((coordinates, coordinates), axis=0),
        Flags=np.concatenate((flags, flags), axis=0),
        Intensity=np.concatenate((intensity, intensity), axis=0),
    )

    data = LidarData(2, 3, "cpu")
    env_mask = wp.array([True, False], dtype=wp.bool, device="cpu")
    with _mock_ovrtx_version(monkeypatch, raw_version):
        copy_tiled_point_cloud(cloud, data.points.torch, data.intensity.torch, data.valid.torch, env_mask=env_mask)
    torch.testing.assert_close(data.points.torch[0, 0], torch.tensor([0.0, math.sqrt(3.0), -1.0]))
    assert torch.isinf(data.points.torch[0, 1]).all()
    torch.testing.assert_close(data.points.torch[0, 2], torch.tensor([4.0, 0.0, 0.0]))
    torch.testing.assert_close(data.valid.torch, torch.tensor([[True, False, True], [False, False, False]]))
    torch.testing.assert_close(data.intensity.torch, torch.tensor([[0.75, 0.0, 0.5], [0.0, 0.0, 0.0]]))

    assert torch.isinf(data.points.torch[1]).all()


@pytest.mark.integration
@pytest.mark.rendering
@pytest.mark.ov
@pytest.mark.skipif(not wp.is_cuda_available(), reason="Tiled lidar capture requires CUDA.")
@pytest.mark.parametrize("lazy", [True, False], ids=["lazy", "eager"])
def test_tiled_lidar_returns_are_local_to_each_environment(lazy):
    """Identical targets give sensor-local hits, and resetting one tile preserves the other."""
    from unittest.mock import patch

    import ovrtx

    import isaaclab.sim as sim_utils
    from isaaclab.assets import RigidObjectCfg
    from isaaclab.scene import InteractiveSceneCfg
    from isaaclab.utils import configclass, instantiate, replace
    from isaaclab.visualizers import VisualizerCfg

    @configclass
    class SceneCfg(InteractiveSceneCfg):
        target = RigidObjectCfg(
            prim_path="{ENV_REGEX_NS}/Target",
            spawn=sim_utils.CuboidCfg(
                size=(4.0, 4.0, 1.0),
                rigid_props=sim_utils.UsdPhysicsRigidBodyCfg(kinematic_enabled=True),
                collision_props=sim_utils.UsdPhysicsCollisionCfg(),
                mass_props=sim_utils.MassCfg(mass=1.0),
            ),
        )
        # Two rays, fired together. instant_lidar publishes the whole scan in one render step.
        lidar = _lidar_cfg(
            prim_path="{ENV_REGEX_NS}/Lidar",
            scan_type="solidState",
            azimuth_deg=[-8.0, 12.0],
            elevation_deg=[-5.0, 10.0],
            fire_time_ns=[0, 0],
            channel_id=[0, 1],
            instant_lidar=True,
            offset=OVRTXLidarCfg.OffsetCfg(pos=(0.2, 0.1, 3.0), rot=(0.0, 0.0, 0.5, math.sqrt(0.75))),
        )

        # Same pattern in spherical coordinates and in the world frame. replace() keeps instant_lidar.
        spherical = replace(lidar, prim_path="{ENV_REGEX_NS}/Spherical", elements_coords_type="SPHERICAL")
        world = replace(lidar, prim_path="{ENV_REGEX_NS}/WorldLidar", output_frame_of_reference="WORLD")
        world_spherical = replace(world, prim_path="{ENV_REGEX_NS}/WorldSpherical", elements_coords_type="SPHERICAL")
        periodic = replace(lidar, prim_path="{ENV_REGEX_NS}/Periodic", update_period=10.0)

    if requires_ovstage():
        from isaaclab_newton.physics import NewtonCfg

        physics = NewtonCfg()
    else:
        from isaaclab_ov.physics import OvPhysxCfg

        physics = OvPhysxCfg()

    sim_cfg = sim_utils.SimulationCfg(physics=physics)
    sim_cfg.visualizer_cfgs = VisualizerCfg(headless=True)
    with sim_utils.build_simulation_context(sim_cfg=sim_cfg) as sim:
        scene = instantiate(SceneCfg(num_envs=2, env_spacing=8.0, lazy_sensor_update=lazy), sim)
        sim.register_interactive_scene(scene)
        sim.reset()
        sim.step(render=False)
        scene.update(sim.get_physics_dt())
        lidar = scene["lidar"]
        data = lidar.data
        points, valid = data.points.torch, data.valid.torch

        # Both tiles hit. Each environment has two rays, and every return is valid and finite.
        assert points.shape == (2, 2, 3)
        assert valid.all()
        assert torch.isfinite(points).all()

        # Hits are sensor-local. The tiles are 8 m apart, so a world-frame leak would separate the rows.
        torch.testing.assert_close(points[0], points[1], atol=1e-3, rtol=0.0)

        # Spherical samples convert to the same Cartesian points. This does not compare sensor and world frames.
        for native, converted in ((lidar, scene["spherical"]), (scene["world"], scene["world_spherical"])):
            expected, actual = native.data, converted.data
            assert expected.valid.torch.all()
            torch.testing.assert_close(actual.valid.torch, expected.valid.torch)
            torch.testing.assert_close(actual.points.torch, expected.points.torch, atol=1e-4, rtol=1e-5)

        # Reset is per environment. Clearing tile 0 leaves the captured returns of tile 1 in place.
        kept = points[1].clone()
        lidar.reset(env_ids=[0])
        assert not lidar.data.valid.torch[0].any()
        assert not torch.isfinite(lidar.data.points.torch[0]).any()
        assert lidar.data.valid.torch[1].all()
        torch.testing.assert_close(lidar.data.points.torch[1], kept)

        # After a reset of environment 0, the periodic lidar captures again but writes only that
        # environment. Environment 1 is not due and keeps its scan although its target moved.
        periodic = scene["periodic"]
        periodic_kept = periodic.data.points.torch[1].clone()
        periodic.reset(env_ids=[0])
        target = scene["target"]
        pose = target.data.root_link_pose_w.torch.clone()
        pose[1, :3] += pose.new_tensor([0.3, 0.3, -0.3])
        target.write_root_pose_to_sim_index(root_pose=pose)
        sim.step(render=False)
        scene.update(sim.get_physics_dt())
        assert not torch.allclose(lidar.data.points.torch[1], kept, atol=1e-3)
        assert periodic.data.valid.torch[0].all()
        torch.testing.assert_close(periodic.data.points.torch[1], periodic_kept)

        # Force publication on Warp's stream and immediately consume the moved target on a separate Torch stream.
        consumer = torch.cuda.Stream(device=points.device)
        observed = torch.empty_like(points)
        with patch.object(ovrtx.Renderer, "step_async", side_effect=AssertionError("unexpected render")) as submit:
            with torch.cuda.stream(wp.stream_to_torch(periodic.device)):
                torch.cuda._sleep(50_000_000)  # Expose a missing wait for the final copy.
            with torch.cuda.stream(consumer):
                periodic.update(0.0, force_recompute=True)
                observed.copy_(periodic.data.points.torch)
            torch.cuda.current_stream(points.device).wait_stream(consumer)
            torch.testing.assert_close(observed, lidar.data.points.torch, atol=1e-3, rtol=0.0)
            submit.assert_not_called()


@pytest.mark.integration
@pytest.mark.rendering
@pytest.mark.ov
@pytest.mark.skipif(not wp.is_cuda_available(), reason="Tiled lidar capture requires CUDA.")
@pytest.mark.parametrize(("lazy", "asynchronous"), [(True, False), (False, True)], ids=["lazy-sync", "eager-async"])
def test_camera_and_lidars_on_one_engine_advance_its_clock_by_physics_time(monkeypatch, lazy, asynchronous):
    """Sensor updates sample a shared engine once per tick; subsequent reads add no native steps."""
    import ovrtx
    from isaaclab_ov.physics import OvPhysxCfg
    from isaaclab_ov.renderers import OVRTXRendererCfg

    import isaaclab.sim as sim_utils
    from isaaclab.assets import RigidObjectCfg
    from isaaclab.scene import InteractiveSceneCfg
    from isaaclab.sensors import CameraCfg
    from isaaclab.utils import configclass, instantiate, replace

    steps = []
    native_step_async = ovrtx.Renderer.step_async

    # Every path submits through step_async.
    def record(self, render_products, delta_time, **kwargs):
        steps.append((delta_time, frozenset(render_products)))
        return native_step_async(self, render_products, delta_time, **kwargs)

    monkeypatch.setattr(ovrtx.Renderer, "step_async", record)

    @configclass
    class SceneCfg(InteractiveSceneCfg):
        target = RigidObjectCfg(
            prim_path="{ENV_REGEX_NS}/Target",
            spawn=sim_utils.CuboidCfg(
                size=(4.0, 4.0, 1.0),
                rigid_props=sim_utils.UsdPhysicsRigidBodyCfg(kinematic_enabled=True),
                collision_props=sim_utils.UsdPhysicsCollisionCfg(),
                mass_props=sim_utils.MassCfg(mass=1.0),
            ),
        )
        lidar = _lidar_cfg(
            prim_path="{ENV_REGEX_NS}/Lidar",
            scan_type="solidState",
            instant_lidar=True,
            offset=OVRTXLidarCfg.OffsetCfg(pos=(0.0, 0.0, 3.0)),
            renderer_cfg=OVRTXRendererCfg(motion_bvh="auto", async_rendering=asynchronous),
        )
        other_lidar = replace(lidar, prim_path="{ENV_REGEX_NS}/OtherLidar")
        # The lidars' renderer settings, so the camera renders on their engine.
        camera = CameraCfg(
            prim_path="{ENV_REGEX_NS}/Camera",
            height=16,
            width=16,
            data_types=["distance_to_image_plane"],
            spawn=sim_utils.PinholeCameraCfg(clipping_range=(0.1, 20.0)),
            offset=CameraCfg.OffsetCfg(pos=(0.0, 0.0, 6.0), rot=(0.0, 0.0, 0.0, 1.0), convention="opengl"),
            renderer_cfg=lidar.renderer_cfg,
        )

    with sim_utils.build_simulation_context(sim_cfg=sim_utils.SimulationCfg(physics=OvPhysxCfg())) as sim:
        scene = instantiate(SceneCfg(num_envs=2, env_spacing=8.0, lazy_sensor_update=lazy), sim)
        sim.register_interactive_scene(scene)
        sim.reset()
        camera, lidars = scene["camera"], (scene["lidar"], scene["other_lidar"])
        assert camera._renderer.backend is lidars[0]._renderer.backend is lidars[1]._renderer.backend
        dt = sim.get_physics_dt()
        orders = [(camera, *lidars), (lidars[1], camera, lidars[0]), (*lidars, camera)]
        advances = (1, 3, 1)
        for count, order in zip(advances, orders):
            for _ in range(count):
                before_step = len(steps)
                sim.step(render=False)
                assert len(steps) == before_step
                scene.update(dt)
            before_read = len(steps)
            assert len([delta for delta, _ in steps if delta > 0.0]) == sim.get_physics_step_count()
            for sensor in order:
                sensor.data
            for lidar in lidars:
                assert lidar.data.valid.torch.all()
            assert len(steps) == before_read

        timed = [(delta, products) for delta, products in steps if delta > 0.0]
        expected_intervals = [dt] * sum(advances)
        assert [delta for delta, _ in timed] == pytest.approx(expected_intervals)
        assert sum(delta for delta, _ in steps) == pytest.approx(sum(advances) * dt)
        expected = {path for lidar in lidars for path in lidar._render_data.render_product_paths}
        expected.update(camera._renderer._camera_render_data[camera._render_data].render_product_paths)
        assert all(products == expected for _, products in steps)
        if lazy:
            # Move the camera after a lidar sample, before consuming its image at this same tick.
            positions = camera.data.pos_w.torch.clone()
            sim.step(render=False)
            scene.update(dt)
            positions[:, 2] += 2.0
            camera.set_world_poses(positions=positions)
            depth = camera.data.output["distance_to_image_plane"].torch
            torch.testing.assert_close(depth[:, 8, 8, 0], depth.new_full((2,), 7.5), atol=1e-3, rtol=0.0)
            assert steps[-1][0] == 0.0

        for lidar in lidars:
            lidar._renderer.cleanup_lidar(lidar._render_data)
        before_cleanup = len(steps)
        sim.step(render=False)
        camera.update(dt)
        assert len(steps) == before_cleanup
        camera.data
        assert steps[-1][0] == pytest.approx(dt)
        assert steps[-1][1] == set(camera._renderer._camera_render_data[camera._render_data].render_product_paths)


@pytest.mark.integration
@pytest.mark.rendering
@pytest.mark.ov
@pytest.mark.skipif(not wp.is_cuda_available(), reason="Tiled lidar capture requires CUDA.")
def test_sparse_lidar_read_preserves_motion_within_a_scan():
    """A 10 Hz scan retains intermediate target heights sampled at 50 Hz, with no reads during the sweep."""
    from isaaclab_ov.physics import OvPhysxCfg

    import isaaclab.sim as sim_utils
    from isaaclab.assets import RigidObjectCfg
    from isaaclab.scene import InteractiveSceneCfg
    from isaaclab.utils import configclass, instantiate

    @configclass
    class SceneCfg(InteractiveSceneCfg):
        target = RigidObjectCfg(
            prim_path="{ENV_REGEX_NS}/Target",
            spawn=sim_utils.CuboidCfg(
                size=(4.0, 4.0, 1.0),
                rigid_props=sim_utils.UsdPhysicsRigidBodyCfg(kinematic_enabled=True),
                collision_props=sim_utils.UsdPhysicsCollisionCfg(),
                mass_props=sim_utils.MassCfg(mass=1.0),
            ),
        )
        lidar = _lidar_cfg(
            rot_pattern_firing_res_deg=90.0,
            output_frame_of_reference="WORLD",
            offset=OVRTXLidarCfg.OffsetCfg(pos=(0.0, 0.0, 3.0)),
        )

    cfg = sim_utils.SimulationCfg(dt=0.02, physics=OvPhysxCfg())
    with sim_utils.build_simulation_context(sim_cfg=cfg) as sim:
        scene = instantiate(SceneCfg(num_envs=1, env_spacing=4.0), sim)
        sim.register_interactive_scene(scene)
        sim.reset()
        target = scene["target"]
        pose = target.data.root_link_pose_w.torch.clone()
        for height in (0.0, 0.5, 1.0, 0.5, 0.5, 0.0):
            pose[:, 2] = height
            target.write_root_pose_to_sim_index(root_pose=pose)
            sim.step(render=False)
            scene.update(sim.get_physics_dt())
        data = scene["lidar"].data
        assert data.valid.torch.any()
        heights = data.points.torch[..., 2][data.valid.torch]
        # Simulating only from the final pose would place every hit on z=0.5.
        assert heights.max().item() > 0.75
        assert heights.min().item() >= 0.49
        assert heights.max().item() <= 1.51


@pytest.mark.integration
@pytest.mark.rendering
@pytest.mark.ov
@pytest.mark.skipif(not wp.is_cuda_available(), reason="Tiled lidar capture requires CUDA.")
def test_referenced_lidar_follows_authored_mount():
    """A referenced lidar scans from its translated and tilted mount as the parent moves."""
    from isaaclab_ov.physics import OvPhysxCfg
    from isaaclab_ov.renderers.ovrtx_lidar_sensor import spawn_lidar

    import isaaclab.sim as sim_utils
    from isaaclab.assets import RigidObjectCfg
    from isaaclab.scene import InteractiveSceneCfg
    from isaaclab.sensors import CameraCfg
    from isaaclab.utils import configclass, instantiate

    def spawn_platform(path, cfg, **kwargs):
        platform = sim_utils.spawn_cuboid(path, cfg, **kwargs)
        # 30° about Y pitches the forward ray off vertical. The mount is 3 m above the platform origin.
        mount = OVRTXLidarCfg.OffsetCfg(
            pos=(0.3, 0.0, 3.0), rot=(0.0, math.sin(math.pi / 12), 0.0, math.cos(math.pi / 12))
        )
        spawn_lidar(
            str(platform.GetPath()) + "/Lidar",
            _lidar_cfg(scan_type="solidState", offset=mount, output_frame_of_reference="WORLD", instant_lidar=True),
        )
        return platform

    @configclass
    class SceneCfg(InteractiveSceneCfg):
        platform = RigidObjectCfg(
            prim_path="{ENV_REGEX_NS}/Platform",
            spawn=sim_utils.CuboidCfg(
                func=spawn_platform,
                size=(4.0, 4.0, 1.0),
                rigid_props=sim_utils.UsdPhysicsRigidBodyCfg(kinematic_enabled=True),
                collision_props=sim_utils.UsdPhysicsCollisionCfg(),
                mass_props=sim_utils.MassCfg(mass=1.0),
            ),
        )
        # spawn=None binds the prim authored on the platform instead of creating another lidar.
        lidar = _lidar_cfg(
            prim_path="{ENV_REGEX_NS}/Platform/Lidar",
            spawn=None,
            scan_type="solidState",
            output_frame_of_reference="WORLD",
        )
        camera = CameraCfg(
            prim_path="{ENV_REGEX_NS}/Camera",
            height=16,
            width=16,
            data_types=["rgb"],
            spawn=sim_utils.PinholeCameraCfg(),
            renderer_cfg=lidar.renderer_cfg,
        )

    with sim_utils.build_simulation_context(sim_cfg=sim_utils.SimulationCfg(physics=OvPhysxCfg())) as sim:
        scene = instantiate(SceneCfg(num_envs=2, env_spacing=8.0), sim)
        sim.register_interactive_scene(scene)
        sim.reset()
        platform = scene["platform"]
        pose = platform.data.root_link_pose_w.torch.clone()

        # The top face is at z = 0.5. A 30° tilt over the remaining 2.5 m shifts the hit toward -X.
        local_hit = pose.new_tensor([0.3 - 2.5 * math.tan(math.pi / 6), 0.0, 0.5])

        # The first pass leaves both platforms still. The second moves environment 1 by 0.4 m.
        for displacement in (0.0, 0.4):
            pose[1, 0] += displacement
            platform.write_root_pose_to_sim_index(root_pose=pose)
            sim.step()
            scene.update(sim.get_physics_dt())
            # Sampling already observed the mounted lidar; camera reads do not advance it again.
            scene["camera"].data
            data = scene["lidar"].data

            # Both tiles hit. World points follow the platform: pose plus the platform-frame hit.
            assert data.valid.torch.all()
            torch.testing.assert_close(data.points.torch[:, 0], pose[:, :3] + local_hit, atol=1e-3, rtol=0.0)


@pytest.mark.integration
@pytest.mark.rendering
@pytest.mark.ov
@pytest.mark.skipif(not wp.is_cuda_available(), reason="Tiled lidar capture requires CUDA.")
@pytest.mark.parametrize("update_period", [0.0, 0.05, 0.1, 0.2, 0.25])
@pytest.mark.parametrize("instant_lidar", [False, True])
@pytest.mark.parametrize(
    "frame_rate",
    [
        (10.0, 1.0),
        pytest.param(
            (60.0, 1.0),
            marks=pytest.mark.skipif(
                not uses_ovrtx_08(),
                reason="A 60 Hz lidar scan ends 1 ns early and is not published.",
            ),
        ),
    ],
)
def test_lidar_capture(update_period, instant_lidar, frame_rate):
    """Two lidars with different frame rates on one engine each publish a complete scan when the physics time closes
    one of their own scans, and hold it until the next. Both see the same static scene."""
    from isaaclab_ov.physics import OvPhysxCfg

    import isaaclab.sim as sim_utils
    from isaaclab.assets import RigidObjectCfg
    from isaaclab.scene import InteractiveSceneCfg
    from isaaclab.utils import configclass, instantiate, replace

    @configclass
    class SceneCfg(InteractiveSceneCfg):
        target = RigidObjectCfg(
            prim_path="{ENV_REGEX_NS}/Target",
            spawn=sim_utils.CuboidCfg(
                size=(4.0, 4.0, 1.0),
                rigid_props=sim_utils.UsdPhysicsRigidBodyCfg(kinematic_enabled=True),
                collision_props=sim_utils.UsdPhysicsCollisionCfg(),
                mass_props=sim_utils.MassCfg(mass=1.0),
            ),
        )
        lidar = OVRTXLidarCfg(
            prim_path="{ENV_REGEX_NS}/Lidar",
            frame_rate=frame_rate,
            scan_type="solidState",
            azimuth_deg=[-8.0, 12.0],
            elevation_deg=[-5.0, 10.0],
            fire_time_ns=[0, 0],
            channel_id=[0, 1],
            max_returns=1,
            instant_lidar=instant_lidar,
            update_period=update_period,
            offset=OVRTXLidarCfg.OffsetCfg(pos=(0.2, 0.1, 3.0), rot=(0.0, 0.0, 0.5, math.sqrt(0.75))),
        )
        # Equal renderer settings, so this lidar scans on the same engine at its own rate. Its equal update period
        # keeps the engine stepping several physics steps at once when the period is longer than a step.
        fast_lidar = replace(lidar, prim_path="{ENV_REGEX_NS}/FastLidar", frame_rate=(20.0, 1.0), instant_lidar=False)

    with sim_utils.build_simulation_context(sim_cfg=sim_utils.SimulationCfg(physics=OvPhysxCfg())) as sim:
        scene = instantiate(SceneCfg(num_envs=2, env_spacing=8.0), sim)
        sim.register_interactive_scene(scene)
        sim.reset()
        dt = sim.get_physics_dt()
        lidars = (scene["lidar"], scene["fast_lidar"])
        assert lidars[0]._renderer.backend is lidars[1]._renderer.backend
        # These update periods are exact physics-tick multiples. Compute expected capture times independently
        # of the sensor's floating-point scheduler; reset makes tick 1 the first capture.
        period_ticks = max(1, round(update_period / dt))
        held = [None, None]
        for tick in range(1, math.ceil(0.5 / dt) + 1):
            sim.step()
            scene.update(dt)
            capture_tick = 1 + (tick - 1) // period_ticks * period_ticks
            previous_tick = max(0, capture_tick - period_ticks)
            for index, lidar in enumerate(lidars):
                cfg = lidar.cfg
                scan_period = cfg.frame_rate[1] / cfg.frame_rate[0]
                closed = cfg.instant_lidar or math.floor((capture_tick * dt + 1e-9) / scan_period) > math.floor(
                    (previous_tick * dt + 1e-9) / scan_period
                )
                data = lidar.data
                detail = f"rate={cfg.frame_rate} instant={cfg.instant_lidar} period={update_period} tick={tick}"
                if closed:
                    assert data.valid.torch.all(), f"{detail} returned an incomplete scan"
                    assert torch.isfinite(data.points.torch).all(), f"{detail} returned a non-finite hit"
                    held[index] = (data.points.torch.clone(), data.intensity.torch.clone(), data.valid.torch.clone())
                elif held[index] is not None:
                    for name, expected in zip(("points", "intensity", "valid"), held[index]):
                        torch.testing.assert_close(getattr(data, name).torch, expected, msg=f"{detail} changed {name}")
                else:
                    assert not data.valid.torch.any(), f"{detail} published a finished scan early"
            if all(scan is not None for scan in held):
                torch.testing.assert_close(held[1][0], held[0][0], atol=1e-3, rtol=0.0)
