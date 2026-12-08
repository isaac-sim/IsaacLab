# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Lidar pose composition, return-layout, and reset contracts."""

from __future__ import annotations

import contextlib
import gc
import math
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch
import warp as wp
from isaaclab_ov.renderers import OVRTXLidarCfg
from isaaclab_ov.renderers.ovrtx_compat import uses_ovrtx_08
from isaaclab_ov.renderers.ovrtx_lidar_sensor import OVRTXLidar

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


def _lidar_without_runtime(*, num_envs: int, is_global: bool = False) -> OVRTXLidar:
    """Build a lidar without spawning a prim or renderer."""
    lidar = OVRTXLidar.__new__(OVRTXLidar)
    lidar._initialize_handle = None
    lidar._invalidate_initialize_handle = None
    lidar._prim_deletion_handle = None
    lidar._debug_vis_handle = None
    lidar._renderer = None
    lidar._render_data = None
    lidar._parent_view = None
    lidar._is_global = is_global
    lidar._num_envs = num_envs
    lidar._device = "cpu"
    lidar._data_dirty = False
    lidar._ALL_ENV_MASK = wp.ones(num_envs, dtype=wp.bool, device="cpu")
    lidar._reset_mask = wp.zeros(num_envs, dtype=wp.bool, device="cpu")
    lidar._create_timing_buffers()
    return lidar


def test_lidar_pose_writer_tracks_parent_and_releases_deleted_sensor():
    """The engine writes the mounted pose without keeping a deleted sensor or its product alive."""
    lidar = _lidar_without_runtime(num_envs=1)
    lidar._local_pos = torch.tensor([1.0, 0.0, 0.0])
    lidar._local_quat = torch.tensor([0.0, 0.0, 0.0, 1.0])
    lidar._pos_w = ProxyArray(wp.zeros(1, dtype=wp.vec3f, device="cpu"))
    lidar._quat_w = ProxyArray(wp.zeros(1, dtype=wp.quatf, device="cpu"))
    half = math.sqrt(0.5)
    parent_pos = torch.tensor([[2.0, 3.0, 4.0]])
    parent_quat = torch.tensor([[0.0, 0.0, half, half]])
    lidar._parent_view = SimpleNamespace(
        get_world_poses=lambda: (SimpleNamespace(torch=parent_pos), SimpleNamespace(torch=parent_quat)),
        close=lambda: None,
    )

    from isaaclab_ov.renderers.ovrtx_renderer import OVRTXLidarRenderData, OVRTXRenderer

    from isaaclab.sensors import LidarData

    renderer = OVRTXRenderer.__new__(OVRTXRenderer)
    renderer._lidars = []
    renderer.backend = SimpleNamespace(lidars={})
    renderer.update_lidar = MagicMock()
    lidar._renderer = renderer
    lidar._fallback_origins = lidar._fallback_quat = None
    render_data = OVRTXLidarRenderData("LifetimeProbe", ["/Lidar"], LidarData(1, 1, "cpu"))
    lidar._render_data = render_data
    renderer._lidars.append(render_data)
    renderer.backend.lidars[render_data] = renderer
    render_data.resources.callback(renderer.backend.lidars.pop, render_data, None)
    released = MagicMock()
    render_data.resources.callback(released)
    parent_closed = MagicMock()
    lidar._parent_view.close = parent_closed
    # A parent yaw moves the offset off the world X axis instead of adding it to the origin.
    render_data.prepare = lidar._create_pose_writer()
    render_data.prepare()

    torch.testing.assert_close(lidar._pos_w.torch, torch.tensor([[2.0, 4.0, 4.0]]))
    torch.testing.assert_close(lidar._quat_w.torch, parent_quat)
    renderer.update_lidar.assert_called_once_with(render_data, lidar._pos_w, lidar._quat_w)
    # Keep the engine alive while dropping its sensor. The kept pose writer must
    # not prevent normal destruction from releasing the product and parent view.
    del lidar
    gc.collect()
    released.assert_called_once_with()
    parent_closed.assert_called_once_with()
    assert not renderer.backend.lidars and not renderer._lidars
    assert render_data.prepare is None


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
        assert prim.GetAttribute("omni:sensor:lidar:generic:wpm:tiledSubsampling").Get() == 1
    else:
        assert prim.GetTypeName() == "OmniLidar"
        assert schemas == ("OmniSensorGenericLidarWpmAPI", "OmniSensorGenericLidarWpmFiringPatternAPI:p001")
        assert prim.GetAttribute("omni:sensor:modelName").Get() == "LidarWpm"
        assert tuple(prim.GetAttribute("omni:sensor:frameRate").Get()) == (25.0, 2.0)
        assert prim.GetAttribute("omni:sensor:LidarWpm:elementsCoordsType").Get() == "SPHERICAL"
        assert prim.GetAttribute("omni:sensor:LidarWpm:outputFrameOfReference").Get() == "WORLD"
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
def test_tiled_lidar_returns_are_local_to_each_environment():
    """Identical targets give sensor-local hits, and resetting one tile preserves the other."""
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

    with sim_utils.build_simulation_context(sim_cfg=sim_utils.SimulationCfg(physics=OvPhysxCfg())) as sim:
        scene = instantiate(SceneCfg(num_envs=2, env_spacing=8.0))
        sim.register_interactive_scene(scene)
        sim.reset()
        sim.step()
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
        sim.step()
        scene.update(sim.get_physics_dt())
        assert not torch.allclose(lidar.data.points.torch[1], kept, atol=1e-3)
        assert periodic.data.valid.torch[0].all()
        torch.testing.assert_close(periodic.data.points.torch[1], periodic_kept)


@pytest.mark.integration
@pytest.mark.rendering
@pytest.mark.ov
@pytest.mark.skipif(not wp.is_cuda_available(), reason="Tiled lidar capture requires CUDA.")
@pytest.mark.parametrize("lazy", [True, False], ids=["lazy", "eager"])
def test_camera_and_lidars_on_one_engine_advance_its_clock_by_physics_time(monkeypatch, lazy):
    """Reads of a camera and two lidars on one engine, in any order, step its clock once per physics step."""
    import ovrtx
    from isaaclab_ov.physics import OvPhysxCfg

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
            azimuth_deg=[-8.0, 12.0],
            elevation_deg=[-5.0, 10.0],
            fire_time_ns=[0, 0],
            channel_id=[0, 1],
            # Each timed step returns a complete scan, so every physics step can check the returns.
            instant_lidar=True,
            offset=OVRTXLidarCfg.OffsetCfg(pos=(0.2, 0.1, 3.0), rot=(0.0, 0.0, 0.5, math.sqrt(0.75))),
        )
        other_lidar = replace(lidar, prim_path="{ENV_REGEX_NS}/OtherLidar")
        # The lidars' renderer settings, so the camera renders on their engine.
        camera = CameraCfg(
            prim_path="{ENV_REGEX_NS}/Camera",
            height=16,
            width=16,
            data_types=["rgb"],
            spawn=sim_utils.PinholeCameraCfg(clipping_range=(0.1, 20.0)),
            offset=CameraCfg.OffsetCfg(pos=(0.0, 0.0, 6.0), rot=(0.0, 0.0, 0.0, 1.0), convention="opengl"),
            renderer_cfg=lidar.renderer_cfg,
        )

    with sim_utils.build_simulation_context(sim_cfg=sim_utils.SimulationCfg(physics=OvPhysxCfg())) as sim:
        scene = instantiate(SceneCfg(num_envs=2, env_spacing=8.0, lazy_sensor_update=lazy))
        sim.register_interactive_scene(scene)
        sim.reset()
        camera, lidars = scene["camera"], (scene["lidar"], scene["other_lidar"])
        assert camera._renderer.backend is lidars[0]._renderer.backend is lidars[1]._renderer.backend
        dt = sim.get_physics_dt()
        orders = [(camera, *lidars), (lidars[1], camera, lidars[0]), (*lidars, camera)]
        advances = (1, 3, 1)
        for count, order in zip(advances, orders):
            for _ in range(count):
                sim.step()
                scene.update(dt)
            for sensor in order:
                sensor.data
            for lidar in lidars:
                assert lidar.data.valid.torch.all()

        timed = [(delta, products) for delta, products in steps if delta > 0.0]
        expected_intervals = [count * dt for count in advances] if lazy else [dt] * sum(advances)
        assert [delta for delta, _ in timed] == pytest.approx(expected_intervals)
        assert sum(delta for delta, _ in steps) == pytest.approx(sum(advances) * dt)
        expected = {lidar._render_data.render_product_path for lidar in lidars}
        expected.update(camera._renderer._camera_render_data[camera._render_data].render_product_paths)
        assert all(products == expected for _, products in steps)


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

    with sim_utils.build_simulation_context(sim_cfg=sim_utils.SimulationCfg(physics=OvPhysxCfg())) as sim:
        scene = instantiate(SceneCfg(num_envs=2, env_spacing=8.0))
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

    with sim_utils.build_simulation_context(sim_cfg=sim_utils.SimulationCfg(physics=OvPhysxCfg())) as sim:
        scene = instantiate(SceneCfg(num_envs=2, env_spacing=8.0))
        sim.register_interactive_scene(scene)
        sim.reset()
        dt = sim.get_physics_dt()
        lidar = scene["lidar"]
        numerator, denominator = frame_rate
        scan_period = denominator / numerator
        lidar_time = 0.0
        since_capture = 0.0
        closed_scan = False
        # A step that does not close a scan leaves the last complete scan in place.
        held_scan = None
        # Half a second of sim time, reading the lidar every step like an observation term.
        for step in range(math.ceil(0.5 / dt)):
            sim.step()
            scene.update(dt)
            since_capture += dt
            # Reset leaves the sensor unsampled, so the first positive step always captures.
            if lidar_time == 0.0 or since_capture >= update_period - 1e-6:
                previous = lidar_time
                # The engine clock follows physics, so a capture scans up to the current physics time.
                lidar_time = (step + 1) * dt
                since_capture = 0.0
                closed_scan = instant_lidar or math.floor((lidar_time + 1e-9) / scan_period) > math.floor(
                    (previous + 1e-9) / scan_period
                )

            data = lidar.data
            detail = f"instant={instant_lidar} update_period={update_period} step={step} lidar_time={lidar_time}"

            if closed_scan:
                assert data.valid.torch.all(), f"{detail} returned an incomplete scan"
                assert torch.isfinite(data.points.torch).all(), f"{detail} returned a non-finite hit"
                held_scan = (
                    data.points.torch.clone(),
                    data.intensity.torch.clone(),
                    data.valid.torch.clone(),
                )
            elif held_scan is not None:
                points, intensity, valid = held_scan
                torch.testing.assert_close(data.points.torch, points, msg=f"{detail} changed a held scan")
                torch.testing.assert_close(data.intensity.torch, intensity, msg=f"{detail} changed a held scan")
                torch.testing.assert_close(data.valid.torch, valid, msg=f"{detail} changed a held scan")
            else:
                assert not data.valid.torch.any(), f"{detail} published a finished scan early"
