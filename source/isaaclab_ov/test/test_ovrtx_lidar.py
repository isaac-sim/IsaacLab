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
from isaaclab_ov.renderers.ovrtx_lidar_sensor import OVRTXLidarPose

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


def test_lidar_world_pose_composes_a_rotated_parent():
    """A parent yaw moves the offset off the world X axis."""
    half = math.sqrt(0.5)
    parent_pos = torch.tensor([[2.0, 3.0, 4.0]])
    parent_quat = torch.tensor([[0.0, 0.0, half, half]])
    parent = SimpleNamespace(
        get_world_poses=lambda: (SimpleNamespace(torch=parent_pos), SimpleNamespace(torch=parent_quat))
    )
    pose = OVRTXLidarPose(
        parent=parent,
        local_pos=torch.tensor([[1.0, 0.0, 0.0]]),
        local_quat=torch.tensor([[0.0, 0.0, 0.0, 1.0]]),
        pos_w=ProxyArray(wp.empty(1, dtype=wp.vec3f, device="cpu")),
        quat_w=ProxyArray(wp.empty(1, dtype=wp.quatf, device="cpu")),
    )

    position, orientation = pose.world_poses()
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


@pytest.mark.kitless
@pytest.mark.parametrize(
    ("raw_version", "fire_time_ns", "instant_lidar", "tiled_subsampling", "frame", "groups"),
    [
        ("0.7.0", [0, 50_000_000], False, 1, "WORLD", 2),
        ("0.7.0", [0, 50_000_000], False, 1, "SENSOR", 2),
        ("0.7.0", [0, 35_000_000], False, 1, "WORLD", 1),
        ("0.7.0", [0, 50_000_000], True, 1, "WORLD", 1),
        ("0.7.0", [0, 50_000_000], False, 2, "WORLD", 1),
        ("0.8.0", [0, 50_000_000], False, 1, "WORLD", 1),
    ],
)
def test_spawn_lidar_fires_each_group_of_an_evenly_timed_sweep_at_its_time(
    monkeypatch, raw_version, fire_time_ns, instant_lidar, tiled_subsampling, frame, groups
):
    """OVRTX 0.7 writes one timed pattern per group of an evenly timed sweep. Other patterns keep one pattern."""
    from isaaclab_ov.renderers.ovrtx_lidar_sensor import spawn_lidar

    from pxr import Usd

    import isaaclab.sim as sim_utils

    cfg = _lidar_cfg(
        prim_path="/World/Lidar",
        scan_type="solidState",
        azimuth_deg=[3.0, -5.0],
        elevation_deg=[2.0, 1.0],
        fire_time_ns=fire_time_ns,
        channel_id=[17, 43],
        instant_lidar=instant_lidar,
        tiled_subsampling=tiled_subsampling,
        output_frame_of_reference=frame,
    )
    stage = Usd.Stage.CreateInMemory()
    with _mock_ovrtx_version(monkeypatch, raw_version), sim_utils.use_stage(stage):
        prim = spawn_lidar("/World/Lidar", cfg)
        prefix = "omni:sensor:lidar:generic:wpm" if uses_ovrtx_08() else "omni:sensor:LidarWpm"
    pattern = f"{prefix}:firingPattern"
    compensation = prim.GetAttribute(f"{prefix}:outputMotionCompensationState")
    if groups == 1:
        assert prim.GetAttribute(f"{prefix}:scanType").Get() == "solidState"
        assert list(prim.GetAttribute(f"{pattern}:p001:fireTimeNs").Get()) == fire_time_ns
        assert list(prim.GetAttribute(f"{pattern}:p001:channelId").Get()) == [17, 43]
        assert prim.GetCustomDataByKey("isaaclab:sweepGroupRows") is None
        assert not compensation.IsValid()
    else:
        assert prim.GetAttribute(f"{prefix}:scanType").Get() == "rotary"
        channels = [list(prim.GetAttribute(f"{pattern}:{name}:channelId").Get()) for name in ("p001", "p002")]
        assert channels == [[17], [43]]
        assert list(prim.GetAttribute(f"{pattern}:p002:fireTimeNs").Get()) == [0]
        assert tuple(prim.GetCustomDataByKey("isaaclab:sweepGroupRows")) == (1, 1)
        # A WORLD return is placed with the mount pose at its firing time.
        assert compensation.IsValid() == (frame == "WORLD")


def test_lidar_scan_copy_drops_guard_returns_and_keeps_other_environments():
    """Copy every return of the rays of each group, skip the guard returns, and leave unselected environments."""
    from isaaclab_ov.renderers.ovrtx_renderer import OVRTXLidarRenderData

    from isaaclab.sensors import LidarData

    # Two groups of two rays with two returns each. One guard ray follows each group.
    render_data = OVRTXLidarRenderData("Lidar", ["/a", "/b"], LidarData(2, 12, "cpu"), group_slots=(4, 6))
    native = torch.arange(24, dtype=torch.float32).reshape(2, 12)
    render_data.scan.intensity.torch.copy_(native)
    render_data.scan.points.torch.copy_(native[:, :, None].expand(-1, -1, 3))
    render_data.scan.valid.torch.fill_(True)
    data = LidarData(2, 8, "cpu")
    render_data.copy_scan(data, wp.array([False, True], dtype=wp.bool, device="cpu"))
    expected = native[1, [0, 1, 2, 3, 6, 7, 8, 9]]
    torch.testing.assert_close(data.intensity.torch[1], expected)
    torch.testing.assert_close(data.points.torch[1], expected[:, None].expand(-1, 3))
    assert data.valid.torch[1].all()
    assert not data.valid.torch[0].any()
    assert torch.isinf(data.points.torch[0]).all()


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

        # Force publication before the next sample is due. The other lidar already scanned the moved target.
        with patch.object(ovrtx.Renderer, "step_async", side_effect=AssertionError("unexpected render")) as submit:
            periodic.update(0.0, force_recompute=True)
            torch.testing.assert_close(periodic.data.points.torch, lidar.data.points.torch, atol=1e-3, rtol=0.0)
            submit.assert_not_called()


@pytest.mark.integration
@pytest.mark.rendering
@pytest.mark.ov
@pytest.mark.skipif(not wp.is_cuda_available(), reason="Tiled lidar capture requires CUDA.")
@pytest.mark.parametrize(
    "mode, lazy",
    [("sync", True), ("sync", False), ("async", True), ("ovstage", True), ("shared_ovstage", True)],
    ids=["sync-lazy", "sync-eager", "async-lazy", "ovstage-lazy", "shared_ovstage-lazy"],
)
def test_cameras_and_lidars_on_one_engine_advance_its_clock_by_physics_time(monkeypatch, mode, lazy):
    """Reads of two cameras and two lidars on one engine, in any order, step its clock once per physics step, after
    every lidar and every camera that tracks its parent wrote its pose. A camera read after another sensor's read
    takes the image of that sensor's step, with the motion of that step."""
    import ovrtx
    from isaaclab_ov.physics import OvPhysxCfg
    from isaaclab_ov.renderers.ovrtx_renderer import OVRTXRenderer

    import isaaclab.sim as sim_utils
    from isaaclab.assets import RigidObjectCfg
    from isaaclab.scene import InteractiveSceneCfg
    from isaaclab.sensors import CameraCfg
    from isaaclab.utils import configclass, instantiate, replace

    if requires_ovstage() and not mode.endswith("ovstage"):
        pytest.skip("OVRTX 1.0 renders only from an independent OVStage.")
    monkeypatch.setenv("ISAAC_LAB_OVRTX_USE_OVSTAGE", str(int(mode.endswith("ovstage"))))
    monkeypatch.setenv("ISAAC_LAB_SHARE_OVSTAGE", str(int(mode == "shared_ovstage")))
    steps = []
    native_step_async = ovrtx.Renderer.step_async

    # Every path submits through step_async.
    def record(self, render_products, delta_time, **kwargs):
        steps.append((delta_time, frozenset(render_products)))
        if delta_time > 0.0:
            # The tracking camera must have written its pose in this physics step. The lidars' parents, the
            # environments, do not move, so each lidar wrote its pose once, before its first scan.
            step = sim_utils.SimulationContext.instance().get_physics_step_count()
            assert all(lidar._render_data in posed for lidar in lidars), "a lidar scanned before its pose"
            assert all(posed.get(data) == step for data in tracking), "a camera rendered at an old pose"
        return native_step_async(self, render_products, delta_time, **kwargs)

    posed = {}
    native_update_lidar = OVRTXRenderer.update_lidar
    native_write_camera_pose = OVRTXRenderer._write_camera_pose

    def update_lidar(self, data, positions, orientations):
        assert data not in posed, "a lidar whose parent does not move wrote its pose again"
        posed[data] = self._sim.get_physics_step_count()
        native_update_lidar(self, data, positions, orientations)

    def write_camera_pose(self, data, positions, orientations):
        posed[data] = self._sim.get_physics_step_count()
        native_write_camera_pose(self, data, positions, orientations)

    monkeypatch.setattr(ovrtx.Renderer, "step_async", record)
    monkeypatch.setattr(OVRTXRenderer, "update_lidar", update_lidar)
    monkeypatch.setattr(OVRTXRenderer, "_write_camera_pose", write_camera_pose)
    lidars = tracking = ()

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
            renderer_cfg=replace(_lidar_cfg().renderer_cfg, async_rendering=mode == "async"),
        )
        other_lidar = replace(lidar, prim_path="{ENV_REGEX_NS}/OtherLidar")
        # The lidars' renderer settings, so the cameras render on their engine.
        camera = CameraCfg(
            prim_path="{ENV_REGEX_NS}/Camera",
            height=16,
            width=16,
            data_types=["rgb", "motion_vectors"],
            spawn=sim_utils.PinholeCameraCfg(clipping_range=(0.1, 20.0)),
            offset=CameraCfg.OffsetCfg(pos=(0.0, 0.0, 6.0), rot=(0.0, 0.0, 0.0, 1.0), convention="opengl"),
            update_latest_camera_pose=True,
            renderer_cfg=lidar.renderer_cfg,
        )
        # A camera that keeps its pose in its data between pose writes.
        other_camera = replace(camera, prim_path="{ENV_REGEX_NS}/OtherCamera", update_latest_camera_pose=False)

    with sim_utils.build_simulation_context(sim_cfg=sim_utils.SimulationCfg(physics=OvPhysxCfg())) as sim:
        scene = instantiate(SceneCfg(num_envs=2, env_spacing=8.0, lazy_sensor_update=lazy), sim)
        sim.register_interactive_scene(scene)
        sim.reset()
        cameras, lidars = (scene["camera"], scene["other_camera"]), (scene["lidar"], scene["other_lidar"])
        camera, other_camera = cameras
        backend = camera._renderer.backend
        assert all(sensor._renderer.backend is backend for sensor in (other_camera, *lidars))
        assert backend.cfg.use_ovstage == mode.endswith("ovstage")
        assert camera._renderer.cfg.async_rendering == (mode == "async")
        tracking = (camera._renderer._camera_render_data[camera._render_data],)
        initialization = len(steps)
        dt = sim.get_physics_dt()
        orders = [
            (camera, other_camera, *lidars),
            (lidars[1], other_camera, lidars[0], camera),
            (*lidars, camera, other_camera),
        ]
        advances = (1, 3, 1)
        for phase, (count, order) in enumerate(zip(advances, orders)):
            for _ in range(count):
                # The target moves in every physics step, so each image has motion.
                pose = scene["target"].data.root_link_pose_w.torch.clone()
                pose[:, 0] += 0.1
                scene["target"].write_root_pose_to_sim_index(root_pose=pose)
                sim.step()
                scene.update(dt)
            for sensor in order:
                sensor.data
            for lidar in lidars:
                assert lidar.data.valid.torch.all()
            # An asynchronous read returns the image of the previous read, so the first one may have no motion. The
            # target moves about 0.3 pixels per physics step, and a render with no elapsed time has about 1e-6.
            if phase:
                for sensor in cameras:
                    assert sensor.data.output["motion_vectors"].torch.abs().amax() > 0.01, sensor.cfg.prim_path

        # The first capture can flush the engine's transform initialization with a zero step. No later read renders
        # again at the same physics step.
        assert all(delta > 0.0 for delta, _ in steps[initialization + (steps[initialization][0] == 0.0) :])
        timed = [(delta, products) for delta, products in steps if delta > 0.0]
        expected_intervals = [count * dt for count in advances] if lazy else [dt] * sum(advances)
        assert [delta for delta, _ in timed] == pytest.approx(expected_intervals)
        assert sum(delta for delta, _ in steps) == pytest.approx(sum(advances) * dt)
        expected = {lidar._render_data.render_product_path for lidar in lidars}
        for sensor in cameras:
            expected.update(sensor._renderer._camera_render_data[sensor._render_data].render_product_paths)
        assert all(products == expected for _, products in steps)


@pytest.mark.integration
@pytest.mark.rendering
@pytest.mark.ov
@pytest.mark.skipif(not wp.is_cuda_available(), reason="Tiled lidar capture requires CUDA.")
def test_reset_environment_publishes_no_scan_or_motion_from_before_its_reset():
    """After environment 0 resets and its target drops, its camera image has no motion and its lidar publishes no sweep
    that started before the reset. Environment 1 keeps its motion and its scans."""
    import isaaclab_ov.renderers as ovrtx_renderers

    import isaaclab.sim as sim_utils
    from isaaclab.assets import RigidObjectCfg
    from isaaclab.scene import InteractiveSceneCfg
    from isaaclab.sensors import CameraCfg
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
        # A level rotary lidar 2.5 m above the top face of the target. The rotation turns the lidar's downward-looking
        # mount level. Its 36 rays point 60 degrees down, and at 10 Hz a sweep lasts six physics steps.
        sweep = _lidar_cfg(
            prim_path="{ENV_REGEX_NS}/Sweep",
            rot_pattern_firing_res_deg=10.0,
            elevation_deg=[-60.0],
            offset=OVRTXLidarCfg.OffsetCfg(pos=(0.0, 0.0, 3.0), rot=(0.5, -0.5, -0.5, 0.5)),
        )
        instant = replace(sweep, prim_path="{ENV_REGEX_NS}/Instant", instant_lidar=True)
        camera = CameraCfg(
            prim_path="{ENV_REGEX_NS}/Camera",
            height=16,
            width=16,
            data_types=["motion_vectors"],
            spawn=sim_utils.PinholeCameraCfg(clipping_range=(0.1, 20.0)),
            offset=CameraCfg.OffsetCfg(pos=(0.0, 0.0, 6.0), rot=(0.0, 0.0, 0.0, 1.0), convention="opengl"),
            renderer_cfg=ovrtx_renderers.OVRTXRendererCfg(),
        )

    if requires_ovstage():
        from isaaclab_newton.physics import NewtonCfg

        physics = NewtonCfg()
    else:
        from isaaclab_ov.physics import OvPhysxCfg

        physics = OvPhysxCfg()

    with sim_utils.build_simulation_context(sim_cfg=sim_utils.SimulationCfg(physics=physics)) as sim:
        scene = instantiate(SceneCfg(num_envs=2, env_spacing=8.0), sim)
        sim.register_interactive_scene(scene)
        sim.reset()
        target, camera, sweep, instant = scene["target"], scene["camera"], scene["sweep"], scene["instant"]

        def step():
            # The target moves back and forth along x, so every image has motion and the lidars see its top face.
            pose = target.data.root_link_pose_w.torch.clone()
            pose[:, 0] += 0.1 if sim.get_physics_step_count() % 2 else -0.1
            target.write_root_pose_to_sim_index(root_pose=pose)
            sim.step()
            scene.update(sim.get_physics_dt())
            return camera.data.output["motion_vectors"].torch, sweep.data, instant.data

        def assert_depth(data, env, depth):
            assert data.valid.torch[env].all()
            heights = data.points.torch[env, :, 2]
            torch.testing.assert_close(heights, torch.full_like(heights, -depth), atol=1e-3, rtol=0.0)

        # The camera reads step 15, in the middle of the third sweep. Then environment 0 resets, and its target drops.
        for _ in range(15):
            motion, *_ = step()
        before = motion.clone()
        scene.reset(env_ids=[0])
        pose = target.data.root_link_pose_w.torch[:1].clone()
        pose[:, 2] -= 0.5
        target.write_root_pose_to_sim_index(root_pose=pose, env_ids=torch.tensor([0], device=sim.device))
        motion = camera.data.output["motion_vectors"].torch
        assert not motion[0].any()
        torch.testing.assert_close(motion[1], before[1], atol=0.0, rtol=0.0)

        for count in range(1, 10):
            motion, swept, scanned = step()
            assert (motion.abs().amax(dim=(1, 2, 3)) > 0.01).all()
            # An instant scan fires every ray at the end of its step, so the first scan after the reset is clean.
            assert_depth(scanned, 0, 3.0)
            assert_depth(scanned, 1, 2.5)
            assert_depth(swept, 1, 2.5)
            # The first step after the reset ends at step 16, so the first clean sweep of environment 0 is the one from
            # step 18 to step 24.
            if count < 9:
                assert not swept.valid.torch[0].any()
        assert_depth(swept, 0, 3.0)


@pytest.mark.integration
@pytest.mark.rendering
@pytest.mark.ov
@pytest.mark.skipif(not wp.is_cuda_available(), reason="Tiled lidar capture requires CUDA.")
@pytest.mark.parametrize(
    ("columns", "moving_mount"), [(8, False), (48, False), (48, True)], ids=["guard_ticks", "even", "moving_mount"]
)
def test_solid_state_sweep_hits_moving_faces_at_its_firing_times(columns, moving_mount):
    """Each column of a sweep sees the moving face of its environment at the column's firing time, in two scans.

    Eight columns do not fall evenly into the six physics steps of a scan, so they fire with guard ticks.
    """
    import isaaclab.sim as sim_utils
    from isaaclab.assets import RigidObjectCfg
    from isaaclab.scene import InteractiveSceneCfg
    from isaaclab.utils import configclass, instantiate

    if requires_ovstage():
        from isaaclab_newton.physics import NewtonCfg as PhysicsCfg
    else:
        from isaaclab_ov.physics import OvPhysxCfg as PhysicsCfg

    fire_time_ns = [round(1e8 * column / columns) for column in range(columns) for _ in range(2)]
    azimuth_deg, elevation_deg = [4.0, -7.0] * columns, [-3.0, 5.0] * columns

    def cube(name, size, pos=(0.0, 0.0, 0.0)):
        return RigidObjectCfg(
            prim_path=f"{{ENV_REGEX_NS}}/{name}",
            spawn=sim_utils.CuboidCfg(
                size=size,
                rigid_props=sim_utils.UsdPhysicsRigidBodyCfg(),
                collision_props=sim_utils.UsdPhysicsCollisionCfg(),
                mass_props=sim_utils.MassCfg(mass=1.0),
            ),
            init_state=RigidObjectCfg.InitialStateCfg(pos=pos),
        )

    @configclass
    class SceneCfg(InteractiveSceneCfg):
        target = cube("Target", (4.0, 4.0, 0.4))
        mount = cube("Mount", (0.1, 0.1, 0.1), pos=(-1.0, 0.0, 1.0))
        lidar = _lidar_cfg(
            prim_path="{ENV_REGEX_NS}/Mount/Lidar" if moving_mount else "{ENV_REGEX_NS}/Lidar",
            scan_type="solidState",
            azimuth_deg=azimuth_deg,
            elevation_deg=elevation_deg,
            fire_time_ns=fire_time_ns,
            channel_id=list(range(2 * columns)),
            output_frame_of_reference="WORLD",
            offset=OVRTXLidarCfg.OffsetCfg(pos=(1.0, 0.0, 2.0) if moving_mount else (0.0, 0.0, 3.0)),
        )

    sim_cfg = sim_utils.SimulationCfg(dt=1 / 60, gravity=(0.0, 0.0, 0.0), physics=PhysicsCfg())
    with sim_utils.build_simulation_context(sim_cfg=sim_cfg) as sim:
        scene = instantiate(SceneCfg(num_envs=2, env_spacing=8.0), sim)
        sim.register_interactive_scene(scene)
        sim.reset()
        lidar, target = scene["lidar"], scene["target"]

        def step():
            sim.step(render=False)
            scene.update(sim_cfg.dt)
            return lidar.data

        for _ in range(12):
            step()
        velocity = torch.zeros((2, 6), device=sim.device)
        velocity[:, 2] = velocity.new_tensor([1.0, -0.75])
        target.write_root_velocity_to_sim_index(root_velocity=velocity)
        # The face height at a firing time does not depend on the mount, because the returns are in WORLD.
        scene["mount"].write_root_velocity_to_sim_index(root_velocity=-0.5 * velocity)
        firing_times = velocity.new_tensor(fire_time_ns) * 1e-9
        azimuth, elevation = velocity.new_tensor(azimuth_deg).deg2rad(), velocity.new_tensor(elevation_deg).deg2rad()
        for _ in range(2):
            face_z = target.data.root_link_pos_w.torch[:, 2:3].clone() + 0.2
            for _ in range(6):
                data = step()
            assert data.valid.torch.all()
            torch.testing.assert_close(
                data.points.torch[..., 2], face_z + velocity[:, 2:3] * firing_times, atol=2e-4, rtol=0
            )
            if not moving_mount:
                # Each ray keeps its direction. The default mount turns sensor x down, y to -x and z to y.
                height = 3.0 - data.points.torch[..., 2]
                offset = data.points.torch[..., :2] - scene.env_origins[:, None, :2]
                torch.testing.assert_close(offset[..., 0], -height * azimuth.tan(), atol=2e-4, rtol=0)
                torch.testing.assert_close(offset[..., 1], height * elevation.tan() / azimuth.cos(), atol=2e-4, rtol=0)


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
            sim.step()
            scene.update(sim.get_physics_dt())
            pose[1, 0] += displacement
            platform.write_root_pose_to_sim_index(root_pose=pose)
            sim.forward()
            # The camera takes the timed step after the parent has moved, as in a post-reset observation.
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
        # Per lidar: time of its last capture, time since it, whether that capture closed a scan, and the held scan.
        # A step that does not close a scan leaves the last complete scan in place.
        states = [[0.0, 0.0, False, None] for _ in lidars]
        # Half a second of sim time, reading the lidars every step like an observation term.
        for step in range(math.ceil(0.5 / dt)):
            sim.step()
            scene.update(dt)
            for lidar, state in zip(lidars, states):
                cfg = lidar.cfg
                numerator, denominator = cfg.frame_rate
                scan_period = denominator / numerator
                lidar_time, since_capture, closed_scan, held_scan = state
                since_capture += dt
                # Reset leaves the sensor unsampled, so the first positive step always captures.
                if lidar_time == 0.0 or since_capture >= cfg.update_period - 1e-6:
                    previous = lidar_time
                    # The engine clock follows physics, so a capture scans up to the current physics time.
                    lidar_time = (step + 1) * dt
                    since_capture = 0.0
                    closed_scan = cfg.instant_lidar or math.floor((lidar_time + 1e-9) / scan_period) > math.floor(
                        (previous + 1e-9) / scan_period
                    )

                data = lidar.data
                detail = (
                    f"{cfg.frame_rate} instant={cfg.instant_lidar} update_period={cfg.update_period} step={step}"
                    f" lidar_time={lidar_time}"
                )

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
                state[:] = lidar_time, since_capture, closed_scan, held_scan
            # The lidars share a mount, so their complete scans of the static scene hit the same points.
            if all(state[3] is not None for state in states):
                torch.testing.assert_close(states[1][3][0], states[0][3][0], atol=1e-3, rtol=0.0)
