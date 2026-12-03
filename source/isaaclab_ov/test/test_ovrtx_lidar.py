# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Lidar pose composition, return-layout, and reset contracts."""

from __future__ import annotations

import gc
import math
import weakref
from importlib.metadata import version as package_version
from types import SimpleNamespace

import numpy as np
import packaging.version
import pytest
import torch
import warp as wp
from isaaclab_ov.renderers import OVRTXLidarCfg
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


def test_lidar_cfg_preserves_instant_scan_default():
    """Existing configurations continue to publish an instant scan unless accumulation is requested."""
    assert _lidar_cfg().instant_lidar is True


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


def test_lidar_world_pose_composes_a_rotated_parent():
    """A parent yaw moves the offset off the world X axis instead of adding it to the origin."""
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

    lidar._write_world_poses()

    torch.testing.assert_close(lidar._pos_w.torch, torch.tensor([[2.0, 4.0, 4.0]]))
    torch.testing.assert_close(lidar._quat_w.torch, parent_quat)


def test_cpu_mapped_spherical_cloud_preserves_returns():
    """Decode a CPU fallback map containing an oblique hit and a missed slot."""
    from isaaclab_ov.renderers.ovrtx_lidar import copy_tiled_point_cloud

    from isaaclab.sensors import LidarData

    class MappedCloud(dict):
        params = {"coordsType": np.array([1]), "tileStridePoints": np.array([2])}

    cloud = MappedCloud(
        Coordinates=np.array([[90.0, -30.0, 2.0], [10.0, 20.0, 3.0]], dtype=np.float32),
        Flags=np.array([0x40, 0], dtype=np.int32),
        Intensity=np.array([0.75, 1.0], dtype=np.float32),
    )
    data = LidarData(1, 2, "cpu")
    copy_tiled_point_cloud(cloud, data.points.torch, data.intensity.torch, data.valid.torch)
    torch.testing.assert_close(data.points.torch[0, 0], torch.tensor([0.0, math.sqrt(3.0), -1.0]))
    assert torch.isinf(data.points.torch[0, 1]).all()
    torch.testing.assert_close(data.valid.torch, torch.tensor([[True, False]]))
    torch.testing.assert_close(data.intensity.torch, torch.tensor([[0.75, 0.0]]))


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

    with sim_utils.build_simulation_context(sim_cfg=sim_utils.SimulationCfg(physics=OvPhysxCfg())) as sim:
        scene = instantiate(SceneCfg(num_envs=2, env_spacing=8.0))
        assert sim.stage.GetPrimAtPath("/World/envs/env_0/Lidar").GetAttribute("cameraSensorType").Get() == "lidar"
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
        end_times = data.scan_end_time.torch.clone()
        assert (end_times >= 0.0).all()
        lidar.reset(env_ids=[0])
        assert not lidar.data.valid.torch[0].any()
        assert not torch.isfinite(lidar.data.points.torch[0]).any()
        assert lidar.data.valid.torch[1].all()
        torch.testing.assert_close(lidar.data.points.torch[1], kept)
        assert lidar.data.scan_end_time.torch[0].item() == -1.0
        torch.testing.assert_close(lidar.data.scan_end_time.torch[1], end_times[1])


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

    # Every path submits through step_async; step submits through it too.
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
        previous_end_times = [-1.0, -1.0]
        for count, order in zip(advances, orders):
            for _ in range(count):
                sim.step()
                scene.update(dt)
            for sensor in order:
                sensor.data
            for index, lidar in enumerate(lidars):
                data = lidar.data
                assert data.valid.torch.all()
                end_times = data.scan_end_time.torch
                assert (end_times > previous_end_times[index]).all()
                torch.testing.assert_close(end_times[0], end_times[1])
                previous_end_times[index] = end_times[0].item()

        timed = [(delta, products) for delta, products in steps if delta > 0.0]
        expected_intervals = [count * dt for count in advances] if lazy else [dt] * sum(advances)
        assert [delta for delta, _ in timed] == pytest.approx(expected_intervals)
        assert sum(delta for delta, _ in steps) == pytest.approx(sum(advances) * dt)
        expected = {lidar._render_data.render_product_path for lidar in lidars}
        expected.update(camera._render_data.render_product_paths)
        assert all(products == expected for _, products in steps)

        if lazy:
            # Removing the scene's last reference must release the sensor and its render product.
            removed_data = lidars[0]._render_data
            removed_path = removed_data.render_product_path
            removed_ref = weakref.ref(lidars[0])
            renderer = lidars[0]._renderer
            survivor = lidars[1]
            scene.sensors.pop("lidar")
            del lidars, orders, order
            gc.collect()
            assert removed_ref() is None
            assert removed_data not in renderer.backend.lidars
            assert removed_data not in renderer._lidars

            # Scene removal can invalidate one render; the remaining camera and lidar must recover.
            for _ in range(4):
                sim.step()
                scene.update(dt)
                camera.data
                data = survivor.data
                assert removed_path not in steps[-1][1]
                assert survivor._render_data.render_product_path in steps[-1][1]
                if data.valid.torch.all() and (data.scan_end_time.torch > previous_end_times[1]).all():
                    break
            else:
                pytest.fail("The remaining lidar did not resume after removing the other sensor")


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
@pytest.mark.parametrize(
    "frame_rate",
    [
        (10.0, 1.0),
        pytest.param(
            (60.0, 1.0),
            marks=pytest.mark.skipif(
                packaging.version.Version(package_version("ovrtx")).major < 1,
                reason="A 60 Hz lidar scan ends 1 ns early and is not published.",
            ),
        ),
    ],
)
def test_lidar_capture(update_period, frame_rate, monkeypatch):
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
            instant_lidar=False,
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
        # Exercise the accumulated-scan clock on the existing 10 Hz, per-step capture case.
        check_scan_time = update_period == 0.0 and frame_rate == (10.0, 1.0)
        checked_reset = False
        held_after_reset = False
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
                closed_scan = math.floor((lidar_time + 1e-9) / scan_period) > math.floor(
                    (previous + 1e-9) / scan_period
                )

            data = lidar.data
            detail = f"update_period={update_period} step={step} lidar_time={lidar_time}"

            if closed_scan:
                assert data.valid.torch.all(), f"{detail} returned an incomplete scan"
                assert torch.isfinite(data.points.torch).all(), f"{detail} returned a non-finite hit"
                if check_scan_time:
                    # At 10 Hz the completed scan ends on a 0.1 s boundary of the renderer clock.
                    expected_end = math.floor((lidar_time + 1e-9) / scan_period) * scan_period
                    torch.testing.assert_close(
                        data.scan_end_time.torch,
                        torch.full_like(data.scan_end_time.torch, expected_end),
                        atol=1e-6,
                        rtol=0.0,
                    )
                    if not checked_reset:
                        kept_points = data.points.torch[1].clone()
                        kept_time = data.scan_end_time.torch[1].clone()
                        lidar.reset(env_ids=[0])
                        # Refresh without stepping: the cache must not restore the reset row.
                        lidar.update(0.0, force_recompute=True)
                        data = lidar.data
                        assert data.scan_end_time.torch[0].item() == -1.0
                        assert not data.valid.torch[0].any()
                        torch.testing.assert_close(data.points.torch[1], kept_points)
                        torch.testing.assert_close(data.scan_end_time.torch[1], kept_time)
                        checked_reset = True
                held_scan = (
                    data.points.torch.clone(),
                    data.intensity.torch.clone(),
                    data.valid.torch.clone(),
                    data.scan_end_time.torch.clone(),
                )
            elif held_scan is not None:
                points, intensity, valid, end_time = held_scan
                torch.testing.assert_close(data.points.torch, points, msg=f"{detail} changed a held scan")
                torch.testing.assert_close(data.intensity.torch, intensity, msg=f"{detail} changed a held scan")
                torch.testing.assert_close(data.valid.torch, valid, msg=f"{detail} changed a held scan")
                torch.testing.assert_close(data.scan_end_time.torch, end_time, msg=f"{detail} changed a held scan time")
                if check_scan_time and checked_reset:
                    held_after_reset = True
            else:
                assert not data.valid.torch.all(), f"{detail} published a finished scan early"
                assert (data.scan_end_time.torch == -1.0).all(), f"{detail} published a scan time early"

        if check_scan_time:
            assert checked_reset and held_after_reset

            # An unavailable CUDA mapping of a complete frame can recover from the real CPU mapping.
            from isaaclab_ov.renderers import ovrtx_renderer as renderer_module

            original_copy = lidar._renderer._copy_mapped_lidar_point_cloud
            cpu_copies = []

            def force_cpu(point_cloud, scan, device):
                if device is renderer_module.Device.CUDA:
                    raise RuntimeError("Failed to map output: injected CUDA failure")
                cpu_copies.append(1)
                return original_copy(point_cloud, scan, device)

            monkeypatch.setattr(lidar._renderer, "_copy_mapped_lidar_point_cloud", force_cpu)
            previous_time = lidar.data.scan_end_time.torch[0].item()
            for _ in range(math.ceil(scan_period / dt) + 3):
                sim.step()
                scene.update(dt)
                data = lidar.data
                if (data.scan_end_time.torch > previous_time).all() and data.valid.torch.all():
                    break
            else:
                pytest.fail("A completed scan was not recovered from the CPU mapping")
            assert cpu_copies
