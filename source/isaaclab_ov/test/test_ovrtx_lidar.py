# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Lidar pose composition, return-layout, and reset contracts."""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import warp as wp
from isaaclab_ov.renderers import OVRTXLidarCfg
from isaaclab_ov.renderers.ovrtx_lidar_sensor import OVRTXLidar, _frame_rate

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


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("rot_pattern_firing_res_deg", 0.0),
        ("frame_rate", 0.0),
        ("frame_rate", -1.0),
        ("frame_rate", math.inf),
    ],
)
def test_lidar_cfg_rejects_an_invalid_rate(field, value):
    """A zero azimuth step cannot divide the azimuth window, and a frame rate must be finite and positive."""
    with pytest.raises(ValueError, match=field):
        _lidar_cfg(**{field: value})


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


@pytest.mark.parametrize(
    ("frame_rate", "instant_lidar", "capture_interval", "expected"),
    [
        (None, False, 0.15, (1e9, 150000000)),
        (None, False, 1 / 60, (1e9, 16666667)),
        (10.0, False, 0.1, (1e9, 100000000)),
        (10.0, False, 0.3, (1e9, 100000000)),
        (120.0, False, 1 / 60, (1e9, 8333333)),
        (10.0, False, 0.05, (1e9, 100000000)),
        (10.0, False, 1 / 120, (1e9, 99999996)),
        (10.0, True, 0.15, (1e9, 100000000)),
        (10.0, False, 0.15, (1e9, 100000000)),
        (10.0, False, 0.04, (1e9, 100000000)),
    ],
)
def test_lidar_frame_rate_is_whole_nanoseconds(frame_rate, instant_lidar, capture_interval, expected):
    """A scan aligned with physics uses the same native time unit; other rates round to nanoseconds."""
    cfg = _lidar_cfg(frame_rate=frame_rate, instant_lidar=instant_lidar)
    assert tuple(_frame_rate(cfg, capture_interval, capture_interval)) == expected


def test_lidar_publishes_the_newest_complete_scan():
    """A capture publishes its newest one-scan frame, never a scan in progress, and none when no scan ended."""
    from isaaclab_ov.renderers.ovrtx_renderer import OVRTXLidarRenderData

    def frame(start, end):
        return SimpleNamespace(start_time=start, end_time=end)

    scanned = OVRTXLidarRenderData("Lidar", ["/Lidar"], scan_ns=100_000_000)
    older, newer, partial = frame(0.1, 0.2), frame(0.2, 0.3), frame(0.3, 0.35)
    assert scanned.newest_scan([older, newer]) is newer
    assert scanned.newest_scan([older, partial]) is older
    assert scanned.newest_scan([frame(0.21, 0.28)]) is None
    instant = OVRTXLidarRenderData("Lidar", ["/Lidar"])
    assert instant.newest_scan([older, partial]) is partial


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
        lidar = _lidar_cfg(
            prim_path="{ENV_REGEX_NS}/Lidar",
            scan_type="solidState",
            azimuth_deg=[-8.0, 12.0],
            elevation_deg=[-5.0, 10.0],
            fire_time_ns=[0, 0],
            channel_id=[0, 1],
            offset=OVRTXLidarCfg.OffsetCfg(pos=(0.2, 0.1, 3.0), rot=(0.0, 0.0, 0.5, math.sqrt(0.75))),
        )

        spherical = replace(lidar, prim_path="{ENV_REGEX_NS}/Spherical", elements_coords_type="SPHERICAL")
        world = replace(lidar, prim_path="{ENV_REGEX_NS}/WorldLidar", output_frame_of_reference="WORLD")
        world_spherical = replace(world, prim_path="{ENV_REGEX_NS}/WorldSpherical", elements_coords_type="SPHERICAL")
        non_instant = replace(lidar, prim_path="{ENV_REGEX_NS}/NonInstant", instant_lidar=False)

    with sim_utils.build_simulation_context(sim_cfg=sim_utils.SimulationCfg(physics=OvPhysxCfg())) as sim:
        scene = instantiate(SceneCfg(num_envs=2, env_spacing=8.0))
        sim.register_interactive_scene(scene)
        sim.reset()
        sim.step()
        scene.update(sim.get_physics_dt())
        lidar = scene["lidar"]
        data = lidar.data
        points, valid = data.points.torch, data.valid.torch
        assert points.shape == (2, 2, 3)
        assert valid.all()
        assert torch.isfinite(points).all()
        torch.testing.assert_close(points[0], points[1], atol=1e-3, rtol=0.0)

        for native, converted in (
            (lidar, scene["spherical"]),
            (scene["world"], scene["world_spherical"]),
            (lidar, scene["non_instant"]),
        ):
            expected, actual = native.data, converted.data
            assert expected.valid.torch.all()
            torch.testing.assert_close(actual.valid.torch, expected.valid.torch)
            torch.testing.assert_close(actual.points.torch, expected.points.torch, atol=1e-4, rtol=1e-5)

        kept = points[1].clone()
        lidar.reset(env_ids=[0])
        assert not lidar.data.valid.torch[0].any()
        assert not torch.isfinite(lidar.data.points.torch[0]).any()
        assert lidar.data.valid.torch[1].all()
        torch.testing.assert_close(lidar.data.points.torch[1], kept)


@pytest.mark.integration
@pytest.mark.rendering
@pytest.mark.ov
@pytest.mark.skipif(not wp.is_cuda_available(), reason="Tiled lidar capture requires CUDA.")
def test_scanned_lidar_publishes_when_its_scan_ends():
    """A scan of three physics steps returns misses until its first scan ends, then complete scans."""
    from isaaclab_ov.physics import OvPhysxCfg

    import isaaclab.sim as sim_utils
    from isaaclab.assets import RigidObjectCfg
    from isaaclab.scene import InteractiveSceneCfg
    from isaaclab.utils import configclass, instantiate

    with sim_utils.build_simulation_context(sim_cfg=sim_utils.SimulationCfg(physics=OvPhysxCfg())) as sim:
        dt = sim.get_physics_dt()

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
                instant_lidar=False,
                frame_rate=1.0 / (3 * dt),
                offset=OVRTXLidarCfg.OffsetCfg(pos=(0.2, 0.1, 3.0), rot=(0.0, 0.0, 0.5, math.sqrt(0.75))),
            )

        scene = instantiate(SceneCfg(num_envs=2, env_spacing=8.0))
        sim.register_interactive_scene(scene)
        sim.reset()
        valid = []
        for _ in range(6):
            sim.step()
            scene.update(dt)
            valid.append(bool(scene["lidar"].data.valid.torch.all()))
        # Each physics step captures. The first scan ends on the third capture and stays until the next one ends.
        assert valid == [False, False, True, True, True, True]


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
        mount = OVRTXLidarCfg.OffsetCfg(
            pos=(0.3, 0.0, 3.0), rot=(0.0, math.sin(math.pi / 12), 0.0, math.cos(math.pi / 12))
        )
        spawn_lidar(
            str(platform.GetPath()) + "/Lidar",
            _lidar_cfg(scan_type="solidState", offset=mount, output_frame_of_reference="WORLD"),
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
        # A beam tilted 30 degrees from vertical intersects the top face 2.5 m below its mount.
        local_hit = pose.new_tensor([0.3 - 2.5 * math.tan(math.pi / 6), 0.0, 0.5])
        for displacement in (0.0, 0.4):
            pose[1, 0] += displacement
            platform.write_root_pose_to_sim_index(root_pose=pose)
            sim.step()
            scene.update(sim.get_physics_dt())
            data = scene["lidar"].data
            assert data.valid.torch.all()
            torch.testing.assert_close(data.points.torch[:, 0], pose[:, :3] + local_hit, atol=1e-3, rtol=0.0)


@pytest.mark.integration
@pytest.mark.rendering
@pytest.mark.ov
@pytest.mark.skipif(not wp.is_cuda_available(), reason="Shared sensor capture requires CUDA.")
@pytest.mark.parametrize("mode", ["legacy", "async", "ovstage"])
def test_camera_and_multirate_lidars_share_simulation_time(monkeypatch, mode):
    """20 Hz and 50 Hz scans finish on time with either read order and camera steps between reads."""
    from isaaclab_ov.physics import OvPhysxCfg
    from isaaclab_ov.renderers import OVRTXRendererCfg

    import isaaclab.sim as sim_utils
    from isaaclab.assets import RigidObjectCfg
    from isaaclab.scene import InteractiveSceneCfg
    from isaaclab.sensors import CameraCfg
    from isaaclab.utils import configclass, instantiate, replace

    shared = mode == "ovstage"
    monkeypatch.setenv("ISAAC_LAB_OVRTX_USE_OVSTAGE", str(int(shared)))
    monkeypatch.setenv("ISAAC_LAB_SHARE_OVSTAGE", str(int(shared)))
    renderer_cfg = OVRTXRendererCfg(motion_bvh="auto", async_rendering=mode == "async")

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
        slow = _lidar_cfg(
            prim_path="{ENV_REGEX_NS}/Target/Slow",
            renderer_cfg=renderer_cfg,
            update_period=0.05,
            scan_type="solidState",
            instant_lidar=False,
            fire_time_ns=[49_999_999],
            offset=OVRTXLidarCfg.OffsetCfg(pos=(0.0, 0.0, 3.0)),
            output_frame_of_reference="SENSOR",
        )
        fast = replace(slow, prim_path="{ENV_REGEX_NS}/Target/Fast", update_period=0.02, fire_time_ns=[19_999_999])
        # In shared OVStage, different renderer settings still use one native engine.
        camera = CameraCfg(
            prim_path="{ENV_REGEX_NS}/Camera",
            renderer_cfg=replace(renderer_cfg, enable_shadows=True) if shared else renderer_cfg,
            height=8,
            width=16,
            data_types=["rgb"],
            spawn=sim_utils.PinholeCameraCfg(),
            offset=CameraCfg.OffsetCfg(pos=(0.0, 0.0, 5.0), convention="opengl"),
        )

    with sim_utils.build_simulation_context(sim_cfg=sim_utils.SimulationCfg(dt=0.005, physics=OvPhysxCfg())) as sim:
        scene = instantiate(SceneCfg(num_envs=2, env_spacing=8.0))
        sim.register_interactive_scene(scene)
        sim.reset()
        slow, fast, camera = scene["slow"], scene["fast"], scene["camera"]
        assert slow._renderer.backend is fast._renderer.backend is camera._renderer.backend
        target = scene["target"]
        pose = target.data.root_link_pose_w.torch.clone()
        scans = {slow._render_data: [], fast._render_data: []}
        renderer = slow._renderer
        publish = renderer._publish_lidar_output

        def record_scan(data, products, output):
            frames = products[data.render_product_path].frames
            complete = data.newest_scan(frames)
            if complete is not None:
                scans[data].append(round(complete.end_time * 1000))
            return publish(data, products, output)

        monkeypatch.setattr(renderer, "_publish_lidar_output", record_scan)
        counts = {"slow": 0, "fast": 0}
        for step in range(1, 41):
            # Move both the target and lidar parents. A camera-triggered scan must refresh lidar poses too.
            pose[:, 2] = step * 0.01
            target.write_root_pose_to_sim_index(root_pose=pose)
            sim.step()
            scene.update(0.005)
            # Alternate the read order at the shared deadlines (100 and 200 ms).
            if step <= 20:
                published = slow._data.points.torch.clone()
                assert camera.data.output["rgb"].shape == (2, 8, 16, 3)
                torch.testing.assert_close(slow._data.points.torch, published)
            order = (("slow", 10), ("fast", 4)) if step <= 20 else (("fast", 4), ("slow", 10))
            for name, period in order:
                if step % period:
                    continue
                data = scene[name].data
                assert data.valid.torch.all(), (mode, name, step)
                # The sensor and target move together. Allow one physics step's motion (1 cm) for
                # native interpolation; a stale mount accumulates a larger range error before the read.
                torch.testing.assert_close(
                    torch.linalg.vector_norm(data.points.torch[:, 0], dim=-1),
                    torch.full_like(pose[:, 2], 2.5),
                    atol=0.011,
                    rtol=0,
                    msg=f"{mode}: {name} at step {step}",
                )
                counts[name] += 1
            if step > 20:
                assert camera.data.output["rgb"].shape == (2, 8, 16, 3)

        assert counts == {"slow": 4, "fast": 10}
        assert scans[slow._render_data] == [50, 100, 150, 200]
        assert scans[fast._render_data] == list(range(20, 201, 20))
        native = renderer.backend.renderer
        products = renderer.backend.render_products | {data.render_product_path for data in renderer.backend.lidars}
        kwargs = {"ordinal": renderer.scene.commit()} if shared else {}
        result = native.step(products, 0.0, **kwargs)
        assert result.simulation_end_time == pytest.approx(0.2, abs=1e-9)

        # Leave a completed scan pending on the async path, then reset just one tile. A forced
        # same-step publication must not restore that tile from the cache or advance the clock.
        for _ in range(4):
            sim.step()
            scene.update(0.005)
            camera.data
        mask = wp.array([True, False], dtype=wp.bool, device=sim.device)
        fast.reset(env_mask=mask)
        fast.update(0.0, force_recompute=True)
        assert not fast.data.valid.torch[0].any()
        assert torch.isinf(fast.data.points.torch[0]).all()
        assert fast.data.valid.torch[1].all()
        kwargs = {"ordinal": renderer.scene.commit()} if shared else {}
        result = native.step(products, 0.0, **kwargs)
        assert result.simulation_end_time == pytest.approx(0.22, abs=1e-9)
