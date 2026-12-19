# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for :class:`isaaclab_newton.sensors.TactileSensor`."""

from __future__ import annotations

import numpy as np
import pytest
import torch
import warp as wp
from isaaclab_newton.physics import HydroelasticSDFCfg, MJWarpSolverCfg, NewtonCfg, NewtonCollisionPipelineCfg
from isaaclab_newton.sensors import TactileSensor, TactileSensorCfg
from isaaclab_newton.sensors.tactile_sensor.tactile_sensor import (
    _copy_from_newton_kernel,
    _make_pool_deformation_map_kernel,
)
from isaaclab_newton.sim.schemas import NewtonCollisionCfg, NewtonSDFCollisionCfg
from newton.sensors import SensorTactile

import isaaclab.sim as sim_utils
from isaaclab.assets import RigidObjectCfg
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
from isaaclab.sim import build_simulation_context
from isaaclab.sim.schemas import UsdPhysicsCollisionCfg, UsdPhysicsRigidBodyCfg
from isaaclab.test.utils import DeviceScope, test_devices
from isaaclab.utils import configclass

PAD_SIZE = (0.04, 0.04, 0.02)
SIM_DT = 1.0 / 120.0

_COLLISION_PROPS = [
    UsdPhysicsCollisionCfg(collision_enabled=True),
    NewtonCollisionCfg(contact_margin=0.0, contact_gap=0.001),
]


def _hydro_mesh_props(kh: float) -> NewtonSDFCollisionCfg:
    return NewtonSDFCollisionCfg(
        sdf_max_resolution=32,
        sdf_narrow_band_inner=-0.005,
        sdf_narrow_band_outer=0.005,
        sdf_padding=0.005,
        hydroelastic_enabled=True,
        hydroelastic_stiffness=kh,
    )


def _make_pad_taxels(grid_res: int = 8, masked: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    xs = np.linspace(-0.015, 0.015, grid_res, dtype=np.float32)
    ys = np.linspace(-0.015, 0.015, grid_res, dtype=np.float32)
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    mask = np.ones((grid_res, grid_res), dtype=bool)
    if masked:
        # Leave the top-left 2x2 pooling block completely off-pad to verify valid_map=False handling.
        mask[:2, :2] = False
    points = np.stack(
        [gx[mask], gy[mask], np.full(int(mask.sum()), 0.5 * PAD_SIZE[2], dtype=np.float32)],
        axis=-1,
    )
    normals = np.tile(np.array([[0.0, 0.0, 1.0]], dtype=np.float32), (len(points), 1))
    return points, normals, mask


def _make_sim_cfg(
    device: str, *, use_cuda_graph: bool = False, use_mujoco_contacts: bool = False
) -> sim_utils.SimulationCfg:
    return sim_utils.SimulationCfg(
        dt=SIM_DT,
        device=device,
        physics=NewtonCfg(
            solver_cfg=MJWarpSolverCfg(use_mujoco_contacts=use_mujoco_contacts),
            collision_cfg=(
                None
                if use_mujoco_contacts
                else NewtonCollisionPipelineCfg(sdf_hydroelastic_config=HydroelasticSDFCfg())
            ),
            num_substeps=2,
            use_cuda_graph=use_cuda_graph,
        ),
    )


@configclass
class TactileTestSceneCfg(InteractiveSceneCfg):
    """Scene with a fixed compliant pad and optional rigid indenters."""

    pad: RigidObjectCfg = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Pad",
        spawn=sim_utils.MeshCuboidCfg(
            size=PAD_SIZE,
            rigid_props=UsdPhysicsRigidBodyCfg(kinematic_enabled=True),
            collision_props=_COLLISION_PROPS,
            mesh_collision_props=_hydro_mesh_props(kh=1.0e6),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, 0.05)),
    )
    indenter_a: RigidObjectCfg = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/IndenterA",
        spawn=sim_utils.MeshSphereCfg(
            radius=0.012,
            rigid_props=UsdPhysicsRigidBodyCfg(kinematic_enabled=True),
            collision_props=_COLLISION_PROPS,
            mesh_collision_props=_hydro_mesh_props(kh=1.0e9),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, 0.12)),
    )
    indenter_b: RigidObjectCfg | None = None
    tactile: TactileSensorCfg | None = None


def test_tactile_sensor_cfg_validation():
    """Verify TactileSensorCfg catches malformed shapes, regexes, and grid/pooling parameters."""
    pts, nrm, mask = _make_pad_taxels(grid_res=4)

    TactileSensorCfg(
        prim_path="{ENV_REGEX_NS}/Pad/.*",
        taxel_points=pts,
        taxel_normals=nrm,
        grid_shape=(4, 4),
        grid_mask=mask,
        pool_size=2,
    ).validate_config()

    with pytest.raises(ValueError, match="absolute path regexes"):
        TactileSensorCfg(
            prim_path="Pad/.*",
            taxel_points=pts,
            taxel_normals=nrm,
        ).validate_config()

    with pytest.raises(ValueError, match="taxel_normals must match"):
        TactileSensorCfg(
            prim_path="{ENV_REGEX_NS}/Pad/.*",
            taxel_points=pts,
            taxel_normals=nrm[:-1],
        ).validate_config()

    with pytest.raises(ValueError, match="both be set or both be None"):
        TactileSensorCfg(
            prim_path="{ENV_REGEX_NS}/Pad/.*",
            taxel_points=pts,
            taxel_normals=nrm,
            grid_shape=(4, 4),
        ).validate_config()

    with pytest.raises(ValueError, match="must divide grid_shape"):
        TactileSensorCfg(
            prim_path="{ENV_REGEX_NS}/Pad/.*",
            taxel_points=pts,
            taxel_normals=nrm,
            grid_shape=(4, 4),
            grid_mask=mask,
            pool_size=3,
        ).validate_config()

    for bad_pool in (2.0, True, 0):
        with pytest.raises(ValueError, match="positive integer"):
            TactileSensorCfg(
                prim_path="{ENV_REGEX_NS}/Pad/.*",
                taxel_points=pts,
                taxel_normals=nrm,
                pool_size=bad_pool,  # type: ignore[arg-type]
            ).validate_config()

    for bad_shape in ((4.0, 4), (True, 4)):
        with pytest.raises(ValueError, match="pair of positive integers"):
            TactileSensorCfg(
                prim_path="{ENV_REGEX_NS}/Pad/.*",
                taxel_points=pts,
                taxel_normals=nrm,
                grid_shape=bad_shape,  # type: ignore[arg-type]
                grid_mask=mask,
            ).validate_config()

    bad_mask = mask.copy()
    bad_mask[0, 0] = False
    with pytest.raises(ValueError, match="must equal taxel_count"):
        TactileSensorCfg(
            prim_path="{ENV_REGEX_NS}/Pad/.*",
            taxel_points=pts,
            taxel_normals=nrm,
            grid_shape=(4, 4),
            grid_mask=bad_mask,
        ).validate_config()


@pytest.mark.parametrize("device", test_devices(DeviceScope.CUDA))
@pytest.mark.parametrize("accept_geometric_miss", [True, False])
def test_tactile_sensor_pooling_and_status_filtering(device: str, accept_geometric_miss: bool):
    """Verify per-window 2D pooling, off-pad masking, and status-flag validity filtering."""
    status_enum = SensorTactile.Status
    invalid_flags = status_enum.NO_REFERENCE | status_enum.UNRESOLVED | status_enum.DEPTH_LIMIT
    if not accept_geometric_miss:
        invalid_flags |= status_enum.GEOMETRIC_MISS
    invalid_mask = int(invalid_flags)

    # 4x4 grid pooled 2x2 -> 2x2 output:
    # (0,0): all off-pad -> deformation_map=0.0, valid_map=False
    # (0,1): one HIT (0.004) + one NO_REFERENCE (0.099) -> 0.004, True
    # (1,0): one GEOMETRIC_MISS (0.006) + one DEPTH_LIMIT (0.088) -> depends on accept_geometric_miss
    # (1,1): two HITs (0.002, 0.007) + one UNRESOLVED (0.095) -> 0.007, True
    grid_mask = np.array(
        [
            [False, False, True, True],
            [False, False, False, False],
            [True, True, True, True],
            [False, False, True, False],
        ],
        dtype=bool,
    )
    taxel_count = int(grid_mask.sum())
    grid_to_taxel = np.full((4, 4), -1, dtype=np.int32)
    grid_to_taxel[grid_mask] = np.arange(taxel_count, dtype=np.int32)

    raw_deform = np.array([[0.004, 0.099, 0.006, 0.088, 0.002, 0.095, 0.007]], dtype=np.float32)
    raw_status = np.array(
        [
            [
                int(status_enum.HIT),
                int(status_enum.NO_REFERENCE),
                int(status_enum.GEOMETRIC_MISS),
                int(status_enum.DEPTH_LIMIT),
                int(status_enum.HIT),
                int(status_enum.UNRESOLVED),
                int(status_enum.HIT),
            ]
        ],
        dtype=np.int32,
    )

    env_mask = wp.ones(1, dtype=wp.bool, device=device)
    deform = wp.zeros((1, 1, taxel_count), dtype=wp.float32, device=device)
    status = wp.zeros((1, 1, taxel_count), dtype=wp.int32, device=device)
    valid = wp.zeros((1, 1, taxel_count), dtype=wp.bool, device=device)
    deform_map = wp.zeros((1, 1, 2, 2), dtype=wp.float32, device=device)
    valid_map = wp.zeros((1, 1, 2, 2), dtype=wp.bool, device=device)

    wp.launch(
        _copy_from_newton_kernel,
        dim=(1, 1, taxel_count),
        inputs=[
            env_mask,
            1,
            invalid_mask,
            wp.array(raw_deform, dtype=wp.float32, device=device),
            wp.array(raw_status, dtype=wp.int32, device=device),
        ],
        outputs=[deform, status, valid],
        device=device,
    )
    wp.launch(
        _make_pool_deformation_map_kernel(2),
        dim=(1, 1, 2, 2),
        inputs=[
            env_mask,
            wp.array(grid_to_taxel, dtype=wp.int32, device=device),
            deform,
            valid,
        ],
        outputs=[deform_map, valid_map],
        device=device,
    )

    expected_valid = np.array([True, False, accept_geometric_miss, False, True, False, True], dtype=bool)
    expected_map = np.array(
        [
            [0.0, 0.004],
            [0.006 if accept_geometric_miss else 0.0, 0.007],
        ],
        dtype=np.float32,
    )
    expected_valid_map = np.array(
        [
            [False, True],
            [accept_geometric_miss, True],
        ],
        dtype=bool,
    )

    np.testing.assert_array_equal(valid.numpy()[0, 0], expected_valid)
    np.testing.assert_allclose(deform_map.numpy()[0, 0], expected_map, atol=1e-7)
    np.testing.assert_array_equal(valid_map.numpy()[0, 0], expected_valid_map)


@pytest.mark.parametrize("device", test_devices(DeviceScope.CUDA))
def test_tactile_sensor_requires_newton_collision_pipeline(device: str):
    """TactileSensor fails clearly when the solver disables Newton's collision pipeline."""
    pts, nrm, _ = _make_pad_taxels(grid_res=4)
    sim_cfg = _make_sim_cfg(device, use_mujoco_contacts=True)

    with build_simulation_context(sim_cfg=sim_cfg) as sim:
        scene_cfg = TactileTestSceneCfg(
            num_envs=1,
            env_spacing=0.3,
            tactile=TactileSensorCfg(
                prim_path="{ENV_REGEX_NS}/Pad/.*",
                taxel_points=pts,
                taxel_normals=nrm,
            ),
        )
        _ = InteractiveScene(scene_cfg, sim)
        with pytest.raises(RuntimeError, match="collision pipeline"):
            sim.reset()


@pytest.mark.parametrize("device", test_devices(DeviceScope.CUDA))
def test_tactile_sensor_rejects_uneven_world_coverage(device: str):
    """Uneven per-environment shape matching fails before buffers are allocated."""
    pts = np.array([[0.0, 0.0, 0.011]], dtype=np.float32)
    nrm = np.array([[0.0, 0.0, 1.0]], dtype=np.float32)
    sim_cfg = _make_sim_cfg(device, use_cuda_graph=False)

    with build_simulation_context(sim_cfg=sim_cfg) as sim:
        scene_cfg = TactileTestSceneCfg(
            num_envs=2,
            env_spacing=0.3,
            tactile=TactileSensorCfg(
                prim_path="/World/envs/env_0/(Pad|IndenterA)/.*",
                taxel_points=pts,
                taxel_normals=nrm,
            ),
        )
        scene = InteractiveScene(scene_cfg, sim)
        with pytest.raises(RuntimeError, match="cover every environment equally"):
            sim.reset()

        sensor: TactileSensor = scene["tactile"]
        assert sensor._tactile_view is None


@pytest.mark.parametrize("device", test_devices(DeviceScope.CUDA))
@pytest.mark.parametrize("use_cuda_graph", [False, True], ids=["eager", "cuda_graph"])
def test_tactile_sensor_multi_env_contact_pooling_and_reset(device: str, use_cuda_graph: bool):
    """Verify world isolation, deformation accuracy, 2D max-pooling, partial reset, and forward() refresh."""
    pts, nrm, mask = _make_pad_taxels(grid_res=8, masked=True)
    sim_cfg = _make_sim_cfg(device, use_cuda_graph=use_cuda_graph)

    with build_simulation_context(sim_cfg=sim_cfg) as sim:
        scene_cfg = TactileTestSceneCfg(
            num_envs=2,
            env_spacing=0.3,
            tactile=TactileSensorCfg(
                prim_path="{ENV_REGEX_NS}/Pad/.*",
                filter_shape_prim_expr=["{ENV_REGEX_NS}/IndenterA/.*"],
                taxel_points=pts,
                taxel_normals=nrm,
                grid_shape=(8, 8),
                grid_mask=mask,
                pool_size=2,
            ),
        )
        scene = InteractiveScene(scene_cfg, sim)
        sim.reset()

        sensor: TactileSensor = scene["tactile"]
        indenter = scene["indenter_a"]

        assert sensor.num_sensors == 1
        assert sensor.num_taxels == len(pts)
        assert sensor.sensor_names == ["mesh"]
        assert sensor.counterpart_names == ["mesh"]
        assert sensor.find_sensors("mesh") == ([0], ["mesh"])
        names_copy = sensor.sensor_names
        names_copy.append("mutated")
        assert sensor.find_sensors(".*") == ([0], ["mesh"])

        # Initially separated in both environments -> zero deformation, no HIT status.
        sim.step()
        scene.update(SIM_DT)
        data = sensor.data
        assert tuple(data.deformation.shape) == (2, 1, len(pts))
        assert tuple(data.status.shape) == (2, 1, len(pts))
        assert tuple(data.valid.shape) == (2, 1, len(pts))
        assert tuple(data.deformation_map.shape) == (2, 1, 4, 4)
        assert tuple(data.valid_map.shape) == (2, 1, 4, 4)
        assert torch.all(data.deformation.torch == 0.0)
        assert torch.all(data.valid.torch)
        # Off-pad top-left 2x2 block has valid_map == False; all other pooled pixels are True.
        assert not bool(data.valid_map.torch[0, 0, 0, 0].item())
        assert bool(data.valid_map.torch[0, 0, 2, 2].item())

        # Press indenter into pad ONLY in env 0 (~3 mm penetration: pad top at z=0.06, sphere r=0.012 -> z=0.069).
        pose = indenter.data.default_root_pose.torch.clone()
        pose[:, :3] += scene.env_origins
        pose[0, 2] = 0.069  # 3 mm into pad top at z=0.060
        pose[1, 2] = 0.120  # clear in env 1
        indenter.write_root_pose_to_sim_index(root_pose=pose)

        sim.step()
        scene.update(SIM_DT)

        deform = sensor.data.deformation.torch
        status = sensor.data.status.torch
        valid = sensor.data.valid.torch
        deform_map = sensor.data.deformation_map.torch

        # Env 0 shows positive deformation near 3 mm with HIT status; env 1 remains untouched.
        env0_peak = float(deform[0, 0].max().item())
        assert 1.5e-3 < env0_peak < 4.5e-3
        assert bool(((status[0, 0] & int(SensorTactile.Status.HIT)) != 0).any().item())
        assert torch.all(valid[0, 0])
        assert torch.all(deform[1, 0] == 0.0)
        assert torch.all(status[1, 0] == 0)

        # Verify every individual 2x2 pooling window against an independent reference computation.
        full_grid = np.zeros((8, 8), dtype=np.float32)
        full_grid[mask] = deform[0, 0].cpu().numpy()
        expected_map = full_grid.reshape(4, 2, 4, 2).max(axis=(1, 3))
        np.testing.assert_allclose(deform_map[0, 0].cpu().numpy(), expected_map, atol=1e-7)
        assert float(deform_map[0, 0, 0, 0].item()) == 0.0
        assert torch.all(deform_map[1, 0] == 0.0)

        # Indent both environments via kinematic sim.forward() (no sim.step), then reset only env 0
        # and confirm env 0 clears while env 1 retains its readings.
        pose[0, 2] = 0.069
        pose[1, 2] = 0.069
        indenter.write_root_pose_to_sim_index(root_pose=pose)
        sim.forward()
        sensor.update(SIM_DT, force_recompute=True)
        assert float(sensor.data.deformation.torch[0, 0].max().item()) > 1.5e-3
        assert float(sensor.data.deformation.torch[1, 0].max().item()) > 1.5e-3

        sensor.reset(env_ids=[0])
        assert torch.all(sensor.data.deformation.torch[0] == 0.0)
        assert float(sensor.data.deformation.torch[1, 0].max().item()) > 1.5e-3
        assert float(sensor.data.deformation_map.torch[0].max().item()) == 0.0
        assert float(sensor.data.deformation_map.torch[1, 0].max().item()) > 1.5e-3
        assert not bool(sensor.data.valid_map.torch[0, 0, 0, 0].item())


@pytest.mark.parametrize("device", test_devices(DeviceScope.CUDA))
def test_tactile_sensor_counterpart_filtering(device: str):
    """Verify filter_shape_prim_expr restricts tactile readings to matching counterparts only."""
    pts, nrm, _ = _make_pad_taxels(grid_res=6)
    sim_cfg = _make_sim_cfg(device, use_cuda_graph=False)

    with build_simulation_context(sim_cfg=sim_cfg) as sim:
        scene_cfg = TactileTestSceneCfg(
            num_envs=1,
            env_spacing=0.3,
            indenter_b=RigidObjectCfg(
                prim_path="{ENV_REGEX_NS}/IndenterB",
                spawn=sim_utils.MeshSphereCfg(
                    radius=0.012,
                    rigid_props=UsdPhysicsRigidBodyCfg(kinematic_enabled=True),
                    collision_props=_COLLISION_PROPS,
                    mesh_collision_props=_hydro_mesh_props(kh=1.0e9),
                ),
                init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, 0.069)),
            ),
            tactile=TactileSensorCfg(
                prim_path="{ENV_REGEX_NS}/Pad/.*",
                filter_shape_prim_expr=["{ENV_REGEX_NS}/IndenterA/.*"],
                taxel_points=pts,
                taxel_normals=nrm,
            ),
        )
        scene = InteractiveScene(scene_cfg, sim)
        sim.reset()

        # IndenterB is penetrating the pad, while IndenterA is high above -> filtered sensor must read zero.
        sim.step()
        scene.update(SIM_DT)
        sensor: TactileSensor = scene["tactile"]
        assert torch.all(sensor.data.deformation.torch == 0.0)

        # Now press IndenterA into the pad -> filtered sensor detects IndenterA.
        indenter_a = scene["indenter_a"]
        pose = indenter_a.data.default_root_pose.torch.clone()
        pose[:, :3] += scene.env_origins
        pose[0, 2] = 0.069
        indenter_a.write_root_pose_to_sim_index(root_pose=pose)

        sim.step()
        scene.update(SIM_DT)
        assert float(sensor.data.deformation.torch[0, 0].max().item()) > 1.5e-3


def test_colorize_deformation_map():
    """Verify heatmap colorization, off-pad masking, NaN handling, and validation."""
    from isaaclab_newton.sensors import colorize_deformation_map

    deform = np.array([[0.0, 0.00075], [0.0015, np.nan]], dtype=np.float32)
    valid = np.array([[True, True], [True, False]], dtype=bool)
    img = colorize_deformation_map(deform, valid, full_scale_m=0.0015, off_pad_rgb=(0.2, 0.4, 0.6))

    assert img.shape == (2, 2, 3)
    assert img.dtype == np.uint8
    # Off-pad pixel receives exact off_pad_rgb even when deformation is NaN.
    np.testing.assert_array_equal(img[1, 1], np.array([51, 102, 153], dtype=np.uint8))
    # Peak deformation is brighter than zero deformation.
    assert int(img[1, 0].sum()) > int(img[0, 1].sum()) > int(img[0, 0].sum())

    for invalid_scale in (0.0, -0.001, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="full_scale_m"):
            colorize_deformation_map(deform, valid, full_scale_m=invalid_scale)
    with pytest.raises(ValueError, match="matching 2D arrays"):
        colorize_deformation_map(deform, valid[:1, :])


def test_load_taxel_layout(tmp_path):
    """Verify ``load_taxel_layout`` loads prefixed taxel arrays and validates keys and shapes."""
    from isaaclab_newton.sensors import load_taxel_layout

    pts, nrm, mask = _make_pad_taxels(grid_res=4, masked=True)
    archive = tmp_path / "taxel_layouts.npz"
    np.savez(archive, finger_points=pts, finger_normals=nrm, finger_mask=mask)

    layout = load_taxel_layout(archive, prefix="finger")
    assert layout.grid_shape == (4, 4)
    np.testing.assert_allclose(layout.points, pts)
    np.testing.assert_allclose(layout.normals, nrm)
    np.testing.assert_array_equal(layout.mask, mask)

    with pytest.raises(KeyError, match="missing keys"):
        load_taxel_layout(archive, prefix="thumb")

    bad_archive = tmp_path / "bad_taxel_layouts.npz"
    np.savez(bad_archive, finger_points=pts[:-1], finger_normals=nrm[:-1], finger_mask=mask)
    with pytest.raises(ValueError, match="True count"):
        load_taxel_layout(bad_archive, prefix="finger")


def test_pooled_pad_cell_geometry_and_patch_features():
    """Verify pooled cell center/area computation and 7-D tactile patch feature reduction."""
    from isaaclab_newton.sensors import TaxelLayout, compute_patch_features, pooled_pad_cell_geometry

    pts, nrm, mask = _make_pad_taxels(grid_res=4, masked=False)
    layout = TaxelLayout(points=pts, normals=nrm, mask=mask)
    centers, area = pooled_pad_cell_geometry(layout, pool_size=2)
    assert centers.shape == (4, 3) and centers.dtype == np.float32
    assert area > 0.0

    with pytest.raises(ValueError, match="evenly divide"):
        pooled_pad_cell_geometry(layout, pool_size=3)

    pts_t = torch.from_numpy(centers)
    feats_zero = compute_patch_features(
        torch.zeros((2, 2, 2)), pts_t, cell_area_m2=area, full_scale_m=0.0015, pad_stiffness_pa_m=1.0e8
    )
    assert feats_zero.shape == (2, 7) and torch.all(feats_zero == 0.0)

    active = torch.zeros((2, 2, 2))
    active[0, 0, 0] = 0.5
    feats = compute_patch_features(active, pts_t, cell_area_m2=area, full_scale_m=0.0015, pad_stiffness_pa_m=1.0e8)
    assert torch.isfinite(feats).all() and float(feats[0, 0]) > 0.0
    assert float(feats[0, 4]) == pytest.approx(0.25) and float(feats[0, 5]) == pytest.approx(0.5)
    assert torch.all(feats[1] == 0.0)

    # Non-finite and negative entries are sanitized without corrupting patch summaries.
    dirty = torch.tensor([[[float("nan"), -0.5], [0.5, float("-inf")]]])
    dirty_feats = compute_patch_features(dirty, pts_t, cell_area_m2=area, full_scale_m=0.0015, pad_stiffness_pa_m=1.0e8)
    assert torch.isfinite(dirty_feats).all()
    assert float(dirty_feats[0, 4]) == pytest.approx(0.25) and float(dirty_feats[0, 5]) == pytest.approx(0.5)

    for bad_scale in (0.0, -0.001, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="full_scale_m"):
            compute_patch_features(active, pts_t, cell_area_m2=area, full_scale_m=bad_scale, pad_stiffness_pa_m=1.0e8)
    with pytest.raises(ValueError, match="cell_area_m2"):
        compute_patch_features(active, pts_t, cell_area_m2=-1.0, full_scale_m=0.0015, pad_stiffness_pa_m=1.0e8)
    with pytest.raises(ValueError, match="pad_stiffness_pa_m"):
        compute_patch_features(active, pts_t, cell_area_m2=area, full_scale_m=0.0015, pad_stiffness_pa_m=-1.0)
    with pytest.raises(ValueError, match="shape \\(N, H, W\\)"):
        compute_patch_features(active[0], pts_t, cell_area_m2=area, full_scale_m=0.0015, pad_stiffness_pa_m=1.0e8)
    with pytest.raises(ValueError, match="points_local"):
        compute_patch_features(active, pts_t[:-1], cell_area_m2=area, full_scale_m=0.0015, pad_stiffness_pa_m=1.0e8)
