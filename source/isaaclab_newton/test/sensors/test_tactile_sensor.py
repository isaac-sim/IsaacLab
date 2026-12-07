# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for :class:`isaaclab_newton.sensors.TactileSensor`."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg, NewtonCollisionPipelineCfg
from isaaclab_newton.sensors import TactileSensor, TactileSensorCfg
from isaaclab_newton.sim.schemas import NewtonCollisionCfg, NewtonSDFCollisionCfg
from newton.sensors import SensorTactile

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg, RigidObjectCfg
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
        # Leave the top-left 2x2 pooling block completely off-skin to verify valid_map=False handling.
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
            collision_cfg=None if use_mujoco_contacts else NewtonCollisionPipelineCfg(),
            num_substeps=2,
            use_cuda_graph=use_cuda_graph,
        ),
    )


@configclass
class TactileTestSceneCfg(InteractiveSceneCfg):
    """Scene with a fixed compliant pad and two rigid indenters."""

    ground: AssetBaseCfg = AssetBaseCfg(prim_path="/World/defaultGroundPlane", spawn=sim_utils.GroundPlaneCfg())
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

    # Valid config passes.
    TactileSensorCfg(
        prim_path="{ENV_REGEX_NS}/Pad/.*",
        taxel_points=pts,
        taxel_normals=nrm,
        grid_shape=(4, 4),
        grid_mask=mask,
        pool_size=2,
    ).validate_config()

    # Relative regex rejected.
    with pytest.raises(ValueError, match="absolute path regexes"):
        TactileSensorCfg(
            prim_path="{ENV_REGEX_NS}/Pad/.*",
            sensor_shape_prim_expr=["Pad/.*"],
            taxel_points=pts,
            taxel_normals=nrm,
        ).validate_config()

    # Mismatched normal shape rejected.
    with pytest.raises(ValueError, match="taxel_normals must match"):
        TactileSensorCfg(
            prim_path="{ENV_REGEX_NS}/Pad/.*",
            taxel_points=pts,
            taxel_normals=nrm[:-1],
        ).validate_config()

    # Partial grid config rejected.
    with pytest.raises(ValueError, match="both be set or both be None"):
        TactileSensorCfg(
            prim_path="{ENV_REGEX_NS}/Pad/.*",
            taxel_points=pts,
            taxel_normals=nrm,
            grid_shape=(4, 4),
        ).validate_config()

    # Non-divisible pool_size rejected.
    with pytest.raises(ValueError, match="must divide grid_shape"):
        TactileSensorCfg(
            prim_path="{ENV_REGEX_NS}/Pad/.*",
            taxel_points=pts,
            taxel_normals=nrm,
            grid_shape=(4, 4),
            grid_mask=mask,
            pool_size=3,
        ).validate_config()

    # Active mask count mismatch rejected.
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
        _ = InteractiveScene(scene_cfg)
        with pytest.raises(RuntimeError, match="collision pipeline"):
            sim.reset()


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
        scene = InteractiveScene(scene_cfg)
        sim.reset()

        sensor: TactileSensor = scene["tactile"]
        indenter = scene["indenter_a"]

        assert sensor.num_sensors == 1
        assert sensor.num_taxels == len(pts)
        assert len(sensor.sensor_names) == 1
        assert len(sensor.counterpart_names) == 1
        indices, names = sensor.find_sensors(".*")
        assert indices == [0] and names == sensor.sensor_names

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
        # Off-skin top-left 2x2 block has valid_map == False; all other pooled pixels are True.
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

        # Max-pooled deformation_map matches exact max over valid taxels and preserves peak.
        assert float(deform_map[0, 0].max().item()) == pytest.approx(env0_peak, abs=1e-7)
        assert float(deform_map[0, 0, 0, 0].item()) == 0.0
        assert torch.all(deform_map[1, 0] == 0.0)

        # Partial reset clears only env 0 without disturbing env 1 (and vice versa).
        # First swap indentation to env 1 via kinematic sim.forward() (no sim.step!) to also verify forward refresh.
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
        scene = InteractiveScene(scene_cfg)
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
