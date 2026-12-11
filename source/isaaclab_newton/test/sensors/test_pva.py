# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests to verify PVA sensor functionality using Newton physics."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest
import torch
from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg

import isaaclab.sim as sim_utils
from isaaclab.assets import RigidObject, RigidObjectCfg
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
from isaaclab.sensors.pva import Pva, PvaCfg
from isaaclab.sim import SimulationCfg
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass


@configclass
class PvaTestSceneCfg(InteractiveSceneCfg):
    """Scene with a rigid cube and a PVA sensor."""

    env_spacing = 2.0
    terrain = TerrainImporterCfg(prim_path="/World/ground", terrain_type="plane")

    cube = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Cube",
        spawn=sim_utils.CuboidCfg(
            size=(0.2, 0.2, 0.2),
            rigid_props=sim_utils.UsdPhysicsRigidBodyCfg(),
            mass_props=sim_utils.MassCfg(mass=1.0),
            collision_props=sim_utils.UsdPhysicsCollisionCfg(),
            physics_material=sim_utils.RigidBodyMaterialBaseCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.5, 0.0, 0.0)),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, 1.0)),
    )

    pva = PvaCfg(
        prim_path="{ENV_REGEX_NS}/Cube",
    )


@pytest.fixture
def sim():
    """Create a simulation context with Newton physics."""
    sim_cfg = SimulationCfg(
        dt=1.0 / 200.0,
        physics=NewtonCfg(
            solver_cfg=MJWarpSolverCfg(),
            num_substeps=1,
        ),
    )
    with sim_utils.build_simulation_context(sim_cfg=sim_cfg) as sim:
        sim._app_control_on_stop_handle = None
        sim.set_camera_view(eye=(5.0, 5.0, 5.0), target=(0.0, 0.0, 0.0))
        yield sim


def test_at_rest_reports_gravity_and_zero_velocity(sim):
    """A settled PVA sensor reports unit gravity along body -Z and near-zero velocity.

    While the cube still falls, PVA reports coordinate acceleration (from body_qdd), not proper
    acceleration: (0, 0, -9.81) in the body frame of the upright cube, with a growing downward speed.
    """
    scene_cfg = PvaTestSceneCfg(num_envs=2)
    scene = InteractiveScene(scene_cfg, sim)
    sim.reset()

    pva: Pva = scene["pva"]
    assert pva.num_instances == 2

    # Cube falls from z=1.0 (bottom at z=0.9), reaches ground in ~86 steps at 200 Hz.
    for _ in range(10):
        sim.step()
        scene.update(sim.get_physics_dt())

    assert pva.data.quat_w.torch.shape == (2, 4)
    torch.testing.assert_close(pva.data.pose_w.torch[:, :3], pva.data.pos_w.torch)
    torch.testing.assert_close(pva.data.pose_w.torch[:, 3:], pva.data.quat_w.torch)
    lin_acc = pva.data.lin_acc_b.torch
    ang_acc = pva.data.ang_acc_b.torch
    expected_acc = torch.tensor([[0.0, 0.0, -9.81]], dtype=lin_acc.dtype, device=lin_acc.device).repeat(2, 1)
    torch.testing.assert_close(lin_acc, expected_acc, atol=0.5, rtol=0.0)
    # Angular acceleration should be near zero (no torques in freefall).
    torch.testing.assert_close(ang_acc, torch.zeros_like(ang_acc), atol=0.05, rtol=0.0)

    early_speed = torch.norm(pva.data.lin_vel_b.torch, dim=-1)
    for _ in range(40):
        sim.step()
        scene.update(sim.get_physics_dt())
    speed = torch.norm(pva.data.lin_vel_b.torch, dim=-1)
    assert torch.all(speed > 0.1), f"Expected non-zero velocity in freefall, got {speed}"
    assert torch.all(speed > early_speed), f"Expected speed to grow in freefall, got {early_speed} -> {speed}"

    for _ in range(150):
        sim.step()
        scene.update(sim.get_physics_dt())

    proj_grav = pva.data.projected_gravity_b.torch
    lin_vel = pva.data.lin_vel_b.torch
    ang_vel = pva.data.ang_vel_b.torch

    expected = torch.tensor([[0.0, 0.0, -1.0]], dtype=proj_grav.dtype, device=proj_grav.device).repeat(2, 1)
    torch.testing.assert_close(proj_grav, expected, atol=0.05, rtol=0.0)
    torch.testing.assert_close(lin_vel, torch.zeros_like(lin_vel), atol=0.05, rtol=0.0)
    torch.testing.assert_close(ang_vel, torch.zeros_like(ang_vel), atol=0.05, rtol=0.0)


@configclass
class OffsetRotatedSceneCfg(InteractiveSceneCfg):
    """Scene with a tilted cube and offset PVA sensor in freefall.

    The cube is rotated 90 degrees about the X axis and the sensor has a
    +Z offset of 0.5 m in the body frame. This exercises the lever-arm
    position offset and body-frame gravity projection.
    """

    env_spacing = 2.0
    cube = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Cube",
        spawn=sim_utils.CuboidCfg(
            size=(0.2, 0.2, 0.2),
            rigid_props=sim_utils.UsdPhysicsRigidBodyCfg(),
            mass_props=sim_utils.MassCfg(mass=1.0),
            collision_props=sim_utils.UsdPhysicsCollisionCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.5, 0.0, 0.0)),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=(0.0, 0.0, 5.0),
            rot=(0.7071068, 0.0, 0.0, 0.7071068),  # 90 deg about X (x, y, z, w)
        ),
    )

    pva = PvaCfg(
        prim_path="{ENV_REGEX_NS}/Cube",
        offset=PvaCfg.OffsetCfg(pos=(0.0, 0.0, 0.5)),
    )


def test_offset_and_rotated_body(sim):
    """Test position offset and body-frame gravity for a 90-degree-tilted body.

    With a 90-deg rotation about X, the body-frame +Z offset of 0.5 m maps
    to world-frame (0, -0.5, 0). Projected gravity in the tilted sensor
    frame should be approximately (0, -1, 0) instead of (0, 0, -1).
    """
    scene_cfg = OffsetRotatedSceneCfg(num_envs=2)
    scene = InteractiveScene(scene_cfg, sim)
    sim.reset()

    sim.step()
    scene.update(sim.get_physics_dt())

    pva: Pva = scene["pva"]
    pos = pva.data.pos_w.torch
    proj_grav = pva.data.projected_gravity_b.torch

    # pos_w is in absolute world frame; subtract env origins to get env-relative position.
    # Expected env-relative: body at (0,0,5) + R_x(90) * (0,0,0.5) = (0, -0.5, 5)
    env_pos = pos - scene.env_origins.to(pos.device)
    torch.testing.assert_close(env_pos[:, 0], torch.zeros(2, dtype=pos.dtype, device=pos.device), atol=0.01, rtol=0.0)
    torch.testing.assert_close(
        env_pos[:, 1], torch.full((2,), -0.5, dtype=pos.dtype, device=pos.device), atol=0.01, rtol=0.0
    )
    assert torch.all(env_pos[:, 2] > 4.5), f"Expected z near 5.0, got {env_pos[:, 2]}"

    # Projected gravity: R_x(-90) * (0, 0, -1) = (0, -1, 0)
    expected_grav = torch.tensor([[0.0, -1.0, 0.0]], dtype=proj_grav.dtype, device=proj_grav.device).repeat(2, 1)
    torch.testing.assert_close(proj_grav, expected_grav, atol=0.05, rtol=0.0)

    # Read the sensor first after a write, before asset getters can resolve pending FK.
    cube = scene["cube"]
    pose = torch.tensor([[1.0, 2.0, 6.0, 0.0, 0.0, 0.0, 1.0]], device=scene.device).repeat(2, 1)
    velocity = torch.tensor([[2.0, 0.0, 0.0, 0.0, 1.0, 0.0]], device=scene.device).repeat(2, 1)
    cube.write_root_pose_to_sim_index(root_pose=pose)
    cube.write_root_velocity_to_sim_index(root_velocity=velocity)
    pva.update(sim.get_physics_dt())
    data = pva.data
    torch.testing.assert_close(data.pos_w.torch, pose[:, :3] + torch.tensor([0.0, 0.0, 0.5], device=scene.device))
    torch.testing.assert_close(data.quat_w.torch, pose[:, 3:])
    torch.testing.assert_close(data.lin_vel_b.torch, torch.tensor([[2.5, 0.0, 0.0]], device=scene.device).repeat(2, 1))
    torch.testing.assert_close(data.ang_vel_b.torch, velocity[:, 3:])


def test_no_stale_data_after_scene_reset(sim):
    """Regression for #4970: ``scene.reset(env_ids)`` must not surface pre-reset PVA values (Newton).

    The lazy ``data`` accessor retains cleared measurements while Newton's solver buffers still
    contain the previous step. A partial reset leaves other environments untouched; initialization
    and full reset establish zero measurements and identity orientations.
    """
    scene_cfg = PvaTestSceneCfg(num_envs=2)
    scene = InteractiveScene(scene_cfg, sim)
    sim.reset()
    pva: Pva = scene["pva"]
    reset_pose = torch.zeros((2, 7), device=scene.device)
    reset_pose[:, 6] = 1.0
    torch.testing.assert_close(pva.data.pose_w.torch, reset_pose)
    torch.testing.assert_close(pva.data.quat_w.torch, reset_pose[:, 3:])
    scene.reset()

    cube: RigidObject = scene["cube"]

    # Let the cube fall so the PVA sensor has a non-zero velocity to read.
    for _ in range(30):
        scene.write_data_to_sim()
        sim.step(render=False)
        scene.update(dt=sim.get_physics_dt())

    pre_reset_vel = pva.data.lin_vel_b.torch.clone()
    pre_reset_vel_mag = torch.linalg.norm(pre_reset_vel, dim=-1)
    assert (pre_reset_vel_mag > 0.05).all(), f"Expected non-zero velocity before reset; got {pre_reset_vel_mag!r}"

    # Reset the scene without writing fresh velocity/transform. The Newton velocity buffer
    # therefore still holds the pre-reset (falling) value.
    env_ids = torch.tensor([0], device=cube.device)
    scene.reset(env_ids=env_ids)

    post_reset_vel = pva.data.lin_vel_b.torch
    post_reset_acc = pva.data.lin_acc_b.torch
    torch.testing.assert_close(post_reset_vel[0], torch.zeros_like(post_reset_vel[0]))
    torch.testing.assert_close(post_reset_acc[0], torch.zeros_like(post_reset_acc[0]))
    torch.testing.assert_close(post_reset_vel[1], pre_reset_vel[1])

    # Full reset zeroes every environment.
    pva.reset()
    for name in ("pos_w", "lin_vel_b", "ang_vel_b", "lin_acc_b", "ang_acc_b"):
        value = getattr(pva.data, name).torch
        torch.testing.assert_close(value, torch.zeros_like(value), msg=name)
    quat = pva.data.quat_w.torch
    expected_quat = torch.tensor([[0.0, 0.0, 0.0, 1.0]], dtype=quat.dtype, device=quat.device).repeat(2, 1)
    torch.testing.assert_close(quat, expected_quat)


def test_pose_only_sensor_updates_without_acceleration_state(sim):
    """An explicitly narrower backend contract needs no extended acceleration state."""
    from isaaclab_newton.sensors.pva import Pva as NewtonPva

    class PoseOnlyPva(NewtonPva):
        supported_data_types = frozenset({"pose"})

    cfg = PvaTestSceneCfg(num_envs=2)
    cfg.pva = PvaCfg(prim_path="{ENV_REGEX_NS}/Cube", class_type=PoseOnlyPva, data_types=["pose"])
    scene = InteractiveScene(cfg, sim)
    sim.reset()
    sensor = scene["pva"]
    for _ in range(10):
        sim.step()
        scene.update(sim.get_physics_dt())
    assert torch.all(sensor.data.pos_w.torch[:, 2] < 1.0)
    assert torch.all(sensor.data.pos_w.torch[:, 2] > 0.8)
    torch.testing.assert_close(sensor.data.quat_w.torch, torch.tensor([[0.0, 0, 0, 1]] * 2, device=scene.device))
    with pytest.raises(NotImplementedError, match="acceleration"):
        _ = sensor.data.lin_acc_b
    scene.reset()
    torch.testing.assert_close(
        sensor.data.pose_w.torch, torch.tensor([[0.0, 0, 0, 0, 0, 0, 1]] * 2, device=scene.device)
    )

    # STOP while a lazy sample is pending must not reacquire a released native model.
    sensor.update(sim.get_physics_dt())
    sensor._invalidate_initialize_callback(None)
    torch.testing.assert_close(
        sensor.data.pose_w.torch, torch.tensor([[0.0, 0, 0, 0, 0, 0, 1]] * 2, device=scene.device)
    )
