# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import gc
import weakref
from types import SimpleNamespace

import pytest
import torch
import warp as wp

from pxr import UsdGeom

pytest.importorskip("newton")

from isaaclab_newton.assets import CableObject as NewtonCableObject
from isaaclab_newton.physics import NewtonCfg, VBDSolverCfg, XPBDSolverCfg
from isaaclab_newton.physics.coupling import CouplerEntryCfg, CouplerProxyCfg, CouplerProxyMappingCfg

import isaaclab.cloner as cloner
import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg, CableObjectCfg, RigidObjectCfg
from isaaclab.envs.mdp.events import reset_scene_to_default
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
from isaaclab.sim import GroundPlaneCfg, SimulationCfg, UsdPhysicsCollisionCfg, build_simulation_context
from isaaclab.sim.spawners.materials import CableMaterialCfg
from isaaclab.sim.spawners.shapes import CableCfg
from isaaclab.test.utils import DeviceScope, test_devices
from isaaclab.utils import configclass


@configclass
class _CableSceneCfg(InteractiveSceneCfg):
    cable = CableObjectCfg(
        prim_path="{ENV_REGEX_NS}/Cable",
        spawn=CableCfg(
            positions=((0.0, 0.0, 1.0), (0.0, 0.2, 1.0), (0.0, 0.4, 1.0), (0.0, 0.6, 1.0)),
            physics_material=CableMaterialCfg(
                thickness=0.02,
                density=500.0,
                stretch_stiffness=1.0e5,
                bend_stiffness=1.0e3,
            ),
        ),
    )


@configclass
class _ProxyCableSceneCfg(_CableSceneCfg):
    rigid = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Rigid",
        spawn=sim_utils.CuboidCfg(
            size=(0.1, 0.1, 0.1),
            rigid_props=sim_utils.UsdPhysicsRigidBodyCfg(),
            mass_props=sim_utils.MassCfg(mass=1.0),
            collision_props=sim_utils.UsdPhysicsCollisionCfg(),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(2.0, 0.0, 1.0)),
    )


def _expected_segment_state(cable, state, model) -> tuple[torch.Tensor, torch.Tensor]:
    body_ids = wp.to_torch(model.body_world) >= 0
    # Each scene authors only cable segments in these worlds for the write tests.
    poses = wp.to_torch(state.body_q)[body_ids].reshape(cable.num_instances, cable.num_segments, 7)
    velocities = wp.to_torch(state.body_qd)[body_ids].reshape(cable.num_instances, cable.num_segments, 6)
    return poses, velocities


def test_cable_collides_with_ground():
    sim_cfg = SimulationCfg(
        dt=0.01,
        device="cpu",
        physics=NewtonCfg(
            solver_cfg=VBDSolverCfg(iterations=20),
            num_substeps=8,
            use_cuda_graph=False,
        ),
    )

    with build_simulation_context(sim_cfg=sim_cfg) as sim:
        ground_cfg = GroundPlaneCfg()
        ground_cfg.func("/World/Ground", ground_cfg)
        cable = NewtonCableObject(
            CableObjectCfg(
                prim_path="/World/Env_0/Cable",
                spawn=CableCfg(
                    positions=[(0.05 * index, 0.0, 0.0) for index in range(11)],
                    physics_material=CableMaterialCfg(
                        thickness=0.01,
                        density=100.0,
                        stretch_stiffness=3.18309886e8,
                        bend_stiffness=2.03718327e9,
                    ),
                    collision_props=[UsdPhysicsCollisionCfg(collision_enabled=True)],
                ),
                init_state=CableObjectCfg.InitialStateCfg(pos=(0.0, 0.0, 0.8)),
            ),
            sim,
        )
        clone_cfg = cloner.CloneCfg(clone_template="/World/Env_{}")
        asset_cfgs = cable.cfg, AssetBaseCfg(prim_path="/World/Ground")
        plan = cloner.clone_plan_from_env_0(clone_cfg, asset_cfgs, 1, 0.0)
        cloner.replicate(plan)
        sim.reset()

        contact_seen = False
        for _ in range(120):
            sim.step(visualize=False)
            cable.update(sim_cfg.dt)
            contact_seen |= bool(sim.backend_manager.backend.contacts.rigid_contact_count.numpy()[0])

        segment_z = cable.data.segment_pose_w.torch[..., 2]
        assert contact_seen
        assert torch.isfinite(segment_z).all()
        assert segment_z.min() > 0.0
        assert segment_z.max() < 0.02

        default_pose = cable.data.default_segment_pose_w.torch.clone()
        default_velocity = cable.data.default_segment_velocity_w.torch.clone()
        cable.write_segment_pose_to_sim_index(segment_pose=default_pose)
        cable.write_segment_velocity_to_sim_index(segment_velocity=default_velocity)
        assert wp.to_torch(sim.backend_manager.backend.world_mask).tolist() == [True, False]

        sim.step(visualize=False)
        cable.update(sim_cfg.dt)
        assert torch.isfinite(cable.data.segment_pose_w.torch).all()
        assert torch.isfinite(cable.data.segment_velocity_w.torch).all()
        assert torch.max(torch.abs(cable.data.segment_pose_w.torch - default_pose)) < 0.05
        assert torch.max(torch.abs(cable.data.segment_velocity_w.torch - default_velocity)) < 1.0


def test_interactive_scene_manages_newton_cables():
    sim_cfg = SimulationCfg(
        dt=1.0 / 120.0,
        device="cpu",
        gravity=(0.0, 0.0, -9.81),
        physics=NewtonCfg(
            solver_cfg=VBDSolverCfg(iterations=2),
            num_substeps=1,
            use_cuda_graph=False,
        ),
    )

    with build_simulation_context(sim_cfg=sim_cfg) as sim:
        scene = InteractiveScene(_CableSceneCfg(num_envs=2, env_spacing=1.0), sim)
        sim.reset()
        scene.update(0.0)

        cable = scene["cable"]
        assert isinstance(cable, NewtonCableObject)
        assert scene.cable_objects["cable"] is cable
        assert "cable" in scene.keys()
        assert cable.num_instances == 2
        assert cable.num_segments == 3
        assert cable.data.segment_pose_w.torch.shape == (2, 3, 7)
        assert cable.data.segment_velocity_w.torch.shape == (2, 3, 6)

        model = sim.backend_manager.backend.model
        state = sim.backend_manager.backend.state_0
        expected_pose, expected_velocity = _expected_segment_state(cable, state, model)
        torch.testing.assert_close(cable.data.segment_pose_w.torch, expected_pose)
        torch.testing.assert_close(cable.data.segment_velocity_w.torch, expected_velocity)
        assert len(model.body_color_groups) > 0

        default_pose = cable.data.default_segment_pose_w.torch
        default_velocity = cable.data.default_segment_velocity_w.torch
        torch.testing.assert_close(cable.data.segment_pose_w.torch, default_pose)
        torch.testing.assert_close(cable.data.segment_velocity_w.torch, default_velocity)
        scene_state = scene.get_state(is_relative=True)
        assert scene_state["cable_object"]["cable"]["segment_pose"].shape == (2, 3, 7)

        initial_pose = cable.data.segment_pose_w.torch.clone()
        scene.reset()
        for _ in range(3):
            scene.write_data_to_sim()
            sim.step(visualize=False)
            scene.update(sim.cfg.dt)

        assert torch.isfinite(cable.data.segment_pose_w.torch).all()
        assert torch.isfinite(cable.data.segment_velocity_w.torch).all()
        assert torch.any(cable.data.segment_pose_w.torch[..., 2] < initial_pose[..., 2])
        expected_pose, expected_velocity = _expected_segment_state(
            cable, sim.backend_manager.backend.state_0, sim.backend_manager.backend.model
        )
        torch.testing.assert_close(cable.data.segment_pose_w.torch, expected_pose)
        torch.testing.assert_close(cable.data.segment_velocity_w.torch, expected_velocity)

        scene.reset_to(scene_state, is_relative=True)
        torch.testing.assert_close(cable.data.segment_pose_w.torch, default_pose)
        torch.testing.assert_close(cable.data.segment_velocity_w.torch, default_velocity)

        for _ in range(3):
            scene.write_data_to_sim()
            sim.step(visualize=False)
            scene.update(sim.cfg.dt)
        assert torch.any(cable.data.segment_pose_w.torch[..., 2] < default_pose[..., 2])
        assert torch.isfinite(cable.data.segment_pose_w.torch).all()
        assert torch.isfinite(cable.data.segment_velocity_w.torch).all()

        state_0_pose, state_0_velocity = _expected_segment_state(
            cable, sim.backend_manager.backend.state_0, sim.backend_manager.backend.model
        )
        state_1_pose, state_1_velocity = _expected_segment_state(
            cable, sim.backend_manager.backend.state_1, sim.backend_manager.backend.model
        )
        env_ids = torch.tensor([0], device=sim.device, dtype=torch.long)
        reset_scene_to_default(SimpleNamespace(scene=scene), env_ids)

        torch.testing.assert_close(cable.data.segment_pose_w.torch[0], default_pose[0])
        torch.testing.assert_close(cable.data.segment_velocity_w.torch[0], default_velocity[0])
        torch.testing.assert_close(cable.data.segment_pose_w.torch[1], state_0_pose[1])
        torch.testing.assert_close(cable.data.segment_velocity_w.torch[1], state_0_velocity[1])
        for reset_state, other_pose, other_velocity in (
            (sim.backend_manager.backend.state_0, state_0_pose, state_0_velocity),
            (sim.backend_manager.backend.state_1, state_1_pose, state_1_velocity),
        ):
            reset_pose, reset_velocity = _expected_segment_state(cable, reset_state, model)
            torch.testing.assert_close(reset_pose[0], default_pose[0])
            torch.testing.assert_close(reset_velocity[0], default_velocity[0])
            torch.testing.assert_close(reset_pose[1], other_pose[1])
            torch.testing.assert_close(reset_velocity[1], other_velocity[1])
        assert wp.to_torch(sim.backend_manager.backend.world_mask).tolist() == [True, False, False]
        assert not wp.to_torch(sim.backend_manager.backend.fk_mask).any()

        scene.write_data_to_sim()
        sim.step(visualize=False)
        scene.update(sim.cfg.dt)
        assert torch.isfinite(cable.data.segment_pose_w.torch).all()
        assert torch.isfinite(cable.data.segment_velocity_w.torch).all()

        sim.reset()
        scene.update(0.0)
        state = sim.backend_manager.backend.state_0

        expected_pose, expected_velocity = _expected_segment_state(cable, state, sim.backend_manager.backend.model)
        torch.testing.assert_close(cable.data.segment_pose_w.torch, expected_pose)
        torch.testing.assert_close(cable.data.segment_velocity_w.torch, expected_velocity)

        scene.write_data_to_sim()
        sim.step(visualize=False)
        scene.update(sim.cfg.dt)
        assert torch.isfinite(cable.data.segment_pose_w.torch).all()
        assert torch.isfinite(cable.data.segment_velocity_w.torch).all()


def test_cable_mask_writes_update_selected_environments():
    sim_cfg = SimulationCfg(
        device="cpu",
        physics=NewtonCfg(
            solver_cfg=VBDSolverCfg(iterations=2),
            use_cuda_graph=False,
        ),
    )

    with build_simulation_context(sim_cfg=sim_cfg) as sim:
        scene = InteractiveScene(_CableSceneCfg(num_envs=3, env_spacing=1.0), sim)
        sim.reset()
        sim.backend_manager.forward()
        scene.update(0.0)
        cable = scene["cable"]

        original_pose = cable.data.segment_pose_w.torch.clone()
        original_velocity = cable.data.segment_velocity_w.torch.clone()
        target_pose = original_pose.clone()
        target_velocity = original_velocity.clone()
        offsets = torch.tensor([0.1, 0.2, 0.3], device=sim.device).unsqueeze(1)
        target_pose[..., 0] += offsets
        target_velocity[..., 0] += 10.0 * offsets
        env_mask = wp.array([True, False, True], dtype=wp.bool, device=sim.device)

        cable.write_segment_pose_to_sim_mask(segment_pose=target_pose, env_mask=env_mask)
        cable.write_segment_velocity_to_sim_mask(segment_velocity=target_velocity, env_mask=env_mask)

        expected_pose = target_pose.clone()
        expected_pose[1] = original_pose[1]
        expected_velocity = target_velocity.clone()
        expected_velocity[1] = original_velocity[1]
        for state in (sim.backend_manager.backend.state_0, sim.backend_manager.backend.state_1):
            state_pose, state_velocity = _expected_segment_state(cable, state, sim.backend_manager.backend.model)
            torch.testing.assert_close(state_pose, expected_pose)
            torch.testing.assert_close(state_velocity, expected_velocity)
        torch.testing.assert_close(cable.data.segment_pose_w.torch, expected_pose)
        torch.testing.assert_close(cable.data.segment_velocity_w.torch, expected_velocity)
        assert torch.equal(cable.data.segment_pose_w.torch[1], original_pose[1])
        assert torch.equal(cable.data.segment_velocity_w.torch[1], original_velocity[1])
        assert wp.to_torch(sim.backend_manager.backend.world_mask).tolist() == [True, False, True, False]
        other_env_mask = wp.array([False, True, False], dtype=wp.bool, device=sim.device)
        sim.backend_manager.invalidate_body_state(env_mask=other_env_mask)
        assert wp.to_torch(sim.backend_manager.backend.world_mask).tolist() == [True, True, True, False]
        assert not wp.to_torch(sim.backend_manager.backend.fk_mask).any()


def test_proxy_coupler_runs_cable_in_vbd_entry():
    solver_cfg = CouplerProxyCfg(
        entries=[
            CouplerEntryCfg(
                name="rigid",
                solver_cfg=XPBDSolverCfg(iterations=2),
                bodies=[r"/World/envs/env_.*/Rigid"],
            ),
            CouplerEntryCfg(
                name="cable",
                solver_cfg=VBDSolverCfg(iterations=2),
                bodies=[r"/World/envs/env_.*/Cable"],
            ),
        ],
        proxies=[
            CouplerProxyMappingCfg(
                source="rigid",
                destination="cable",
                bodies=[r"/World/envs/env_.*/Rigid"],
            )
        ],
        iterations=1,
    )
    sim_cfg = SimulationCfg(
        dt=1.0 / 120.0,
        device="cpu",
        gravity=(0.0, 0.0, -9.81),
        physics=NewtonCfg(solver_cfg=solver_cfg, num_substeps=1, use_cuda_graph=False),
    )

    with build_simulation_context(sim_cfg=sim_cfg) as sim:
        scene = InteractiveScene(_ProxyCableSceneCfg(num_envs=1, env_spacing=1.0), sim)
        sim.reset()
        scene.update(0.0)

        cable = scene["cable"]
        z_before = cable.data.segment_pose_w.torch[..., 2].clone()
        scene.write_data_to_sim()
        sim.step(visualize=False)
        scene.update(sim.cfg.dt)

        assert torch.isfinite(cable.data.segment_pose_w.torch).all()
        assert torch.any(cable.data.segment_pose_w.torch[..., 2] < z_before)


@pytest.mark.parametrize("device", test_devices(DeviceScope.CUDA))
def test_cable_mask_writes_are_cuda_graph_capturable(device):
    sim_cfg = SimulationCfg(
        device=device,
        physics=NewtonCfg(
            solver_cfg=VBDSolverCfg(iterations=2),
            use_cuda_graph=False,
        ),
    )

    with build_simulation_context(sim_cfg=sim_cfg) as sim:
        scene = InteractiveScene(_CableSceneCfg(num_envs=3, env_spacing=1.0), sim)
        sim.reset()
        scene.update(0.0)
        cable = scene["cable"]

        original_pose = cable.data.segment_pose_w.torch.clone()
        original_velocity = cable.data.segment_velocity_w.torch.clone()
        pose_buffer = original_pose.clone()
        velocity_buffer = original_velocity.clone()
        env_mask = wp.array([True, False, True], dtype=wp.bool, device=device)

        cable.write_segment_pose_to_sim_mask(segment_pose=pose_buffer, env_mask=env_mask)
        cable.write_segment_velocity_to_sim_mask(segment_velocity=velocity_buffer, env_mask=env_mask)
        wp.synchronize_device(device)
        with wp.ScopedCapture(device=device) as capture:
            cable.write_segment_pose_to_sim_mask(segment_pose=pose_buffer, env_mask=env_mask)
            cable.write_segment_velocity_to_sim_mask(segment_velocity=velocity_buffer, env_mask=env_mask)

        sim.backend_manager.forward()
        offsets = torch.tensor([0.4, 0.5, 0.6], device=device).unsqueeze(1)
        pose_buffer[..., 1] += offsets
        velocity_buffer[..., 1] += 10.0 * offsets
        wp.capture_launch(capture.graph)
        wp.synchronize_device(device)

        expected_pose = pose_buffer.clone()
        expected_pose[1] = original_pose[1]
        expected_velocity = velocity_buffer.clone()
        expected_velocity[1] = original_velocity[1]
        for state in (sim.backend_manager.backend.state_0, sim.backend_manager.backend.state_1):
            state_pose, state_velocity = _expected_segment_state(cable, state, sim.backend_manager.backend.model)
            torch.testing.assert_close(state_pose, expected_pose)
            torch.testing.assert_close(state_velocity, expected_velocity)
        torch.testing.assert_close(cable.data.segment_pose_w.torch, expected_pose)
        torch.testing.assert_close(cable.data.segment_velocity_w.torch, expected_velocity)
        assert wp.to_torch(sim.backend_manager.backend.world_mask).tolist() == [True, False, True, False]
        assert not wp.to_torch(sim.backend_manager.backend.fk_mask).any()


def test_cable_callback_does_not_retain_asset():
    sim_cfg = SimulationCfg(
        device="cpu",
        physics=NewtonCfg(
            solver_cfg=VBDSolverCfg(iterations=2),
            use_cuda_graph=False,
        ),
    )

    with build_simulation_context(sim_cfg=sim_cfg) as sim:
        scene = InteractiveScene(_CableSceneCfg(num_envs=1, env_spacing=1.0), sim)
        sim.reset()
        cable = scene["cable"]
        cable_ref = weakref.ref(cable)

        del cable
        del scene
        gc.collect()

        assert cable_ref() is None


@pytest.mark.parametrize("periodic", [False, True])
def test_authored_cable_topology_and_state(tmp_path, periodic):
    """Open and periodic USD cables retain all links through steps and indexed resets."""
    stage = sim_utils.create_new_stage()
    spawn_cfg = CableCfg(
        positions=((0.0, 0.0, 1.0), (0.2, 0.0, 1.0), (0.2, 0.2, 1.0), (0.0, 0.2, 1.0)),
        physics_material=CableMaterialCfg(thickness=0.02, density=500.0),
    )
    root = spawn_cfg.func("/Cable", spawn_cfg)
    stage.SetDefaultPrim(root)
    curve = UsdGeom.BasisCurves(stage.GetPrimAtPath("/Cable/geometry/mesh"))
    curve.CreateWrapAttr(UsdGeom.Tokens.periodic if periodic else UsdGeom.Tokens.nonperiodic)
    usd_path = str(tmp_path / "cable.usda")
    stage.GetRootLayer().Export(usd_path)

    sim_cfg = SimulationCfg(
        dt=1.0 / 120.0,
        device="cpu",
        physics=NewtonCfg(solver_cfg=VBDSolverCfg(iterations=2), num_substeps=1, use_cuda_graph=False),
    )
    with build_simulation_context(sim_cfg=sim_cfg) as sim:
        scene_cfg = _CableSceneCfg(num_envs=2, env_spacing=1.0)
        scene_cfg.cable.spawn = sim_utils.UsdFileCfg(usd_path=usd_path)
        scene = InteractiveScene(scene_cfg, sim)
        sim.reset()
        scene.update(0.0)
        cable = scene["cable"]
        num_segments = 4 if periodic else 3
        assert cable.num_segments == num_segments
        assert cable.data.segment_pose_w.torch.shape == (2, num_segments, 7)
        assert cable.data.segment_velocity_w.torch.shape == (2, num_segments, 6)

        model = sim.backend_manager.backend.model
        parents, children = model.joint_parent.numpy(), model.joint_child.numpy()
        body_ids = cable.root_view.get_attribute("joint_child", model).numpy()[:, 0]
        for ids in body_ids:
            edges = {(int(a), int(b)) for a, b in zip(parents, children) if a in ids and b in ids}
            assert len(edges) == num_segments - 1 + int(periodic)
            assert ((int(ids[-1]), int(ids[0])) in edges) == periodic

        default_pose = cable.data.default_segment_pose_w.torch.clone()
        default_velocity = cable.data.default_segment_velocity_w.torch.clone()
        scene.reset()
        for _ in range(3):
            scene.write_data_to_sim()
            sim.step(visualize=False)
            scene.update(sim.cfg.dt)
        assert torch.isfinite(cable.data.segment_pose_w.torch).all()
        assert torch.isfinite(cable.data.segment_velocity_w.torch).all()
        assert torch.any(cable.data.segment_pose_w.torch[..., 2] < default_pose[..., 2])
        expected_pose, expected_velocity = _expected_segment_state(cable, sim.backend_manager.backend.state_0, model)
        torch.testing.assert_close(cable.data.segment_pose_w.torch, expected_pose)
        torch.testing.assert_close(cable.data.segment_velocity_w.torch, expected_velocity)

        other_pose, other_velocity = expected_pose[1].clone(), expected_velocity[1].clone()
        env_ids = torch.tensor([0], dtype=torch.long)
        reset_scene_to_default(SimpleNamespace(scene=scene), env_ids)
        for state in (sim.backend_manager.backend.state_0, sim.backend_manager.backend.state_1):
            pose, velocity = _expected_segment_state(cable, state, model)
            torch.testing.assert_close(pose[0], default_pose[0])
            torch.testing.assert_close(velocity[0], default_velocity[0])
            torch.testing.assert_close(pose[1], other_pose)
            torch.testing.assert_close(velocity[1], other_velocity)
        scene.write_data_to_sim()
        sim.step(visualize=False)
        scene.update(sim.cfg.dt)
        assert torch.isfinite(cable.data.segment_pose_w.torch).all()
        assert torch.isfinite(cable.data.segment_velocity_w.torch).all()
