# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Standalone publication and frame-write contracts retained from the Kit sink tests."""

import pytest
import torch
import warp as wp
from isaaclab_newton.physics import NewtonCfg, NewtonCollisionPipelineCfg, VBDSolverCfg, XPBDSolverCfg

import isaaclab.sim as sim_utils
from isaaclab.assets import CableObjectCfg, RigidObjectCfg
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
from isaaclab.scene_data import SceneDataFormat
from isaaclab.sim import SimulationCfg, build_simulation_context
from isaaclab.sim.spawners.materials import CableMaterialCfg
from isaaclab.sim.spawners.shapes import CableCfg
from isaaclab.sim.views import FrameView
from isaaclab.test.utils import DeviceScope, test_devices
from isaaclab.utils import configclass
from isaaclab.utils import math as math_utils


@configclass
class _SceneCfg(InteractiveSceneCfg):
    cube = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Cube",
        spawn=sim_utils.CuboidCfg(
            size=(0.2, 0.2, 0.2),
            rigid_props=sim_utils.UsdPhysicsRigidBodyCfg(),
            mass_props=sim_utils.MassCfg(mass=1.0),
            collision_props=sim_utils.UsdPhysicsCollisionCfg(),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, 2.0)),
    )


@configclass
class _CableSceneCfg(InteractiveSceneCfg):
    cable = CableObjectCfg(
        prim_path="{ENV_REGEX_NS}/Cable",
        spawn=CableCfg(
            positions=((0, 0, 1), (0, 0.2, 1), (0, 0.4, 1), (0, 0.6, 1)),
            physics_material=CableMaterialCfg(
                thickness=0.02, density=500.0, stretch_stiffness=1.0e5, bend_stiffness=1.0e3
            ),
        ),
    )


def _world_pose(position: torch.Tensor) -> tuple[wp.array, wp.array]:
    """Return ``(positions, orientations)`` writer arguments for ``position`` with identity rotation."""
    return (
        wp.from_torch(position.reshape(1, 3).contiguous(), dtype=wp.vec3f),
        wp.from_torch(
            torch.tensor([[0.0, 0.0, 0.0, 1.0]], dtype=torch.float32, device=position.device), dtype=wp.vec4f
        ),
    )


def _expected_cable_points_world(curve_path: str) -> torch.Tensor:
    """Reconstruct curve points from Newton body and shape state."""
    backend_manager = sim_utils.SimulationContext.instance().backend_manager
    model = backend_manager.backend.model
    body_q = wp.to_torch(backend_manager.backend.state_0.body_q).cpu()
    shape_transform = wp.to_torch(model.shape_transform).cpu()
    shape_scale = wp.to_torch(model.shape_scale).cpu()
    body_ids = [index for index, label in enumerate(model.body_label) if label.startswith(f"{curve_path}_edge_body_")]

    negative_endpoints = []
    positive_endpoints = []
    for body_id in body_ids:
        shape_id = int(model.body_shapes[body_id][0])
        body_pose = body_q[body_id]
        shape_pose = shape_transform[shape_id]
        for sign, endpoints in ((-1.0, negative_endpoints), (1.0, positive_endpoints)):
            local_axis = torch.tensor([0.0, 0.0, sign], dtype=shape_scale.dtype)
            local_endpoint = local_axis * shape_scale[shape_id, 1]
            body_endpoint = shape_pose[:3] + math_utils.quat_apply(shape_pose[3:], local_endpoint)
            endpoints.append(body_pose[:3] + math_utils.quat_apply(body_pose[3:], body_endpoint))

    points = [negative_endpoints[0]]
    points.extend(
        0.5 * (positive_endpoints[index - 1] + negative_endpoints[index]) for index in range(1, len(body_ids))
    )
    points.append(positive_endpoints[-1])
    return torch.stack(points)


@pytest.mark.parametrize("device", test_devices(DeviceScope.CUDA))
def test_root_pose_publication_after_captured_masked_write_without_physics_step(device):
    """Render-consumer matrices refresh after direct writes and each graph replay, without physics."""
    cfg = SimulationCfg(
        device=device, gravity=(0, 0, 0), physics=NewtonCfg(solver_cfg=XPBDSolverCfg(), use_cuda_graph=False)
    )
    with build_simulation_context(sim_cfg=cfg) as sim:
        scene = InteractiveScene(_SceneCfg(num_envs=1, env_spacing=2.0))
        sim.reset()
        scene.reset()
        cube = scene["cube"]
        provider = sim.get_scene_data_provider()
        output = SceneDataFormat.Matrix44()
        index = provider.backend.transform_paths.index("/World/envs/env_0/Cube")
        pose = torch.tensor([[1.5, -0.75, 2, 0, 0, 0, 1]], dtype=torch.float32, device=device)
        cube.write_root_link_pose_to_sim_index(root_pose=pose)
        steps = sim.get_physics_step_count()
        assert provider.get_transforms(output)
        torch.testing.assert_close(wp.to_torch(output.matrices)[index, :3, 3], pose[0, :3])
        mask = wp.ones(1, dtype=wp.bool, device=device)
        cube.write_root_link_pose_to_sim_mask(root_pose=pose, env_mask=mask)
        provider.get_transforms(output)
        wp.synchronize_device(device)
        with wp.ScopedCapture(device=device) as capture:
            cube.write_root_link_pose_to_sim_mask(root_pose=pose, env_mask=mask)
        provider.get_transforms(output)
        for position in ((2.5, 0.5, 1.25), (-1.25, 1.0, 3.0)):
            pose[0, :3] = torch.tensor(position, device=device)
            torch.cuda.synchronize(device)
            wp.capture_launch(capture.graph)
            wp.synchronize_device(device)
            assert provider.get_transforms(output)
            torch.testing.assert_close(wp.to_torch(output.matrices)[index, :3, 3], pose[0, :3])
            assert sim.get_physics_step_count() == steps


@pytest.mark.parametrize("device", test_devices(DeviceScope.CUDA))
def test_frame_writer_commits_on_exception_and_after_unrendered_body_motion(device):
    """Writer unwind keeps committed data; subsequent writes compose against live body state."""
    cfg = SimulationCfg(
        device=device, gravity=(0, 0, 0), physics=NewtonCfg(solver_cfg=XPBDSolverCfg(), use_cuda_graph=False)
    )
    with build_simulation_context(sim_cfg=cfg) as sim:
        scene = InteractiveScene(_SceneCfg(num_envs=1, env_spacing=2.0))
        sim_utils.create_prim("/World/envs/env_0/Cube/Frame", "Xform", translation=(0, 0, 0.35))
        view = FrameView("/World/envs/env_0/Cube/Frame", device=device)
        body_view = FrameView("/World/envs/env_0/Cube", device=device)
        sim.reset()
        scene.reset()
        target = torch.tensor([1.0, -0.5, 8.0], device=device)
        with pytest.raises(RuntimeError, match="boom"):  # noqa: PT012 -- exception unwind is the contract
            with view.xform_world_space_writer() as writer:
                writer.set_poses(*_world_pose(target))
                raise RuntimeError("boom")
        torch.testing.assert_close(view.get_world_poses()[0].torch[0], target)
        velocity = torch.zeros((1, 6), device=device)
        velocity[0, 0] = 5
        scene["cube"].write_root_com_velocity_to_sim_index(root_velocity=velocity)
        for _ in range(30):
            sim.step(render=False)
            scene.update(sim.cfg.dt)
        target = torch.tensor([0.0, 0.0, 1.5], device=device)
        with view.xform_world_space_writer() as writer:
            writer.set_poses(*_world_pose(target))
        torch.testing.assert_close(view.get_world_poses()[0].torch[0], target)
        body_position, body_orientation = body_view.get_world_poses()
        pose = torch.cat((body_position.torch, body_orientation.torch), dim=-1)
        delta = torch.tensor([0.3, -0.2, 0.1], device=device)
        pose[:, :3] += delta
        scene["cube"].write_root_link_pose_to_sim_index(root_pose=pose)
        torch.testing.assert_close(view.get_world_poses()[0].torch[0], target + delta)


@pytest.mark.parametrize("device", test_devices(DeviceScope.CUDA))
def test_cable_points_follow_segments_across_clones_steps_and_hard_resets(device):
    """Published curve points match physical segment endpoints before and after hard reset."""
    cfg = SimulationCfg(
        dt=1 / 120,
        device=device,
        physics=NewtonCfg(
            solver_cfg=VBDSolverCfg(iterations=2),
            num_substeps=1,
            use_cuda_graph=False,
            collision_cfg=NewtonCollisionPipelineCfg(
                sdf_all_shapes=NewtonCollisionPipelineCfg.SDFAllShapesCfg(sdf_max_resolution=32)
            ),
        ),
    )
    with build_simulation_context(sim_cfg=cfg) as sim:
        scene = InteractiveScene(_CableSceneCfg(num_envs=2, env_spacing=2.0))
        paths = [f"{path}/Cable/geometry/mesh" for path in scene.env_prim_paths]
        for reset_scene in (True, False):
            sim.reset()
            if reset_scene:
                scene.reset()
            scene.update(0.0)
            provider = sim.get_scene_data_provider()
            initial = [wp.to_torch(provider.get_geometry_points()[path]).cpu().clone() for path in paths]
            for path, points in zip(paths, initial, strict=True):
                torch.testing.assert_close(points, _expected_cable_points_world(path), rtol=0, atol=1e-4)
            for _ in range(8):
                scene.write_data_to_sim()
                sim.step(render=False)
                scene.update(sim.cfg.dt)
            for path, before in zip(paths, initial, strict=True):
                points = wp.to_torch(provider.get_geometry_points()[path]).cpu()
                torch.testing.assert_close(points, _expected_cable_points_world(path), rtol=0, atol=1e-4)
                assert not torch.allclose(points, before, rtol=0, atol=1e-5)
