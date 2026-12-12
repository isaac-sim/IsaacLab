# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

# ignore private usage of variables warning
# pyright: reportPrivateUsage=none

"""Kitless real-Newton articulation coverage for world-jointed root state."""

from types import SimpleNamespace

import pytest
import torch
import warp as wp
from isaaclab_newton.physics import NewtonCfg
from newton_test_utils import env_origins, newton_sim_cfg, spawn_assets

from pxr import Gf, Usd, UsdGeom, UsdPhysics

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg
from isaaclab.envs.mdp.events import reset_scene_to_default
from isaaclab.sim import SimulationCfg, build_simulation_context
from isaaclab.test.utils import launch_test_simulation

launch_test_simulation(SimulationCfg(physics=NewtonCfg()))

pytestmark = [pytest.mark.integration, pytest.mark.kitless]


def _author_world_jointed_robot(usd_path: str, moving: bool) -> None:
    """Author a two-link robot with an offset child-side world joint."""
    stage = Usd.Stage.CreateNew(usd_path)
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/Robot").GetPrim())
    for name in ("base", "link"):
        body = UsdGeom.Xform.Define(stage, f"/Robot/{name}").GetPrim()
        UsdPhysics.RigidBodyAPI.Apply(body)
        mass = UsdPhysics.MassAPI.Apply(body)
        mass.CreateMassAttr(1.0)
        mass.CreateDiagonalInertiaAttr(Gf.Vec3f(0.01))
        if name == "base":
            mass.CreateCenterOfMassAttr(Gf.Vec3f(0.0, 0.0, 0.05))
    # body0 targets the asset prim, neither a rigid body nor a collider, so the joint attaches the base to the world
    if moving:
        root_joint = UsdPhysics.PrismaticJoint.Define(stage, "/Robot/root_joint")
        root_joint.CreateAxisAttr("X")
    else:
        root_joint = UsdPhysics.FixedJoint.Define(stage, "/Robot/root_joint")
    root_joint.CreateLocalPos0Attr(Gf.Vec3f(0.0, 0.0, 0.1))
    root_joint.CreateLocalPos1Attr(Gf.Vec3f(0.0, 0.0, 0.1))
    root_joint.CreateBody0Rel().SetTargets(["/Robot"])
    root_joint.CreateBody1Rel().SetTargets(["/Robot/base"])
    UsdPhysics.ArticulationRootAPI.Apply(root_joint.GetPrim())
    joint = UsdPhysics.RevoluteJoint.Define(stage, "/Robot/joint")
    joint.CreateBody0Rel().SetTargets(["/Robot/base"])
    joint.CreateBody1Rel().SetTargets(["/Robot/link"])
    stage.Save()


@pytest.mark.parametrize("moving", [False, True], ids=["fixed", "prismatic"])
def test_world_jointed_root_state(tmp_path, moving: bool) -> None:
    """Read and relocate the physical root link of a world-jointed articulation."""
    usd_path = str(tmp_path / "world_jointed.usda")
    _author_world_jointed_robot(usd_path, moving)
    articulation_cfg = ArticulationCfg(
        prim_path="/World/Env_[^/]*/Robot",
        spawn=sim_utils.UsdFileCfg(usd_path=usd_path, fix_root_link=None if moving else True),
        actuators={"all": ImplicitActuatorCfg(joint_names_expr=[".*"], stiffness=0.0, damping=0.0)},
    )
    with build_simulation_context(sim_cfg=newton_sim_cfg()) as sim:
        robot = spawn_assets({"robot": articulation_cfg})["robot"]
        sim.reset()
        assert robot.is_fixed_base is not moving
        assert robot.num_base_dofs == 0
        root = robot.body_names.index("base")
        data = robot.data
        original_pose = data.body_link_pose_w.torch[:, root].clone()
        if moving:
            slider = robot.joint_names.index("root_joint")
            robot.write_joint_position_to_sim_index(position=torch.tensor([[0.25]]), joint_ids=[slider], env_ids=[1])
            robot.write_joint_velocity_to_sim_index(velocity=torch.tensor([[0.5]]), joint_ids=[slider], env_ids=[1])
            original_pose[1, 0] += 0.25

        # Read the root first so an FK refresh from a body getter cannot hide stale data.
        torch.testing.assert_close(data.root_link_pose_w.torch, original_pose)
        expected_velocity = torch.zeros((2, 6))
        if moving:
            expected_velocity[1, 0] = 0.5
        torch.testing.assert_close(data.root_link_vel_w.torch, expected_velocity)

        if moving:
            target = data.root_link_pose_w.torch.clone()
            target[1, :3] += torch.tensor([0.7, 0.1, 0.2])
            robot.write_root_link_pose_to_sim_index(root_pose=target[1:], env_ids=torch.tensor([1], dtype=torch.int64))
            torch.testing.assert_close(data.body_link_pose_w.torch[:, root], target)
            torch.testing.assert_close(data.joint_pos.torch[1, slider], torch.tensor(0.25))
        else:
            target = original_pose.clone()
            target[:, 2] += 0.05
            target[1, :3] += torch.tensor([0.7, 0.1, 0.2])
            target[1, 3:] = torch.tensor([0.0, 1.0, 0.0, 0.0])
            robot.write_root_com_pose_to_sim_mask(root_pose=target, env_mask=wp.array([False, True], dtype=wp.bool))
            robot.write_data_to_sim()
            sim.step()
            robot.update(sim.cfg.dt)
            torch.testing.assert_close(data.body_com_pose_w.torch[:, root], target)

        # The root velocity follows the joint velocities, so a root velocity write leaves it unchanged.
        robot.write_root_com_velocity_to_sim_index(root_velocity=torch.ones_like(expected_velocity))
        robot.write_root_link_velocity_to_sim_mask(root_velocity=torch.ones_like(expected_velocity))
        torch.testing.assert_close(data.root_com_vel_w.torch, expected_velocity)

        scene = SimpleNamespace(
            articulations={"robot": robot},
            env_origins=env_origins("cpu"),
            rigid_objects={},
            cable_objects={},
            deformable_objects={},
        )
        reset_scene_to_default(SimpleNamespace(scene=scene), env_ids=torch.tensor([1]))
        robot.write_data_to_sim()
        sim.step()
        robot.update(sim.cfg.dt)
        expected_reset_pose = data.default_root_pose.torch.clone()
        expected_reset_pose[:, :3] += scene.env_origins
        torch.testing.assert_close(data.body_link_pose_w.torch[:, root], expected_reset_pose)
        torch.testing.assert_close(data.joint_pos.torch[1], data.default_joint_pos.torch[1])
