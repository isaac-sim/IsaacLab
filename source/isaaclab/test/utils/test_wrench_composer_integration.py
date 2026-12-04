# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Standalone OvPhysX delivery of :class:`~isaaclab.utils.wrench_composer.WrenchComposer` wrenches.

The composer arithmetic is covered by literal units in ``test_wrench_composer.py``. This module checks the two ways a
rigid object hands the composed wrench to standalone PhysX: body-frame vectors for a world force at a world position,
and world-frame vectors applied at the center of mass.
"""

import math

import pytest
import torch

pytest.importorskip("ovphysx")

from isaaclab_isaacsim.sim.schemas import PhysxRigidBodyCfg  # noqa: E402
from isaaclab_ov.physics import OvPhysxCfg  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.assets import RigidObject, RigidObjectCfg  # noqa: E402
from isaaclab.sim import SimulationCfg, build_simulation_context  # noqa: E402
from isaaclab.test.utils import launch_test_simulation, test_devices  # noqa: E402

launch_test_simulation(cfg=OvPhysxCfg())

pytestmark = [pytest.mark.integration, pytest.mark.ov]

_ROTATION_45_Z = (0.0, 0.0, math.sin(math.pi / 8), math.cos(math.pi / 8))
# A 120-degree turn about (1, 1, 1) maps the body axes x, y, z onto the world axes y, z, x.
_ROTATION_120_XYZ = (0.5, 0.5, 0.5, 0.5)
_NUM_STEPS = 4


def _make_cube(name: str, position: tuple[float, float, float], rotation: tuple[float, ...]) -> RigidObject:
    """Spawn a free, undamped unit-mass cube with a rotated initial pose."""
    spawn = sim_utils.CuboidCfg(
        size=(0.2, 0.2, 0.2),
        rigid_props=[
            sim_utils.UsdPhysicsRigidBodyCfg(rigid_body_enabled=True),
            PhysxRigidBodyCfg(disable_gravity=True, linear_damping=0.0, angular_damping=0.0),
        ],
        mass_props=sim_utils.MassCfg(mass=1.0),
        collision_props=sim_utils.UsdPhysicsCollisionCfg(collision_enabled=True),
    )
    cfg = RigidObjectCfg(
        prim_path=f"/World/{name}", spawn=spawn, init_state=RigidObjectCfg.InitialStateCfg(pos=position, rot=rotation)
    )
    return RigidObject(cfg=cfg)


@pytest.mark.parametrize("device", test_devices())
def test_composed_wrenches_reach_physx_in_the_frame_they_are_delivered(device: str) -> None:
    """Verify body-frame composed wrenches at a world offset and world-frame wrenches at the CoM."""
    sim_cfg = SimulationCfg(device=device, gravity=(0.0, 0.0, 0.0), physics=OvPhysxCfg())
    with build_simulation_context(
        device=device, sim_cfg=sim_cfg, gravity_enabled=False, add_ground_plane=False, auto_add_lighting=True
    ) as sim:
        sim._app_control_on_stop_handle = None
        # Off the world z axis, so the CoM correction cross(com, F) of the composed torque is not zero.
        composed = _make_cube("Composed", (1.0, 0.0, 1.0), _ROTATION_45_Z)
        # Far from the origin, a world force at the CoM must not pick up a torque from the body position.
        world = _make_cube("World", (2000.0, 0.0, 1.0), _ROTATION_120_XYZ)
        sim.reset()

        # A world force at a world offset from the CoM is composed into body-frame force and induced torque.
        force = torch.tensor([[[0.0, 0.0, 10.0]]], device=device)
        offset = torch.tensor([[[0.0, 1.0, 0.0]]], device=device)
        composed_position = composed.data.body_com_pos_w.torch + offset
        composed.permanent_wrench_composer.set_forces_and_torques_index(
            forces=force, positions=composed_position, is_global=True
        )
        assert composed.permanent_wrench_composer.get_forces_and_torques()[2] is False

        # A world force and torque at the CoM take the world-frame fast path without composition.
        world_force, world_torque = 10.0, 0.01
        world.permanent_wrench_composer.set_forces_and_torques_index(
            forces=torch.tensor([[[world_force, 0.0, 0.0]]], device=device),
            torques=torch.tensor([[[0.0, 0.0, world_torque]]], device=device),
            is_global=True,
        )
        assert world.permanent_wrench_composer.get_forces_and_torques()[2] is True

        for _ in range(_NUM_STEPS):
            composed.write_data_to_sim()
            world.write_data_to_sim()
            sim.step()
            for asset in (composed, world):
                asset.update(sim.cfg.dt)

        duration = _NUM_STEPS * sim.cfg.dt
        composed_mass = composed.data.body_mass.torch[0, 0].item()
        composed_inertia = composed.data.body_inertia.torch[0, 0, 0].item()
        # World force (0, 0, 10) at world offset (0, 1, 0) from CoM induces world torque
        # cross((0, 1, 0), (0, 0, 10)) = (10, 0, 0).
        expected_composed_lin_vel = torch.tensor([[0.0, 0.0, 10.0 / composed_mass * duration]], device=device)
        expected_composed_ang_vel = torch.tensor([[10.0 / composed_inertia * duration, 0.0, 0.0]], device=device)
        torch.testing.assert_close(composed.data.root_lin_vel_w.torch, expected_composed_lin_vel, rtol=1e-3, atol=1e-4)
        torch.testing.assert_close(composed.data.root_ang_vel_w.torch, expected_composed_ang_vel, rtol=5e-2, atol=1e-3)

        # World-frame delivery: the velocities follow the world axes, not the rotated body axes.
        mass = world.data.body_mass.torch[0, 0].item()
        inertia_zz = world.data.body_inertia.torch[0, 0, 8].item()
        expected_lin_vel = torch.tensor([[world_force / mass * duration, 0.0, 0.0]], device=device)
        expected_ang_vel = torch.tensor([[0.0, 0.0, world_torque / inertia_zz * duration]], device=device)
        torch.testing.assert_close(world.data.root_lin_vel_w.torch, expected_lin_vel, rtol=1e-3, atol=1e-4)
        torch.testing.assert_close(world.data.root_ang_vel_w.torch, expected_ang_vel, rtol=1e-3, atol=1e-4)
