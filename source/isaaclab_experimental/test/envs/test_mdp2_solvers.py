# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
"""Exercise MDP2 step capture with real Newton particle solvers."""

from collections.abc import Callable

import pytest
import torch
import warp as wp

pytest.importorskip("newton")

from isaaclab_experimental import mdp2
from isaaclab_experimental.envs.mdp2_env import MDP2Env
from isaaclab_experimental.envs.mdp2_env_cfg import MDP2EnvCfg, Stage, Step
from isaaclab_newton.assets.mpm_object import MPMObjectCfg
from isaaclab_newton.physics import MJWarpSolverCfg, MPMSolverCfg, NewtonCfg
from isaaclab_newton.physics.coupling import CouplerEntryCfg, CouplerProxyCfg, CouplerProxyMappingCfg
from isaaclab_newton.sim.spawners.mpm import MPMGridCfg

import isaaclab.sim as sim
from isaaclab.assets import RigidObjectCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.test.utils import DeviceScope, test_devices
from isaaclab.utils import configclass


@configclass
class _SandSceneCfg(InteractiveSceneCfg):
    media = MPMObjectCfg(
        prim_path="{ENV_REGEX_NS}/Sand",
        spawn=MPMGridCfg(
            lower=(0.0, 0.0, 0.3),
            upper=(0.1, 0.1, 0.4),
            voxel_size=0.05,
            particle_placement="cell_center",
            visible=False,
        ),
    )


@configclass
class _CoupledSceneCfg(_SandSceneCfg):
    box = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Box",
        spawn=sim.CuboidCfg(
            size=(0.15, 0.15, 0.1),
            rigid_props=[sim.UsdPhysicsRigidBodyCfg(rigid_body_enabled=True)],
            mass_props=sim.MassCfg(mass=1.0),
            collision_props=sim.UsdPhysicsCollisionCfg(collision_enabled=True),
        ),
    )


def _rollout(
    device: str,
    coupled: bool,
    capture: bool,
    host_read: bool = False,
    after_physics: Callable[[MDP2Env], None] | None = None,
) -> torch.Tensor:
    """Drop two clouds under gravity. Reset only the first cloud during replay."""
    solver = MPMSolverCfg(max_iterations=3, voxel_size=0.05, max_active_cell_count=4096, separate_worlds=True)
    scene = _SandSceneCfg
    if coupled:
        scene = _CoupledSceneCfg
        bodies = ["{ENV_REGEX_NS}/Box"]
        solver = CouplerProxyCfg(
            entries=[
                CouplerEntryCfg(
                    name="rigid",
                    solver_cfg=MJWarpSolverCfg(use_mujoco_contacts=False, njmax=128),
                    bodies=bodies,
                    include_static_shapes=True,
                ),
                CouplerEntryCfg(name="sand", solver_cfg=solver, all_particles=True, in_place=True),
            ],
            proxies=[
                CouplerProxyMappingCfg(
                    source="rigid", destination="sand", bodies=bodies, mode="lagged", collision_pipeline=None
                )
            ],
        )
    ticks = torch.zeros(2, device=device)
    mask = torch.zeros(2, device=device, dtype=torch.bool)

    def select(env: MDP2Env) -> None:
        env.transition.done.torch.copy_(mask)

    def mark(env: MDP2Env) -> None:
        ticks.add_(1)
        if after_physics:
            after_physics(env)

    seen = []

    def observe(env: MDP2Env) -> None:
        seen.append(env.scene["media"].data.particle_pos_w.torch.clone())

    tail = [Stage(fn=observe, capturable=False), Stage(fn=mark)] if host_read else []
    cfg = MDP2EnvCfg(
        scene=scene(num_envs=2, env_spacing=2.0),
        sim=sim.SimulationCfg(device=device, dt=1 / 120, physics=NewtonCfg(solver_cfg=solver)),
        task=mdp2.TaskCfg(),
        decimation=2,
        capture=capture,
        step=[Step.PHYSICS, Stage(fn=mark), Step.EVALUATE, Stage(fn=select), Step.RESET, *tail, Step.OBSERVE],
    )
    env = MDP2Env(cfg)
    try:
        env.reset()
        trace = []
        for i in range(6):
            mask[0] = i == 3
            env.step(torch.zeros_like(env.actions.torch))
            assert (ticks == (i + 1) * (1 + int(host_read))).all()
            env.sim.backend_manager.check_step()
            x = env.scene["media"].data.particle_pos_w.torch
            raw = env.sim.backend_manager.backend.state_0.particle_q
            torch.testing.assert_close(x, wp.to_torch(raw).view_as(x))
            data = env.scene["media"].data
            torch.testing.assert_close(
                data.particle_vel_w.torch, wp.to_torch(env.sim.backend_manager.backend.state_0.particle_qd).view_as(x)
            )
            torch.testing.assert_close(data.particle_state_w.torch[..., :3], x)
            if host_read:
                torch.testing.assert_close(seen[-1], x)
            torch.testing.assert_close(data.particle_state_w.torch[..., 3:], data.particle_vel_w.torch)
            torch.testing.assert_close(data.root_pos_w.torch, x.mean(1))
            torch.testing.assert_close(data.root_vel_w.torch, data.particle_vel_w.torch.mean(1))
            trace.append(data.particle_state_w.torch.cpu())
        assert env.num_graphs == int(capture) * (1 + int(host_read))
        states = torch.stack(trace)
        assert (states[3, 0, :, 2] > states[2, 0, :, 2]).all()
        assert (states[4, 0, :, 2] < states[3, 0, :, 2]).all()
        assert (states[1:, 1, :, 2] < states[:-1, 1, :, 2]).all()
        return states
    finally:
        env.close()


@pytest.mark.parametrize("device", test_devices(DeviceScope.CUDA))
@pytest.mark.parametrize("coupled", [False, True])
def test_mpm_capture(device: str, coupled: bool) -> None:
    """Reset one world on replay and keep the other falling without stale lazy reads."""
    eager = _rollout(device, coupled, False)
    torch.testing.assert_close(eager, _rollout(device, coupled, True))
    if not coupled:
        torch.testing.assert_close(eager, _rollout(device, coupled, True, host_read=True))
