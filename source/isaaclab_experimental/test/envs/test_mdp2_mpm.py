# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""MPM particle state in MDP2."""

import pytest
import torch
from isaaclab_experimental import mdp2
from isaaclab_experimental.envs import MDP2Env, MDP2EnvCfg
from isaaclab_newton.assets import MPMObjectCfg
from isaaclab_newton.physics import MPMSolverCfg, NewtonCfg
from isaaclab_newton.sim.spawners.mpm import MPMGridCfg

from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationCfg


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Newton MPM needs a GPU")
@pytest.mark.parametrize("num_envs", [1, 2])
def test_particle_events_and_observations_follow_independent_worlds(num_envs):
    """World zero restarts every two steps without resetting the other world's particles or hiding its grid overflow."""

    def drop(mask, pos, vel):
        pos[..., 2] = torch.where(mask[:, None], 0.5, pos[..., 2])
        vel[..., 2] = torch.where(mask[:, None], -0.2, vel[..., 2])

    def landed(pos):
        return (pos[:, 0, 2] < 0.495) & (torch.arange(pos.shape[0], device=pos.device) == 0)

    def motion(pos, vel):
        return torch.stack((pos[:, 0, 2], vel[:, 0, 2]), dim=-1)

    scene = InteractiveSceneCfg(num_envs=num_envs, env_spacing=1.0)
    scene.media = MPMObjectCfg(
        prim_path="{ENV_REGEX_NS}/Sand",
        spawn=MPMGridCfg(
            lower=(0.01, 0.01, 0.01), upper=(0.05, 0.03, 0.03), voxel_size=0.02, particle_placement="cell_center"
        ),
    )
    media = mdp2.Entity("media")
    particles = {"pos": media.nodal_pos_w, "vel": media.nodal_vel_w}
    task = mdp2.TaskCfg(
        events={"drop": mdp2.Event(mdp2.Term(torch=drop), outputs=particles)},
        observations={
            "policy": {"motion": mdp2.Observation(mdp2.Term(torch=motion, shape=("worlds", 2)), inputs=particles)}
        },
        terminations={"landed": mdp2.Termination(mdp2.Term(torch=landed), inputs={"pos": media.nodal_pos_w})},
    )
    # Each world starts with both particles in one voxel. Disable air drag for the free-fall check.
    solver = MPMSolverCfg(
        max_iterations=2,
        voxel_size=0.1,
        separate_worlds=True,
        max_active_cell_count=num_envs,
        collider_basis="pic27",
        air_drag=0.0,
    )
    sim = SimulationCfg(dt=0.005, gravity=(0.0, 0.0, -10.0), physics=NewtonCfg(solver_cfg=solver))
    env = MDP2Env(MDP2EnvCfg(sim=sim, scene=scene, task=task, decimation=2))
    try:
        actions = torch.empty((num_envs, 0), device=env.device)
        env.reset()
        for step in range(1, 6):
            obs, _ = env.step(actions)
            elapsed = torch.tensor([step % 2, step][:num_envs], device=env.device)
            torch.testing.assert_close(obs["policy"][:, 1], -0.2 - 0.1 * elapsed, atol=1e-4, rtol=1e-4)
            assert (obs["policy"][:, 0] == 0.5).tolist() == [step % 2 == 0, False][:num_envs]
        assert env.is_captured
        assert env.scene_data.writes_capturable == (num_envs > 1)

        if num_envs == 2:
            # A third voxel overflows the grid on step six, when world zero resets.
            asset = env.scene["media"]
            positions = asset.data.nodal_pos_w.torch[1:].clone()
            positions[0, 1, 0] += 0.2
            asset.write_nodal_pos_to_sim_index(positions, env_ids=[1])
            env.sim.forward()
            with pytest.raises(RuntimeError, match="sparse grid rebuild capacity"):
                env.step(actions)
    finally:
        env.close()
