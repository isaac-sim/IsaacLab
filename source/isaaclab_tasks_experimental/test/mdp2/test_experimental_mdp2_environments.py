# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Smoke tests that build and step every registered experimental MDP2 task on Newton MJWarp, and on OvPhysX those
that support it."""

import gymnasium as gym
import isaaclab_tasks_experimental  # noqa: F401
import pytest
import torch
from isaaclab_experimental import mdp2

from isaaclab.sim import SimulationContext
from isaaclab.utils import replace

from isaaclab_tasks.utils import resolve_task_config

pytestmark = [pytest.mark.kitless, pytest.mark.skipif(not torch.cuda.is_available(), reason="Newton needs a GPU")]

MDP2_TASKS = sorted(
    spec.id
    for spec in gym.registry.values()
    if str(spec.kwargs.get("env_cfg_entry_point", "")).startswith("isaaclab_tasks_experimental.mdp2.")
)

NUM_GRAPHS = {
    "IsaacContrib-Velocity-Flat-UnitreeA1-MDP2": 1,
    "Isaac-Velocity-Flat-AnymalD-MDP2": 1,
    "IsaacContrib-Velocity-Flat-UnitreeGo1-MDP2": 1,
}
"""Graphs that a captured step replays: one, for PD actuators and for the ONNX actuator networks of AnymalD and Go1,
which Newton runs inside the graph."""


OVPHYSX_TASKS = [
    "Isaac-Ant-MDP2",
    "Isaac-Cartpole-Camera-MDP2",
    "Isaac-Cartpole-MDP2",
    "Isaac-Humanoid-MDP2",
    "Isaac-Reach-Franka-MDP2",
    "Isaac-Reach-SO101-MDP2",
    "Isaac-Reach-UR10-MDP2",
]
"""Tasks without terms that write Newton's model, such as material or gravity events."""


@pytest.mark.parametrize(
    ("task_name", "physics"),
    [pytest.param(task, "newton_mjwarp", id=task) for task in MDP2_TASKS]
    + [pytest.param(task, "ovphysx", id=f"{task}-ovphysx", marks=pytest.mark.ov) for task in OVPHYSX_TASKS],
)
def test_mdp2_environment_resets_and_steps(task_name, physics):
    env_cfg, _ = resolve_task_config(task_name, None, overrides=[f"physics={physics}"])
    env_cfg.sim.device = "cuda:0"
    env_cfg.scene.num_envs = 4
    env = gym.make(task_name, cfg=env_cfg)
    try:
        obs, _ = env.reset(seed=0)
        sim = env.unwrapped.sim
        counts, times = [sim.get_physics_step_count()], [sim.backend_manager.get_simulation_time()]
        for _ in range(3):
            actions = 2.0 * torch.rand(env.action_space.shape, device=env.unwrapped.device) - 1.0
            obs, reward, terminated, truncated, _ = env.step(actions)
            counts.append(sim.get_physics_step_count())
            times.append(sim.backend_manager.get_simulation_time())
        assert all(torch.isfinite(value).all() for value in [*obs.values(), reward])
        # The eager, capturing, and replayed steps count every physics step, also where one call runs the decimation
        # loop, and advance the time once each.
        steps = [after - before for before, after in zip(counts, counts[1:])]
        assert steps == [env.unwrapped.cfg.decimation] * 3, steps
        for before, after in zip(times, times[1:]):
            assert after - before == pytest.approx(env.unwrapped.step_dt)
        # The second step captured the step's graphs.
        if physics == "newton_mjwarp" and task_name in NUM_GRAPHS:
            assert env.unwrapped.num_graphs == NUM_GRAPHS[task_name]
    finally:
        env.close()


def test_locomotion_world_configs_must_share_gear_ratios():
    """World configs that give a gear-weighted reward different gear ratios fail the build, which then leaves no
    simulation behind."""
    task_name = "Isaac-Humanoid-MDP2"
    env_cfg, _ = resolve_task_config(task_name, None, overrides=["physics=newton_mjwarp"])
    env_cfg.sim.device = "cuda:0"
    env_cfg.scene.num_envs = 4
    energy = env_cfg.task.rewards["energy"]
    even_gears = replace(energy, params={**energy.params, "gear_ratio": {".*": 1.0}})
    even = replace(env_cfg.task, rewards={**env_cfg.task.rewards, "energy": even_gears})
    env_cfg.task = mdp2.split(authored=env_cfg.task, even=even)
    with pytest.raises(ValueError, match="gear ratios"):
        gym.make(task_name, cfg=env_cfg)
    assert SimulationContext.instance() is None


@pytest.mark.parametrize(
    "physics", ["newton_mjwarp", pytest.param("ovphysx", marks=pytest.mark.ov)], ids=["newton_mjwarp", "ovphysx"]
)
def test_ended_episodes_start_from_the_reset_state(physics):
    """A world whose Ant fell restarts at its reset pose, which the observations of the step that reset it see,
    also where the asset reads its data from the simulation when it is read."""
    task_name = "Isaac-Ant-MDP2"
    env_cfg, _ = resolve_task_config(task_name, None, overrides=[f"physics={physics}"])
    env_cfg.sim.device = "cuda:0"
    env_cfg.scene.num_envs = 4
    env = gym.make(task_name, cfg=env_cfg)
    try:
        env.reset(seed=0)
        robot = env.unwrapped.scene["robot"]
        actions = torch.zeros(env.action_space.shape, device=env.unwrapped.device)
        env.step(actions)
        pose = robot.data.root_link_pose_w.torch.clone()
        pose[0, 2] = 0.1
        robot.write_root_link_pose_to_sim_index(root_pose=pose[:1], env_ids=[0])
        obs, _, terminated, _, _ = env.step(actions)
        assert terminated.tolist() == [True, False, False, False]
        height = robot.data.default_root_pose.torch[0, 2].item()
        assert robot.data.root_link_pose_w.torch[0, 2].item() == pytest.approx(height)
        assert obs["policy"][0, 0].item() == pytest.approx(height)
    finally:
        env.close()
