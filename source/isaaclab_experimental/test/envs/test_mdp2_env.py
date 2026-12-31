# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for MDP2RLEnv on a headless Newton Cartpole, built from a local USD file."""

import copy
import importlib.util
import math
import sys
import threading
import time
import weakref
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import warp as wp
from isaaclab_experimental import mdp2
from isaaclab_experimental.envs import (
    MDP2Env,
    MDP2EnvCfg,
    MDP2RLEnv,
    MDP2RLEnvCfg,
    MDP2SplitEnv,
    ResetStep,
    Stage,
    Step,
    mdp2_env,
)
from isaaclab_experimental.mdp2 import mdp, rng
from isaaclab_experimental.mdp2.config import group_terms
from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg
from isaaclab_newton.renderers import NewtonOptixRendererCfg, NewtonWarpRendererCfg

import isaaclab.sim as sim_utils
from isaaclab.actuators import (
    DelayedPDActuatorCfg,
    IdealPDActuatorCfg,
    ImplicitActuatorCfg,
    RemotizedPDActuatorCfg,
)
from isaaclab.actuators.newton import read_group_parameter
from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCfg
from isaaclab.envs.utils.video_recorder_cfg import VideoRecorderCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import CameraCfg, RayCasterCfg, patterns
from isaaclab.sim import SimulationCfg, SimulationContext
from isaaclab.utils import configclass
from isaaclab.visualizers.visualizer_cfg import ImageViewCfg

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="Newton needs a GPU")

CARTPOLE_USD = Path(__file__).parents[3] / "isaaclab_newton/test/assets/data/fixed_cartpole.usda"
NUM_ENVS = 16


robot = mdp2.Entity("robot")
cart, pole, joints = robot.joints("slider_to_cart"), robot.joints("cart_to_pole"), robot.joints(".*")


def host_joint_vel_l1(joint_vel, joint_ids):
    joint_vel = joint_vel[:, joint_ids.long()]
    # Reading a value on the host fails inside a CUDA graph, which hooks that are not capturable never run in.
    if joint_vel.isfinite().all().item():
        return joint_vel.abs().sum(dim=-1)
    return torch.zeros_like(joint_vel[:, 0])


def cartpole_cfg(backend: str = "warp", capture: bool = True, host: bool = False) -> MDP2RLEnvCfg:
    """The Cartpole task of ``Isaac-Cartpole``, on the fixed Cartpole of the Newton tests, with a 1 s episode.

    With ``host``, the cart velocity penalty runs on the host, between the CUDA graphs.
    """
    scene = InteractiveSceneCfg(num_envs=NUM_ENVS, env_spacing=4.0)
    scene.robot = ArticulationCfg(
        prim_path="{ENV_REGEX_NS}/Robot",
        spawn=sim_utils.UsdFileCfg(usd_path=str(CARTPOLE_USD)),
        actuators={
            "cart": ImplicitActuatorCfg(
                joint_names_expr=["slider_to_cart"], joint_effort_limit=400.0, stiffness=0.0, damping=10.0
            ),
            "pole": ImplicitActuatorCfg(
                joint_names_expr=["cart_to_pole"], joint_effort_limit=400.0, stiffness=0.0, damping=0.0
            ),
        },
    )

    cart_vel = mdp.joint_vel_l1(cart, weight=-0.01)
    if host:
        cart_vel = replace(cart_vel, term=mdp2.Term(torch=host_joint_vel_l1, capturable=False))
    task = mdp2.TaskCfg(
        actions={"joint_effort": mdp2.DirectAction(robot.joint_effort_target, subset=cart, scale=100.0)},
        observations={"policy": {"joint_pos_rel": mdp.joint_pos_rel(robot), "joint_vel_rel": mdp.joint_vel_rel(robot)}},
        rewards={
            "alive": mdp.is_alive(),
            "terminating": mdp.is_terminated(weight=-2.0),
            "pole_pos": mdp.joint_pos_target_l2(pole, 0.0, weight=-1.0),
            "cart_vel": cart_vel,
            "pole_vel": mdp.joint_vel_l1(pole, weight=-0.005),
        },
        terminations={
            "time_out": mdp2.TimeLimit(episode_length_s=1.0),
            "cart_out_of_bounds": mdp.joint_pos_out_of_bounds(cart, (-1.5, 1.5)),
        },
        events={
            "reset_cart_position": mdp.reset_joints(cart, offset=((-1.0, 1.0), (-0.5, 0.5))),
            "reset_pole_position": mdp.reset_joints(
                pole, offset=((-0.25 * math.pi, 0.25 * math.pi), (-0.25 * math.pi, 0.25 * math.pi))
            ),
        },
    )

    return MDP2RLEnvCfg(
        sim=SimulationCfg(dt=1 / 120, device="cuda:0", physics=NewtonCfg(solver_cfg=MJWarpSolverCfg())),
        scene=scene,
        task=task,
        decimation=2,
        backend=mdp2.Backend(backend),
        seed=42,
        capture=capture,
    )


def rollout(cfg: MDP2RLEnvCfg, num_steps: int) -> tuple[int, list[dict[str, torch.Tensor]]]:
    """Reset, step random actions, and close; return the graphs that a captured step replays and the step results."""
    env = MDP2RLEnv(cfg)
    try:
        generator = torch.Generator(device=env.device).manual_seed(0)
        # Half the carts are pushed each way, so that they leave their bounds.
        direction = torch.ones(env.num_envs, 1, device=env.device)
        direction[::2] = -1.0

        observations, _ = env.reset()
        history = [{"policy": observations["policy"].clone()}]
        for _ in range(num_steps):
            actions = direction * (torch.rand(env.num_envs, 1, device=env.device, generator=generator) + 0.5)
            observations, rewards, terminated, truncated, _ = env.step(actions)
            history.append(
                {
                    "policy": observations["policy"].clone(),
                    "rewards": rewards.clone(),
                    "terminated": terminated.clone(),
                    "truncated": truncated.clone(),
                }
            )

        num_graphs = env.num_graphs
    finally:
        env.close()
    return num_graphs, history


step_count = mdp2.Term(
    torch=mdp2.Implementation(compute=lambda steps: steps.clone(), update=lambda steps: steps.add_(1.0)),
    state={"steps": mdp2.State()},
)
"""Steps of the episode before the current step, which its update counts after it."""


def shift_root_torch(mask, root_link_pose_w, default_root_pose, env_origins, *, offset):
    pose = default_root_pose.clone()
    pose[:, :3] += env_origins
    pose[:, 0] += offset
    root_link_pose_w.copy_(torch.where(mask[:, None], pose, root_link_pose_w))


def test_env_follows_the_gym_interface_and_commits_resets(monkeypatch):
    """Steps follow the Gym interface, render when rendering is on, return the observations before resets, and the
    solver sees the reset joint state and the moved fixed base."""
    cfg = cartpole_cfg()
    cfg.compute_final_obs = True
    cfg.task.events["shift_root"] = mdp2.Event(
        mdp2.Term(torch=shift_root_torch),
        inputs={"default_root_pose": robot.default_root_pose, "env_origins": mdp2.Entity("scene").env_origins},
        outputs={"root_link_pose_w": robot.root_link_pose_w},
        params={"offset": 0.5},
    )
    # A random seed (-1) reaches the MDP's streams: they start from the seed that was drawn.
    cfg.seed = -1
    monkeypatch.setattr(mdp2_env, "configure_seed", lambda seed: 123)
    env = MDP2RLEnv(cfg)
    try:
        assert torch.equal(env.state.rng.torch, rng.streams(123, env.mdp.streams, NUM_ENVS, env.device))
        robot_data = env.scene["robot"].data
        assert env.single_observation_space["policy"].shape == (4,)
        assert env.single_action_space.shape == (1,)
        assert env.max_episode_length == 60

        observations, extras = env.reset()

        assert observations["policy"].shape == (NUM_ENVS, 4)
        assert (robot_data.joint_pos.torch[:, 0].abs() <= 1.0).all() and robot_data.joint_pos.torch.std(0).min() > 0
        with pytest.raises(ValueError, match=r"Expected actions of shape \(16, 1\), got \(1, 1\)"):
            env.step(torch.ones(1, 1, device=env.device))

        renders = []
        monkeypatch.setattr(SimulationContext, "needs_visualization_step", property(lambda sim: True))
        monkeypatch.setattr(env.sim, "step_visualization", lambda: renders.append(env.common_step_counter))
        ended = torch.zeros(NUM_ENVS, dtype=torch.bool, device=env.device)
        for _ in range(env.max_episode_length):
            observations, rewards, terminated, truncated, extras = env.step(torch.ones(NUM_ENVS, 1, device=env.device))
            assert rewards.dtype == torch.float32 and terminated.dtype == truncated.dtype == torch.bool
            assert not (terminated & truncated).any()
            # A cart that left its bounds is observed there before the reset, and back within them after it.
            assert (extras["final_obs"]["policy"][terminated, 0].abs() > 1.5).all()
            assert (observations["policy"][terminated, 0].abs() <= 1.0).all()
            assert (env.scene["robot"].actuators.target_command.effort.torch[:, 0] == 100.0).all()
            ended |= terminated | truncated

            # Reset worlds start from their new joint state, which the solver's body poses follow.
            cart_x = robot_data.body_pos_w.torch[:, 1, 0] - robot_data.body_pos_w.torch[:, 0, 0]
            torch.testing.assert_close(cart_x, robot_data.joint_pos.torch[:, 0], atol=1e-5, rtol=0.0)

        assert env.is_captured and ended.all()
        # Every control step renders once, after it, also when it replays as a graph.
        assert renders == list(range(1, env.max_episode_length + 1))
        # The fixed base stays where the reset moved it, through the solver's steps.
        base_x = env.scene.env_origins[:, 0] + robot_data.default_root_pose.torch[:, 0] + 0.5
        torch.testing.assert_close(robot_data.body_pos_w.torch[:, 0, 0], base_x, atol=1e-5, rtol=0.0)
        assert torch.equal(observations["policy"][:, :2], robot_data.joint_pos.torch)

        # A seed also reseeds the MDP's streams, which the reset events draw from; the config is left as it was.
        seeded = [env.reset(seed=7)[0]["policy"].clone() for _ in range(2)]
        assert torch.equal(seeded[0], seeded[1])
        # And on reset, they restart from it.
        env.reset(seed=-1)
        expected = rng.streams(123, env.mdp.streams, NUM_ENVS, env.device)
        rng.advance(expected)  # Once by the reset
        assert torch.equal(env.state.rng.torch, expected)
        assert cfg.scene.lazy_sensor_update
    finally:
        env.close()


def delayed_cart(cfg: MDP2RLEnvCfg, tmp_path: Path | None = None) -> None:
    cfg.scene.robot.actuators["cart"] = DelayedPDActuatorCfg(
        joint_names_expr=["slider_to_cart"], joint_effort_limit=400.0, stiffness=0.0, damping=10.0, max_delay=2
    )


def remotized_cart(cfg: MDP2RLEnvCfg, tmp_path: Path) -> None:
    """A remotized actuator, which runs as an Isaac Lab model without Newton's own actuators."""
    cfg.sim.use_newton_actuators = False
    cfg.scene.robot.actuators["cart"] = RemotizedPDActuatorCfg(
        joint_names_expr=["slider_to_cart"],
        joint_parameter_lookup=[[-2.0, 1.0, 400.0], [2.0, 1.0, 400.0]],
        joint_effort_limit=400.0,
        stiffness=0.0,
        damping=10.0,
    )


def reordered_bodies(cfg: MDP2RLEnvCfg, tmp_path: Path) -> None:
    cfg.scene.robot.body_ordering = ["rail", "pole", "cart"]


def ball_joint_tip(cfg: MDP2RLEnvCfg, tmp_path: Path) -> None:
    """Hang a tip from the pole on a ball joint."""
    tip = """
    def Xform "tip" (
        prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI"]
    )
    {
        float physics:mass = 0.1
        float3 physics:diagonalInertia = (0.01, 0.01, 0.01)
    }

    def PhysicsSphericalJoint "pole_to_tip"
    {
        rel physics:body0 = </Robot/pole>
        rel physics:body1 = </Robot/tip>
        point3f physics:localPos0 = (0.0, 0.0, 1.0)
    }
}
"""
    usd = tmp_path / "ball_joint_cartpole.usda"
    usd.write_text(CARTPOLE_USD.read_text().rstrip().removesuffix("}") + tip)
    cfg.scene.robot.spawn.usd_path = str(usd)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (remotized_cart, r"'robot' has the actuator groups \['cart'\]"),
        (reordered_bodies, r"'robot' sets a joint or body ordering"),
    ],
    ids=("actuator-with-state", "body-ordering"),
)
def test_env_rejects_assets_it_cannot_reset_or_write_in_place(change, message, tmp_path):
    """Captured steps replay the actuators, so actuators that are not capturable are refused; and so are body
    orderings, whose poses are copies that the asset refreshes outside the graphs."""
    cfg = cartpole_cfg()
    change(cfg, tmp_path)
    with pytest.raises(ValueError, match=message):
        MDP2RLEnv(cfg)


def test_reset_writes_reach_the_solver_of_ball_joint_articulations(tmp_path):
    """With a ball joint, the asset's joint positions are a copy of the solver's coordinates: a commit passes the
    written ones on through the asset, so the solver starts the episode where the reset event put the cart."""
    cfg = cartpole_cfg()
    ball_joint_tip(cfg, tmp_path)
    cfg.task.events["reset_cart_position"] = mdp.reset_joints(cart, offset=((0.7, 0.7), (0.0, 0.0)))
    env = MDP2RLEnv(cfg)
    try:
        env.reset()
        for _ in range(3):
            env.step(torch.zeros(NUM_ENVS, 1, device=env.device))
        joint_pos = env.scene["robot"].data.joint_pos.torch
        torch.testing.assert_close(
            joint_pos[:, 0], torch.full((NUM_ENVS,), 0.7, device=env.device), atol=1e-2, rtol=0.0
        )
        assert env.is_captured and env.num_graphs == 1
    finally:
        env.close()


def test_captured_steps_match_eager_steps_and_the_torch_backend():
    """A captured step replays one graph, or graphs around the hooks that run on the host, and gives bitwise the results
    of uncaptured steps."""
    num_steps = 80  # Past the time-out of every world.
    num_graphs, captured_run = rollout(cartpole_cfg(), num_steps)
    eager_graphs, eager_run = rollout(cartpole_cfg(capture=False), num_steps)
    assert num_graphs == 1 and eager_graphs == 0
    assert any(step["terminated"].any() for step in captured_run[1:])

    # The Torch backend with a host hook: the capture split does not depend on the backend.
    torch_graphs, torch_run = rollout(cartpole_cfg(backend="torch", host=True), num_steps)
    _, torch_eager_run = rollout(cartpole_cfg(backend="torch", capture=False, host=True), num_steps)
    # The host reward splits evaluate: physics and the terms before it, then the rest of the step.
    assert torch_graphs == 2
    for captured_step, eager_step, torch_step in zip(captured_run, eager_run, torch_run):
        for key, value in captured_step.items():
            assert torch.equal(value, eager_step[key])
            torch.testing.assert_close(torch_step[key], value, atol=1e-4, rtol=1e-4)
    for captured_step, eager_step in zip(torch_run, torch_eager_run):
        for key, value in captured_step.items():
            assert torch.equal(value, eager_step[key])


def test_split_env_steps_groups_on_their_own():
    """The groups of a split environment step when asked, as an environment of their task alone does, and otherwise
    stay as they are. A group may wait for an external term, and be used on its own, while the others replay their
    graphs."""
    seen = []

    def watch(joint_pos):
        seen.append(joint_pos.clone())
        return joint_pos[:, 0]

    cfg = cartpole_cfg()
    cfg.seed = 3
    watched = mdp2.Quantity(mdp2.ExternalTerm(compute=watch, shape=("worlds",)), inputs={"joint_pos": robot.joint_pos})
    # The groups may differ in what a step does not return, such as the rewards that their episodes log.
    rarely_task = replace(
        cfg.task,
        quantities={**cfg.task.quantities, "watched": replace(watched, record=True)},
        rewards={**cfg.task.rewards, "again": next(iter(cfg.task.rewards.values()))},
    )
    cfg.task = mdp2.split(often=cfg.task, rarely=rarely_task)
    # The groups write the rows of the same results, so they must agree in what a row holds.
    policy = rarely_task.observations["policy"]
    wider = {**rarely_task.observations, "policy": {**policy, "again": next(iter(policy.values()))}}
    mismatched = mdp2.split(often=rarely_task, rarely=replace(rarely_task, observations=wider))
    with pytest.raises(ValueError, match="'rarely' differs from 'often'"):
        MDP2SplitEnv(replace(cfg, task=mismatched))

    generator = torch.Generator(device="cuda:0").manual_seed(0)
    actions = [2.0 * torch.rand(NUM_ENVS, 1, device="cuda:0", generator=generator) - 1.0 for _ in range(8)]
    # The second group first steps once the first replays its graph, and then captures its own.
    both = (3, 5, 6)
    env = MDP2SplitEnv(cfg)
    try:
        often, rarely = env.rows["often"], env.rows["rarely"]
        assert (often, rarely) == (slice(0, 8), slice(8, 16))
        observations, _ = env.reset()
        with pytest.raises(KeyError):  # Before any group takes its actions
            env.step(actions[0], groups=["often", "never"])
        assert not env.groups["often"].actions.torch.any()
        history = []
        for k, action in enumerate(actions):
            held = observations["policy"][rarely].clone()
            state = env.groups["rarely"].scene["robot"].data.joint_pos.torch.clone()
            observations, rewards, _, _, extras = env.step(
                action, groups=["often", "rarely"] if k in both else ["often"]
            )
            assert extras["stepped"].tolist() == [True] * 8 + [k in both] * 8
            if k not in both:
                assert torch.equal(observations["policy"][rarely], held)
                assert torch.equal(env.groups["rarely"].scene["robot"].data.joint_pos.torch, state)
            else:
                # The group's graphs write its rows of the results, also those captured after its task changed.
                assert not torch.equal(observations["policy"][rarely], held)
            history.append((observations["policy"][often].clone(), rewards[often].clone()))
            if k == 4:
                # A group restarts on its own, after another group stepped last.
                env.groups["rarely"].update_task(env.groups["rarely"].cfg.task)
                assert not env.groups["rarely"].episode_length_buf.any()
        assert [group.common_step_counter for group in env.groups.values()] == [8, 3]
        # The external term waits between two graphs of its group, once per step, with its group's worlds.
        assert [group.num_graphs for group in env.groups.values()] == [1, 2]
        assert [tuple(joint_pos.shape) for joint_pos in seen] == [(8, 2)] * 3
        # A task that no longer fits the rows is rejected, and the group keeps the task it had.
        group = env.groups["rarely"]
        kept = group.mdp
        with pytest.raises(ValueError, match="'rarely' differs from 'often'"):
            group.update_task(replace(group.cfg.task, subtasks={"rarely": mismatched.subtasks["rarely"]}))
        assert group.mdp is kept
    finally:
        env.close()

    # The first group's task alone, with the group's seed and actions.
    cfg = cartpole_cfg()
    cfg.seed = 3
    cfg.scene.num_envs = 8
    cfg.task = mdp2.split(often=cfg.task)
    env = MDP2RLEnv(cfg)
    try:
        env.reset()
        for action, (policy, rewards) in zip(actions, history):
            observations, alone_rewards, _, _, _ = env.step(action[:8])
            torch.testing.assert_close(observations["policy"], policy, atol=1e-4, rtol=0.0)
            torch.testing.assert_close(alone_rewards, rewards, atol=1e-4, rtol=0.0)
    finally:
        env.close()


@pytest.mark.parametrize(("task_worlds", "backend"), [(None, "warp"), ([12, 4], "torch")])
def test_env_splits_the_worlds_between_tasks_and_logs_terms_where_they_run(task_worlds, backend):
    cfg = cartpole_cfg(backend)
    # A logged quantity that a reset restarts and the observations of the new episode read again, and metrics of it
    # under tags of their own: its mean over the episode, and whether it was ever, or is at the end, below one.
    steps = mdp2.quantities.steps
    thresholds = {"first_max": 1.0, "second_max": 1.0}
    cfg.task.quantities = {
        "steps": mdp2.Quantity(step_count, record=True),
        "mean_steps": mdp2.Quantity(mdp.episode_mean, inputs={"value": steps}, record="Curriculum/mean_steps"),
        "reached": mdp2.Quantity(mdp.reached, inputs={"first": steps, "second": steps}, params=thresholds, record=True),
        "below": mdp2.Quantity(mdp.below, inputs={"first": steps, "second": steps}, params=thresholds, record=True),
    }
    observation = mdp2.Observation(mdp.value, inputs={"value": mdp2.quantities.steps})
    cfg.task.observations["policy"] = {
        **cfg.task.observations["policy"],
        "steps": observation,
    }
    without_alive = replace(cfg.task, rewards={**cfg.task.rewards, "alive": None})
    # A logged quantity of one task only, averaged over its worlds.
    alive = replace(cfg.task, quantities={**cfg.task.quantities, "alive_steps": mdp2.Quantity(step_count, record=True)})
    worlds = None if task_worlds is None else dict(zip(("alive", "still"), task_worlds))
    cfg.task = mdp2.split(alive=alive, still=without_alive, worlds=worlds)
    env = MDP2RLEnv(cfg)
    try:
        # Even shares, or the given number of worlds per task.
        first = 8 if task_worlds is None else task_worlds[0]
        assert [config.worlds for config in env.mdp.world_configs] == [range(0, first), range(first, 16)]

        env.reset()
        logs = []
        for _ in range(env.max_episode_length):
            _, _, _, _, extras = env.step(torch.zeros(NUM_ENVS, 1, device=env.device))
            logs.append({name: value.item() for name, value in extras["log"].items()})

        # Unpushed carts stay in bounds, so every world was alive for its whole episode.
        assert extras["log"]["Episode_Termination/cart_out_of_bounds"] == 0.0
        assert extras["log"]["Episode_Termination/time_out"] == 1.0
        assert extras["log"]["Episode_Reward/alive"].item() == pytest.approx(1.0)
        # The episodes ended at their last step, not at the restart of the next one.
        last_step = env.max_episode_length - 1
        assert extras["log"]["Metrics/steps"].item() == last_step
        assert extras["log"]["Metrics/alive_steps"].item() == pytest.approx(last_step)
        assert extras["log"]["Curriculum/mean_steps"].item() == pytest.approx(last_step / 2)
        assert extras["log"]["Metrics/reached"].item() == 1.0 and extras["log"]["Metrics/below"].item() == 0.0
        # A logger reads the means of the logs over the steps since it last read them.
        means = env.read_logs()
        assert means.keys() == logs[0].keys()
        for name, value in means.items():
            assert value.item() == pytest.approx(sum(log[name] for log in logs) / len(logs), rel=1e-5), name
        env.step(torch.zeros(NUM_ENVS, 1, device=env.device))
        assert env.read_logs()["Metrics/steps"].item() == pytest.approx(last_step)
        assert env.is_captured and env.num_graphs == 1
    finally:
        env.close()


@wp.func
def zero_gravity_warp(world: int, gravity_w: wp.array(dtype=wp.vec3f)):
    gravity_w[world] = wp.vec3f(0.0, 0.0, 0.0)


def test_startup_and_interval_events_reach_the_solver():
    """Startup and interval events reach physics: every step starts from the held joints, without gravity."""
    cfg = cartpole_cfg()
    cfg.task.events["zero_gravity"] = mdp2.Event(
        mdp2.Term(warp=zero_gravity_warp),
        outputs={"gravity_w": mdp2.Entity("scene").gravity_w},
        mode=mdp2.EventMode.STARTUP,
    )
    hold = mdp.reset_joints(joints, offset=((0.1, 0.1), (0.0, 0.0)))
    cfg.task.events["hold"] = replace(hold, mode=mdp2.EventMode.INTERVAL, interval_range_s=(0.01, 0.01))
    # The joint speed after the physics of a step, before the interval event.
    cfg.task.quantities["speed"] = mdp2.Quantity(
        mdp.joint_vel_l1, inputs={"joint_vel": robot.joint_vel, "joint_ids": joints}
    )
    env = MDP2RLEnv(cfg)
    try:
        env.reset()
        actions = torch.zeros(NUM_ENVS, 1, device=env.device)
        actions[::2] = 1.0
        speeds = []
        for _ in range(10):
            env.step(actions)
            speeds.append(env.state.arrays[mdp2.quantities.speed].torch.clone())

        # After the first step, the joints start each step held at rest: pushed carts reach the same speed every
        # step, and the joints of the others do not move.
        speeds = torch.stack(speeds[1:])
        assert env.is_captured and (speeds[:, ::2] > 0.0).all() and (speeds[:, 1::2] < 1e-5).all()
        torch.testing.assert_close(speeds, speeds[:1].expand_as(speeds))
    finally:
        env.close()


def raise_pole_armature(mask, robot):
    armature = robot.data.joint_armature.torch.clone()
    armature[:, 1] += 0.1
    robot.write_joint_armature_to_sim_mask(armature=armature, env_mask=wp.from_torch(mask))


def raise_pole_armature_stage(env):
    raise_pole_armature(env.transition.done.torch, env.scene["robot"])


@pytest.mark.parametrize(
    ("where", "capturable"),
    [("event", True), ("event", False), ("after-commit", True), ("end-of-step", True)],
    ids=("event-captured", "event-between-graphs", "stage-after-commit", "stage-at-end-of-step"),
)
def test_model_changes_reach_the_solver_of_captured_steps(where, capturable):
    """Model changes that a reset event or a stage makes through the robot reach the solver in every step that
    replays: from inside the graph, from between the graphs, and from stages after the step's commit."""
    cfg = cartpole_cfg()
    cfg.task.terminations["time_out"] = mdp2.TimeLimit(episode_length_s=0.05)
    if where == "event":
        cfg.task.events["raise_pole_armature"] = mdp2.Event(
            mdp2.Term(torch=raise_pole_armature, capturable=capturable), inputs={"robot": robot}
        )
    elif where == "after-commit":
        cfg.reset_step.append(Stage(raise_pole_armature_stage))
    else:
        cfg.step.append(Stage(raise_pole_armature_stage))
    env = MDP2RLEnv(cfg)
    try:
        env.reset()
        for _ in range(10):
            env.step(torch.zeros(NUM_ENVS, 1, device=env.device))

        backend = env.sim.backend_manager.backend
        model = backend.model.joint_armature.numpy().reshape(NUM_ENVS, -1)
        solver = backend.solver.mjw_model.dof_armature.numpy().reshape(NUM_ENVS, -1)
        # Raised in several resets, the last ones by replayed steps.
        assert env.is_captured and env.num_graphs == (1 if capturable else 2) and model[0, 1] > 0.25
        np.testing.assert_allclose(solver, model, rtol=1e-6)
    finally:
        env.close()


def test_stages_run_where_they_are_in_the_step_inside_and_between_graphs():
    """Stages run every step in their place among the built-in work, inside the graph when capturable, and those of
    the reset step also in reset()."""
    clock = torch.zeros(1, device="cuda:0")
    stamps = torch.zeros(8, device="cuda:0")  # When each stage last ran, on the device clock
    counts = torch.zeros(8, device="cuda:0")

    def stamp(k: int) -> Stage:
        def fn(env):
            stamps[k].copy_(clock[0])
            counts[k].add_(1.0)
            clock.add_(1.0)

        return Stage(fn)

    # A stage before and after every built-in step: 0-4 in the step, 5-7 in the reset step.
    cfg = cartpole_cfg()
    cfg.step = [stamp(0), Step.PHYSICS, stamp(1), Step.EVALUATE, stamp(2), Step.RESET, stamp(3), Step.OBSERVE, stamp(4)]
    cfg.reset_step = [stamp(5), ResetStep.EVENTS, stamp(6), ResetStep.COMMIT, stamp(7)]
    env = MDP2RLEnv(cfg)
    try:
        env.reset()
        for _ in range(5):
            env.step(torch.zeros(NUM_ENVS, 1, device=env.device))
        assert env.is_captured and env.num_graphs == 1
        assert counts.tolist() == [5.0] * 5 + [6.0] * 3
        # The reset step runs inside the step's Step.RESET.
        order = [0, 1, 2, 5, 6, 7, 3, 4]
        assert stamps[order].tolist() == sorted(stamps.tolist())
    finally:
        env.close()

    # A stage that cannot be captured runs between two graphs.
    counts.zero_()
    cfg = cartpole_cfg()
    cfg.step.insert(cfg.step.index(Step.PHYSICS) + 1, Stage(lambda env: counts[0].add_(1.0), capturable=False))
    env = MDP2RLEnv(cfg)
    try:
        env.reset()
        for _ in range(3):
            env.step(torch.zeros(NUM_ENVS, 1, device=env.device))
        assert env.num_graphs == 2 and counts[0].item() == 3
    finally:
        env.close()


def test_actions_that_cannot_be_captured_keep_the_physics_out_of_the_graphs():
    """The actions apply before every physics step, inside it: one that runs on the host keeps the physics between the
    graphs, so that it runs every time rather than only at capture."""
    calls = []

    def count(action: torch.Tensor, mask: torch.Tensor | None) -> None:
        calls.append(1)

    cfg = cartpole_cfg()
    action = mdp2.Action(mdp2.Term(torch=count, shape=("worlds", 0), capturable=False))
    cfg.task = replace(cfg.task, actions={**cfg.task.actions, "count": action})
    env = MDP2RLEnv(cfg)
    try:
        env.reset()
        for _ in range(2):
            env.step(torch.zeros(NUM_ENVS, 1, device=env.device))
        before = len(calls)
        for _ in range(3):
            env.step(torch.zeros(NUM_ENVS, 1, device=env.device))
        assert env.is_captured and env.num_graphs == 1
        assert len(calls) - before == 3 * cfg.decimation
    finally:
        env.close()


@wp.kernel
def _count_physics_steps(count: wp.array(dtype=wp.float32)):
    wp.atomic_add(count, 0, 1.0)


def test_warp_actions_of_no_columns_run_in_the_graphs():
    """An action term of no columns that launches kernels, such as one that applies a wrench before every physics step,
    gets an empty action and runs inside the graphs."""
    count = wp.zeros(1, dtype=wp.float32, device="cuda:0")

    def apply(action: wp.array, mask: wp.array | None) -> None:
        assert action.shape == (NUM_ENVS, 0)
        wp.launch(_count_physics_steps, dim=1, inputs=[count], device=count.device)

    cfg = cartpole_cfg()
    action = mdp2.Action(mdp2.Term(warp=apply, shape=("worlds", 0)))
    cfg.task = replace(cfg.task, actions={**cfg.task.actions, "apply": action})
    env = MDP2RLEnv(cfg)
    try:
        env.reset()
        for _ in range(2):
            env.step(torch.zeros(NUM_ENVS, 1, device=env.device))
        before = count.numpy()[0]
        for _ in range(3):
            env.step(torch.zeros(NUM_ENVS, 1, device=env.device))
        assert env.is_captured and env.num_graphs == 1
        assert count.numpy()[0] - before == 3 * cfg.decimation
    finally:
        env.close()


def test_built_in_steps_must_run_once_in_order():
    """A step or reset step that reorders, repeats, or leaves out built-in work is refused before anything is built."""
    cfg = cartpole_cfg()
    for step in ([Step.EVALUATE, Step.PHYSICS, Step.RESET], [Step.PHYSICS, Step.EVALUATE, Step.RESET, Step.RESET]):
        cfg.step = step
        with pytest.raises(ValueError, match="MDP2EnvCfg.step must hold"):
            MDP2RLEnv(cfg)

    cfg = cartpole_cfg()
    cfg.reset_step = [ResetStep.COMMIT, ResetStep.EVENTS]
    with pytest.raises(ValueError, match="MDP2EnvCfg.reset_step must hold"):
        MDP2RLEnv(cfg)


after_steps = mdp2.Term(torch=lambda episode_length, *, steps: (episode_length >= steps).float())
"""One from the step ``steps`` of the episode on."""


def stage(steps: int, weight: float = 1.0) -> mdp2.TaskCfg:
    """A task done after ``steps`` steps, with a bonus of ``weight``, which makes the bonus a use of this task."""
    ready = mdp2.Quantity(after_steps, inputs={"episode_length": mdp2.episode_length}, params={"steps": steps})
    bonus = mdp2.Reward(mdp.is_alive, inputs={"terminated": mdp2.terminated}, weight=weight)
    return mdp2.TaskCfg(quantities={"ready": ready}, rewards={"bonus": bonus}, done=mdp2.quantities.ready)


def test_env_runs_the_tasks_of_a_sequence_in_turn_and_logs_their_progress():
    """A sequence of two tasks, each with its own quantity and reward, steps the same captured and uncaptured, and
    the environment logs how often each task was done in the last episodes."""
    cfg = cartpole_cfg()
    cfg.task.terminations["cart_out_of_bounds"] = None
    cfg.task = mdp2.compose(cfg.task, mdp2.sequence(warm=stage(3, 1.0), hold=stage(6, 2.0)))
    cfg.verify_capture = 10
    env = MDP2RLEnv(cfg)
    try:
        env.reset()
        for _ in range(env.max_episode_length):
            _, _, _, _, extras = env.step(torch.zeros(NUM_ENVS, 1, device=env.device))
        log = extras["log"]
        assert log["Progress/warm"] == 1.0 and log["Progress/hold"] == 1.0 and log["Progress/task"] == 1.0
        # The bonus of each task, per second of the episode: warm ran 3 steps, hold the others.
        steps = env.max_episode_length
        assert log["Episode_Reward/warm.bonus"].item() == pytest.approx(3 / steps)
        assert log["Episode_Reward/hold.bonus"].item() == pytest.approx(2 * (steps - 3) / steps)
    finally:
        env.close()


def test_progress_is_logged_over_the_episodes_that_ran():
    """Under an episode budget of one episode, the progress of each task is logged over that episode, not over every
    world, most of which finished none. A tracked task that is never done leaves the task's progress alone. Events are
    recorded only on request, and episode numbers beyond single precision are recorded exactly."""
    cfg = cartpole_cfg()
    cfg.task.terminations["cart_out_of_bounds"] = None
    late = replace(stage(10**6), tracked=True)
    cfg.task = mdp2.compose(cfg.task, steps=mdp2.sequence(warm=stage(3), hold=stage(6)), late=late)
    cfg.episode_budget = 1
    cfg.episode_streams = True
    first = 2**24 + 1
    env = MDP2RLEnv(cfg)
    try:
        env.reset(options={"episode_number": first})
        for _ in range(2 * env.max_episode_length):
            _, _, _, _, extras = env.step(torch.zeros(NUM_ENVS, 1, device=env.device))
            if env.episodes_completed:
                break
        assert env.episodes_completed == 1
        log = extras["log"]
        assert log["Progress/steps.warm"] == 1.0 and log["Progress/steps.hold"] == 1.0
        assert log["Progress/task"] == 1.0 and log["Progress/late"] == 0.0
        records = env.episode_records()
        assert records["progress/late"].item() == -1 and records["progress/score"].item() == 1.0
        assert records["episode_number"].item() == first + records["world"].item()
        assert "progress/steps/score" not in records
        assert "progress/steps.hold/active" not in records
        with pytest.raises(RuntimeError, match="record_step_results"):
            env.step_events()
        with pytest.raises(RuntimeError, match="record_episode_events"):
            env.episode_events()
    finally:
        env.close()


def test_episode_records_keep_the_reset_samples_of_each_world():
    """A world resets early and runs twice. Each record keeps the joint state its episode started with."""

    def remember(mask, joint_pos, joint_vel, angles, speed):
        angles.copy_(torch.where(mask[:, None], joint_pos, angles))
        speed.copy_(torch.where(mask, joint_vel[:, 0], speed))

    cfg = cartpole_cfg()
    cfg.task.terminations["cart_out_of_bounds"] = None
    cfg.task.events["initial"] = mdp2.Event(
        mdp2.Term(
            torch=remember,
            state={"angles": mdp2.State(("worlds", "joints"), persistent=True), "speed": mdp2.State(persistent=True)},
        ),
        inputs={"joint_pos": robot.joint_pos, "joint_vel": robot.joint_vel},
        record_state={"angles": "initial.angles", "speed": "initial.speed"},
    )
    # A quantity can log under the same tag. Its episode record uses the quantity's own name.
    cfg.task.quantities["steps"] = mdp2.Quantity(step_count, record="initial.speed")
    cfg.episode_budget = NUM_ENVS + 1
    env = MDP2RLEnv(cfg)
    try:
        first, _ = env.reset()
        env.episode_length_buf[3] = env.max_episode_length - 2
        action = torch.zeros(NUM_ENVS, 1, device=env.device)
        env.step(action)
        second, *_ = env.step(action)
        assert env.is_captured and env.episodes_completed == 1
        for _ in range(env.max_episode_length):
            env.step(action)
        records = env.episode_records()
        assert len(records["world"]) == cfg.episode_budget
        assert records["world"][0] == records["world"][-1] == 3
        expected = first["policy"][records["world"].long()].double()
        expected[-1] = second["policy"][3]
        torch.testing.assert_close(records["initial.angles"], expected[:, :2])
        torch.testing.assert_close(records["initial.speed"], expected[:, 2])
        assert records["steps"][0] == 1 and env.extras["log"]["initial.speed"] == env.max_episode_length - 1
        assert "Metrics/initial.speed" not in env.extras["log"]
    finally:
        env.close()


@pytest.mark.parametrize("record_step_results", [False, True], ids=["history", "history-and-step"])
def test_repeating_tasks_record_each_time_they_were_done(record_step_results):
    """Under an episode budget that runs a second episode in one world, a repeating task records a row per time it was
    done, on the first and the last step of an episode too, joined to its episode's record: as many as its count, the
    first at its done step. A repeating subtask of a repeating task records the time it was done in the step its
    parent restarts, which clears its count. Worlds whose budget ran out keep stepping but record none."""
    cfg = cartpole_cfg()
    cfg.task.terminations["cart_out_of_bounds"] = None
    every = mdp2.Term(torch=lambda episode_length, *, step: (episode_length % 59 == step).float())

    def on(step: int, **flags) -> mdp2.TaskCfg:
        """Done on the steps of an episode that are ``step`` modulo 59: of its 60 steps, the first and last for 1."""
        at = mdp2.Quantity(every, inputs={"episode_length": mdp2.episode_length}, params={"step": step})
        return mdp2.TaskCfg(quantities={"at": at}, done=mdp2.quantities.at, **flags)

    # The cycle is done on step 1 and restarts on step 2, when its event is done.
    cycle = mdp2.compose(goal=on(1), event=on(2, repeat=True, tracked=True))
    cfg.task = mdp2.compose(
        cfg.task, ticks=on(1, repeat=True, tracked=True), cycle=replace(cycle, repeat=True, tracked=True)
    )
    cfg.episode_budget = NUM_ENVS + 1
    cfg.record_episode_events = True
    cfg.record_step_results = record_step_results
    env = MDP2RLEnv(cfg)
    try:
        env.reset()
        for step in range(1, 3 * env.max_episode_length + 1):
            env.step(torch.zeros(NUM_ENVS, 1, device=env.device))
            if step == env.max_episode_length:
                # All worlds finished, but only the first has another episode to run.
                assert env.completed_episode_records()["world"].tolist() == list(range(NUM_ENVS))
                if record_step_results:
                    assert env.step_events()["ticks"].tolist() == [step] * NUM_ENVS
                assert (
                    env.episode_reset_mask.tolist()
                    == env.active_episode_mask.tolist()
                    == [True] + [False] * (NUM_ENVS - 1)
                )
            elif step == env.max_episode_length + 1:
                assert env.completed_episode_records()["world"].numel() == 0
                if record_step_results:
                    assert env.step_events()["ticks"].tolist() == [1] + [0] * (NUM_ENVS - 1)
            if env.episodes_completed == cfg.episode_budget:
                break
        assert env.completed_episode_records()["episode"].tolist() == [1]
        assert not env.active_episode_mask.any() and not env.episode_reset_mask.any()
        records, events = env.episode_records(), env.episode_events()
        assert len(records["world"]) == cfg.episode_budget
        episodes = [(int(w), int(e)) for w, e in zip(records["world"], records["episode"])]
        assert (0, 1) in episodes
        for path, expected in (("ticks", [1, env.max_episode_length]), ("cycle.event", [2])):
            rows = list(zip(events[path]["world"].tolist(), events[path]["episode"].tolist()))
            steps = events[path]["step"].tolist()
            assert set(rows) == set(episodes)
            for k, episode in enumerate(episodes):
                assert [s for row, s in zip(rows, steps) if row == episode] == expected
                if path == "ticks":
                    assert records["progress/ticks/count"][k] == 2 and records["progress/ticks"][k] == 1
    finally:
        env.close()


def test_step_results_survive_auto_reset_without_an_episode_budget():
    """The outgoing episode owns its last event, partial hold, score and reset sample, even after the world starts the
    next one."""

    def remember(mask, joint_pos, initial):
        initial.copy_(torch.where(mask[:, None], joint_pos, initial))

    cfg = cartpole_cfg()
    cfg.task.events["remember"] = mdp2.Event(
        mdp2.Term(torch=remember, state={"initial": mdp2.State(("worlds", "joints"), persistent=True)}),
        inputs={"joint_pos": robot.joint_pos},
        record_state={"initial": "initial.joint_pos"},
    )
    cfg.record_step_results = True
    cfg.episode_streams = True
    cfg.verify_capture = 5
    # A subtask's time limit must not overwrite the cart's position limit.
    cfg.task.terminations = {"limit": cfg.task.terminations["cart_out_of_bounds"]}
    goal = mdp2.compose(first=stage(1), second=replace(stage(2), hold=3))
    goal.terminations = {"limit": mdp2.TimeLimit(episode_length_s=3 / 60)}
    cfg.task = mdp2.compose(
        cfg.task,
        goal=goal,
        sequence=replace(mdp2.sequence(start=stage(1), middle=stage(4), end=stage(5)), tracked=True),
        tick=replace(stage(3), tracked=True, repeat=True),
    )
    env = MDP2RLEnv(cfg)
    try:
        first, _ = env.reset(options={"episode_number": 42})
        assert env.active_episode_mask.all()
        # Only the first world will time out one step early.
        env.episode_length_buf[0] = 1
        actions = torch.zeros(NUM_ENVS, 1, device=env.device)
        env.step(actions)
        assert env.completed_episode_records()["world"].numel() == 0
        env.step(actions)
        rows = env.completed_episode_records()
        assert rows["world"].tolist() == [0] and rows["episode"].item() == 0
        assert rows["episode_number"].item() == 42
        torch.testing.assert_close(rows["initial.joint_pos"], first["policy"][:1, :2].double())
        assert rows["termination/limit"].item() == 0
        assert rows["termination/goal.limit"].item() == rows["truncated"].item() == 1
        assert rows["length"].item() == 3 and rows["progress/goal/score"].item() == 0.5
        assert rows["progress/goal.second/streak"].item() == 2
        # The reset has already activated the first stage again in the live world.
        assert not rows["progress/sequence.start/active"].item()
        assert rows["progress/sequence.middle/active"].item()
        assert not rows["progress/sequence.end/active"].item()
        assert env.step_events()["tick"].tolist() == [3] + [0] * (NUM_ENVS - 1)
        assert env.episode_reset_mask.tolist() == [True] + [False] * (NUM_ENVS - 1)
        assert env.step_episode_index[0] == 0 and env.episode_index[0] == 1
        env.step(actions)
        assert env.completed_episode_records()["world"].tolist() == list(range(1, NUM_ENVS))
        assert env.episodes_completed == NUM_ENVS
        assert env.step_episode_index[0] == 1 and env.step_events()["tick"][0] == 0
        env.reset()
        assert env.episodes_completed == 0 and not env.episode_reset_mask.any()
        assert env.completed_episode_records()["world"].numel() == 0 and not env.step_events()["tick"].any()
    finally:
        env.close()


def test_step_events_need_no_time_limit():
    """A repeating event can be read as it happens even when the episode duration is unbounded."""
    cfg = cartpole_cfg()
    cfg.record_step_results = True
    cfg.task.terminations = {}
    cfg.task = mdp2.compose(cfg.task, tick=replace(stage(2), tracked=True, repeat=True))
    env = MDP2RLEnv(cfg)
    try:
        env.reset()
        actions = torch.zeros(NUM_ENVS, 1, device=env.device)
        env.step(actions)
        assert not env.step_events()["tick"].any()
        env.step(actions)
        assert env.step_events()["tick"].tolist() == [2] * NUM_ENVS
        assert env.episodes_completed == 0
    finally:
        env.close()


def test_verify_capture_finds_python_state_that_the_graph_freezes():
    """The debug check passes a task whose captured steps are exact, and names a stage whose Python-side state the
    graph froze at capture."""
    cfg = cartpole_cfg()
    cfg.verify_capture = 4
    MDP2RLEnv(cfg).close()

    calls = weakref.WeakKeyDictionary()  # Per environment, so that each run of the check counts from zero

    def drifting_reward_weights(env):
        # A Python counter: replayed steps keep the weight it gave at capture.
        calls[env] = calls.get(env, 0) + 1
        env.state.reward_weights.torch.fill_(float(calls[env]))

    cfg.step.insert(cfg.step.index(Step.PHYSICS) + 1, Stage(drifting_reward_weights))
    with pytest.raises(RuntimeError, match=r"Captured step \d+ differs .* at 'rewards'.*stage drifting_reward_weights"):
        MDP2RLEnv(cfg)

    # A reset event with Python-side state: the worlds that reset in captured steps get the value of the capture. Only
    # time-outs end episodes here, after 60 steps, so the check itself must make the worlds reset.
    cfg.task.terminations["cart_out_of_bounds"] = None

    def counted_reset(mask, joint_pos, cache):
        # Counted in the use's cache, which each environment has its own of.
        cache["calls"] = cache.get("calls", 0) + 1
        joint_pos.add_(mask[:, None] * float(cache["calls"]))

    cfg.step = [Step.PHYSICS, Step.EVALUATE, Step.RESET, Step.OBSERVE]
    cfg.task.events["counted_reset"] = mdp2.Event(
        mdp2.Term(torch=counted_reset), outputs={"joint_pos": robot.joint_pos}
    )
    with pytest.raises(RuntimeError, match=r"Captured step \d+ differs.*events.counted_reset"):
        MDP2RLEnv(cfg)


def test_joint_accelerations_start_from_the_reset_velocities():
    """The first acceleration of an episode differences the velocities against the ones the reset gave, not against
    those the last episode ended with: resets pass joint velocities through the asset, which keeps them."""
    cfg = cartpole_cfg()
    cfg.decimation = 1  # One physics step per control step, so the acceleration is the step's finite difference
    cfg.task.terminations["time_out"] = mdp2.TimeLimit(episode_length_s=0.05)
    env = MDP2RLEnv(cfg)
    try:
        env.reset()
        joint_vel = env.scene_data.data("robot", "joint_vel").torch
        joint_acc = env.scene_data.data("robot", "joint_acc").torch
        previous, reset = joint_vel.clone(), torch.zeros(NUM_ENVS, dtype=torch.bool, device=env.device)
        first_steps = 0
        for _ in range(14):
            _, _, terminated, truncated, _ = env.step(torch.ones(NUM_ENVS, 1, device=env.device))
            started = reset & ~(terminated | truncated)
            expected = (joint_vel - previous) / env.step_dt
            torch.testing.assert_close(joint_acc[started], expected[started], rtol=1e-4, atol=1e-2)
            first_steps += int(started.sum())
            reset, previous = terminated | truncated, joint_vel.clone()
        assert env.is_captured and first_steps > 0
    finally:
        env.close()


def move_reset_carts(env):
    robot_asset = env.scene["robot"]
    joint_pos = robot_asset.data.joint_pos.torch.clone()
    joint_pos[:, 0] = 0.3
    robot_asset.write_joint_position_to_sim_mask(position=joint_pos, env_mask=wp.from_torch(env.transition.done.torch))


cart_offset = mdp2.Term(torch=lambda body_link_pose_w: body_link_pose_w[:, 1, 0] - body_link_pose_w[:, 0, 0])
"""The cart's position along the rail, from the body poses."""


def test_stages_that_write_the_scene_are_seen_by_later_work():
    """A stage after the resets that moves the reset carts through the robot is seen by the observations of the same
    step, which read the body poses: the step recomputes the kinematics after the stage."""
    cfg = cartpole_cfg()
    cfg.task.terminations["time_out"] = mdp2.TimeLimit(episode_length_s=0.05)
    cfg.task.observations["policy"]["cart_offset"] = mdp2.Observation(
        cart_offset, inputs={"body_link_pose_w": robot.body_link_pose_w}
    )
    cfg.reset_step.append(Stage(move_reset_carts))
    env = MDP2RLEnv(cfg)
    try:
        env.reset()
        restarted = 0
        for _ in range(8):
            observations, _, terminated, truncated, _ = env.step(torch.zeros(NUM_ENVS, 1, device=env.device))
            ended = terminated | truncated
            torch.testing.assert_close(
                observations["policy"][ended, -1], torch.full_like(observations["policy"][ended, -1], 0.3)
            )
            restarted += int(ended.sum())
        assert env.is_captured and restarted > 0
    finally:
        env.close()


def test_cameras_render_in_the_captured_step_and_the_budget_records_episodes(tmp_path, monkeypatch):
    """Camera images are observed and rendered by every replayed step, also with two cameras, and an episode budget
    records each episode, then stops the worlds. A concatenated group with a shape observes a channel-first image with
    its history as one stack of the camera's last two frames, scaled and shifted; play mode keeps the shape. Loggers
    read images of cameras, which render when read, and videos record cameras, which render every step."""
    cfg = cartpole_cfg()
    # The Cartpole has no geometry to render, so the camera watches a cube fall in front of it.
    cfg.scene.cube = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Cube",
        spawn=sim_utils.CuboidCfg(
            size=(0.2, 0.2, 0.2), rigid_props=sim_utils.UsdPhysicsRigidBodyCfg(), mass_props=sim_utils.MassCfg(mass=1.0)
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, 1.2)),
    )
    cfg.scene.camera = CameraCfg(
        prim_path="{ENV_REGEX_NS}/Camera",
        offset=CameraCfg.OffsetCfg(pos=(0.0, -1.0, 1.0), rot=(0.0, 0.0, 0.7071, 0.7071), convention="world"),
        data_types=["rgb"],
        width=96,
        height=64,
        spawn=sim_utils.PinholeCameraCfg(focal_length=2.0, horizontal_aperture=2.0, clipping_range=(0.01, 20.0)),
        renderer_cfg=NewtonWarpRendererCfg(),
    )
    # New episodes start with the cube back at the top.
    cube = mdp2.Entity("cube")
    cfg.task.events["reset_cube"] = mdp2.Event(
        mdp.reset_root_state_uniform,
        inputs={
            "default_root_pose": cube.default_root_pose,
            "default_root_vel": cube.default_root_vel,
            "env_origins": mdp2.Entity("scene").env_origins,
        },
        outputs={"root_link_pose_w": cube.root_link_pose_w, "root_com_vel_w": cube.root_com_vel_w},
        params={"pose_range": ((0.0, 0.0),) * 6, "velocity_range": ((0.0, 0.0),) * 6},
    )
    # A second camera, watching from the other side; cameras share their renderer.
    cfg.scene.camera_back = cfg.scene.camera.replace(
        prim_path="{ENV_REGEX_NS}/CameraBack",
        offset=CameraCfg.OffsetCfg(pos=(0.0, 1.0, 1.0), rot=(0.0, 0.0, -0.7071, 0.7071), convention="world"),
    )
    cfg.task.observations["cameras"] = mdp2.ObservationGroup(
        terms={
            name: mdp2.Observation(mdp.image_rgb, inputs={"image": mdp2.Entity(camera).rgb})
            for name, camera in (("rgb", "camera"), ("rgb_back", "camera_back"))
        },
        concatenate=False,
    )
    stacked_rgb = mdp2.Observation(
        mdp.image_rgb,
        inputs={"image": mdp2.Entity("camera").rgb},
        params={"mean": (0.5, 0.5, 0.5)},
        history_length=2,
    )
    cfg.task.observations["image"] = mdp2.ObservationGroup(terms={"rgb": stacked_rgb}, shape=(6, 64, 96))
    played = cfg.copy()
    played.play_mode()
    assert played.task.observations["image"].shape == (6, 64, 96)
    # Indexing with a 1-dimensional tensor, as a 0-dimensional one would be read on the host in the graph.
    cart_x = mdp2.Term(torch=lambda joint_pos, joint_ids: joint_pos[:, joint_ids][:, 0])
    cfg.task.quantities["cart_x"] = mdp2.Quantity(
        cart_x, inputs={"joint_pos": robot.joint_pos, "joint_ids": cart}, record=True
    )
    # Cameras that never render would observe stale images. Cameras that no term reads do not render.
    cfg.step = [Step.PHYSICS, Step.EVALUATE, Step.RESET, Step.OBSERVE]
    with pytest.raises(ValueError, match="must hold Step.RENDER"):
        MDP2RLEnv(cfg)
    unread = replace(cfg, task=replace(cfg.task, observations={"policy": cfg.task.observations["policy"]}))
    MDP2RLEnv(unread).close()
    # The cameras render after the resets, so the other terms would see the last step's images.
    image_sum = mdp2.Term(torch=lambda image: image.float().sum(dim=(1, 2, 3)))
    reward = mdp2.Reward(image_sum, inputs={"image": mdp2.Entity("camera").rgb})
    with pytest.raises(ValueError, match="only observations and external actions may read cameras"):
        MDP2RLEnv(replace(cfg, task=replace(cfg.task, rewards={**cfg.task.rewards, "image": reward})))
    cfg.step = [Step.PHYSICS, Step.EVALUATE, Step.RESET, Step.RENDER, Step.OBSERVE]
    # Images and videos of cameras that no observation reads.
    logged = replace(
        cfg,
        task=unread.task,
        images={"back": ImageViewCfg(source="camera_back", envs=(0, 1))},
        image_interval=4,
        video_recorders=[VideoRecorderCfg(source="sensor:camera", video_length=3, output_dir=str(tmp_path))],
    )
    # A clip that keeps the frames it is given stands in for moviepy, an optional extra.
    clips = []

    class Clip:
        def __init__(self, frames, fps):
            clips.append(frames)

        def write_videofile(self, path, **kwargs):
            pass

    monkeypatch.setitem(sys.modules, "moviepy.video.io.ImageSequenceClip", SimpleNamespace(ImageSequenceClip=Clip))
    env = MDP2RLEnv(logged)
    try:
        env.reset()
        frames = []
        for _ in range(4):
            env.step(torch.zeros(NUM_ENVS, 1, device=env.device))
            frames.append(env.scene.sensors["camera"].data.output["rgb"].torch.clone())
        assert all(not torch.equal(before, after) for before, after in zip(frames, frames[1:]))
        assert len(clips) == 1 and len(clips[0]) == 3
        assert not np.array_equal(clips[0][0], clips[0][-1])
        image = env.read_images()["back"]
        back = env.scene.sensors["camera_back"].data.output["rgb"].torch
        assert image.dtype == torch.uint8 and image.amax() > 0
        torch.testing.assert_close(image, torch.cat([back[0], back[1]])[..., :3])
        # Images render once every image_interval control steps.
        assert env.read_images() == {}
        for _ in range(4):
            env.step(torch.zeros(NUM_ENVS, 1, device=env.device))
        assert env.read_images().keys() == {"back"}
    finally:
        env.close()
    # An external action may read a camera, such as an agent that acts on images: it sees the frames of the last
    # step. This one never has a result, so the caller's actions stay.
    seen = []
    agent = mdp2.ExternalTerm(
        compute=lambda image: seen.append(image),
        shape=("worlds", 0),
        on_missing=mdp2.OnMissing.HOLD,
        executor=mdp2.Executor.INLINE,
    )
    cfg.task.actions["agent"] = mdp2.Action(
        agent, inputs={"image": mdp2.Entity("camera").rgb}, outputs={"cart": mdp2.actions.joint_effort}
    )
    budget = NUM_ENVS + 4
    cfg.episode_budget = budget
    env = MDP2RLEnv(cfg)
    try:
        assert env.single_observation_space["cameras"]["rgb"].shape == (3, 64, 96)
        assert env.single_observation_space["image"].shape == (6, 64, 96)
        observations, _ = env.reset()
        assert observations["cameras"]["rgb"].shape == (NUM_ENVS, 3, 64, 96)
        assert observations["cameras"]["rgb"].dtype == torch.float32
        first = {name: image.clone() for name, image in observations["cameras"].items()}
        images, frames = [], []
        for step in range(13):
            rendered = env.scene.sensors["camera"].data.output["rgb"].torch.clone()
            observations, *_ = env.step(torch.zeros(NUM_ENVS, 1, device=env.device))
            assert torch.equal(seen[-1], rendered)
            if step >= 9:
                images.append({name: image.clone() for name, image in observations["cameras"].items()})
                frames.append(env.scene.sensors["camera"].data.output["rgb"].torch.permute(0, 3, 1, 2) / 255.0 - 0.5)
        assert env.is_captured and env.num_graphs == 1
        stacked = observations["image"]
        assert stacked.shape == (NUM_ENVS, 6, 64, 96) and stacked.dtype == torch.float32
        # Oldest first: the frame of the step before, then this step's, which differ as the cube falls.
        torch.testing.assert_close(stacked[:, :3], frames[-2])
        torch.testing.assert_close(stacked[:, 3:], frames[-1])
        for name in ("rgb", "rgb_back"):
            # The cube falls by pixels per step by then, so every replayed step renders a new image.
            assert all(not torch.equal(before[name], after[name]) for before, after in zip(images, images[1:]))
            # Lit: a stale render graph draws the geometry black.
            assert images[-1][name].amax(dim=1).min() > 0

        # Push every cart out of its bounds until the budget is spent. New episodes start with their own images.
        ended, restarts = [], 0
        while env.episodes_completed < budget:
            observations, _, terminated, truncated, _ = env.step(torch.ones(NUM_ENVS, 1, device=env.device))
            ended.append(int((terminated | truncated).sum()))
            restarted = env.episode_length_buf == 0
            restarts += int(restarted.sum())
            for name, image in observations["cameras"].items():
                torch.testing.assert_close(image[restarted], first[name][restarted])
        records = env.episode_records()
        assert restarts > 0 and sum(ended) == budget and len(records["world"]) == budget
        # Every world ran an episode, the first worlds to end a second one, and none ended a third.
        episodes = torch.bincount(records["world"].long(), minlength=NUM_ENVS)
        assert episodes.min() == 1 and episodes.sum() == budget
        assert records["termination/cart_out_of_bounds"].sum() + records["truncated"].sum() == budget
        # Recorded values are those of the episode's last step, before its reset: out of bounds where it terminated.
        out_of_bounds = records["cart_x"].abs() > 1.5
        assert torch.equal(out_of_bounds, records["terminated"].bool())
        for _ in range(env.max_episode_length):
            _, _, terminated, truncated, _ = env.step(torch.ones(NUM_ENVS, 1, device=env.device))
            assert not (terminated | truncated).any()
        assert env.episodes_completed == budget
    finally:
        env.close()


def test_play_mode_removes_observation_noise_and_keeps_each_group():
    """Play mode drops observation noise, in concatenated groups and in groups of a tensor per term alike, including
    noise that a config class group sets after initialization."""
    cfg = cartpole_cfg()
    noise = mdp2.UniformNoise(-0.1, 0.1)
    noisy = mdp2.Observation(mdp.joint_pos, inputs={"joint_pos": robot.joint_pos}, noise=noise)
    cfg.task.observations["separate"] = mdp2.ObservationGroup(terms={"joint_pos": noisy}, concatenate=False)

    @configclass
    class Declared(mdp2.ObservationGroup):
        joint_pos = mdp.joint_pos_rel(robot)

        def __post_init__(self):
            self.joint_pos.noise = noise

    cfg.task.observations["declared"] = Declared()
    assert cfg.task.observations["declared"].joint_pos.noise is not None
    cfg.play_mode()
    assert isinstance(cfg.task.observations["declared"], Declared)
    observations = cfg.task.to_task_cfg().observations
    for group, concatenate in (("policy", True), ("separate", False), ("declared", True)):
        terms, concatenated = group_terms(observations[group])
        assert concatenated is concatenate
        assert terms and all(use.noise is None for use in terms.values() if use is not None)


def _select_second_variant(mask, mesh_variant_ids):
    mesh_variant_ids.masked_fill_(mask, 1)


def _double_masses(mask, cube):
    masses = cube.data.body_mass.torch * 2.0
    cube.set_masses_mask(masses=masses, env_mask=wp.from_torch(mask))


def test_reset_events_change_the_properties_of_the_mesh_variants_they_select():
    """A reset event that selects mesh variants, and one after it that changes the masses of the selected variants,
    run inside the step's graph: the last commit takes only the fields written after the inferred one, so it does
    not select the variants again, which would reload their masses."""
    cfg = cartpole_cfg()
    # MuJoCo Warp selects body variants with Newton's contacts only.
    cfg.sim.physics.solver_cfg = MJWarpSolverCfg(use_mujoco_contacts=False)
    cuboid = sim_utils.CuboidCfg(
        size=(0.1, 0.1, 0.1),
        rigid_props=sim_utils.UsdPhysicsRigidBodyCfg(),
        collision_props=sim_utils.UsdPhysicsCollisionCfg(),
        mass_props=sim_utils.MassCfg(mass=1.0),
    )
    heavy = cuboid.replace(size=(0.2, 0.2, 0.2), mass_props=sim_utils.MassCfg(mass=8.0))
    cfg.scene.cube = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Cube",
        spawn=sim_utils.MultiAssetSpawnerCfg(assets_cfg=[cuboid, heavy], static=False),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, 1.2)),
    )
    cube = mdp2.Entity("cube")
    select = mdp2.Event(mdp2.Term(torch=_select_second_variant), outputs={"mesh_variant_ids": cube.mesh_variant_ids})
    # Taking the cube, whose variants the first event wrote, commits them first.
    double = mdp2.Event(mdp2.Term(torch=_double_masses), inputs={"cube": cube})
    cfg.task.events = {**cfg.task.events, "select": select, "double": double}
    env = MDP2RLEnv(cfg)
    try:
        assert cube.mesh_variant_ids not in env.mdp.final_reset_writes
        env.reset()
        for _ in range(env.max_episode_length + 1):  # Past the time-out of every world
            env.step(torch.zeros(NUM_ENVS, 1, device=env.device))
        assert env.is_captured and env.num_graphs == 1
        asset = env.scene["cube"]
        assert (asset.mesh_variant_ids.torch == 1).all()
        torch.testing.assert_close(asset.data.body_mass.torch[:, 0], torch.full((NUM_ENVS,), 16.0, device=env.device))

        # A commit selects the variants of the masked worlds only.
        env.scene_data.data("cube", "mesh_variant_ids").torch.fill_(0)
        mask = torch.zeros(NUM_ENVS, dtype=torch.bool, device=env.device)
        mask[0] = True
        env.scene_data.commit(wp.from_torch(mask), [cube.mesh_variant_ids])
        expected = torch.full((NUM_ENVS,), 16.0, device=env.device)
        expected[0] = 1.0
        torch.testing.assert_close(asset.data.body_mass.torch[:, 0], expected)
    finally:
        env.close()


@wp.func
def _raise_cube(
    world: int,
    env_origins: wp.array(dtype=wp.vec3f),
    root_link_pose_w: wp.array(dtype=wp.transformf),
    root_com_vel_w: wp.array(dtype=wp.spatial_vectorf),
):
    root_link_pose_w[world] = wp.transformf(env_origins[world] + wp.vec3f(1.5, 0.0, 2.0), wp.quat_identity())
    root_com_vel_w[world] = wp.spatial_vectorf()


def _with_falling_cube(cfg: MDP2RLEnvCfg) -> mdp2.Event:
    """Add a cube to the scene, and return an event that raises it 2 m above the origin of each world, at rest."""
    cfg.scene.cube = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Cube",
        spawn=sim_utils.CuboidCfg(
            size=(0.1, 0.1, 0.1),
            rigid_props=sim_utils.UsdPhysicsRigidBodyCfg(),
            collision_props=sim_utils.UsdPhysicsCollisionCfg(),
            mass_props=sim_utils.MassCfg(mass=1.0),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(1.5, 0.0, 2.0)),
    )
    cube, scene = mdp2.Entity("cube"), mdp2.Entity("scene")
    return mdp2.Event(
        mdp2.Term(warp=_raise_cube),
        inputs={"env_origins": scene.env_origins},
        outputs={"root_link_pose_w": cube.root_link_pose_w, "root_com_vel_w": cube.root_com_vel_w},
    )


def test_reset_state_generators_step_the_physics_and_the_env_still_captures_its_step():
    """A generator that steps the physics after its reset harvests the states after the steps, such as a cube that
    falls for 0.1 s, and the environment then captures its step as before."""
    cfg = cartpole_cfg()
    raise_cube = _with_falling_cube(cfg)
    cube, scene = mdp2.Entity("cube"), mdp2.Entity("scene")
    outputs = {"pose": cube.root_link_pose_w, "vel": cube.root_com_vel_w}
    steps = 6  # 0.1 s
    source = mdp.FromTask(mdp2.TaskCfg(events={"raise": raise_cube}), num_states=4, steps=steps)
    reset = mdp2.Event(
        mdp.reset_to_states,
        inputs={"terminated": mdp2.terminated, "time_out": mdp2.time_out, "env_origins": scene.env_origins},
        outputs=outputs,
        params={"source": source, "shared": True},
    )
    cfg.task.events = {**cfg.task.events, "cube": reset}
    env = MDP2RLEnv(cfg)
    try:
        states = mdp.get_reset_states(env.state, "events.cube").states
        fall = steps * env.step_dt
        expected = torch.tensor([1.5, 0.0, 2.0 - 0.5 * 9.81 * fall**2], device=env.device)
        torch.testing.assert_close(states["pose"][:, :3], expected.expand(4, 3), atol=5e-3, rtol=0)
        torch.testing.assert_close(
            states["vel"][:, 2], torch.full((4,), -9.81 * fall, device=env.device), atol=0.02, rtol=0
        )

        env.reset()
        for _ in range(3):
            env.step(torch.zeros(NUM_ENVS, 1, device=env.device))
        assert env.is_captured and env.num_graphs == 1
    finally:
        env.close()


def test_reset_state_generators_replay_their_rolls_as_graphs():
    """From its second roll on, a generator replays its proposal and its steps as CUDA graphs, which propose the states
    that its eager first roll did: the cube falls as far each time."""
    cfg = cartpole_cfg()
    task = mdp2.TaskCfg(events={"raise": _with_falling_cube(cfg)})
    env = MDP2RLEnv(cfg)
    try:
        generator = mdp.StateGenerator(task, env.scene_data, env.device, steps=6)
        poses = []
        for _ in range(3):
            assert generator.roll().all()
            poses.append(env.scene["cube"].data.root_link_pose_w.torch.clone())
        assert generator.is_captured
        # The next capture must not depend on cyclic collection of the previous generator.
        reference = weakref.ref(generator)
        del generator
        assert reference() is None
        torch.testing.assert_close(poses[1], poses[0], atol=1e-5, rtol=0)
        torch.testing.assert_close(poses[2], poses[0], atol=1e-5, rtol=0)
        assert (poses[0][:, 2] < 2.0 - 0.04).all()  # It fell.
    finally:
        env.close()


@pytest.mark.skipif(importlib.util.find_spec("optix") is None, reason="needs the optix extra")
def test_optix_cameras_render_between_the_graphs_of_a_step():
    """OptiX refits its acceleration structures on the host, so its cameras render between two graphs, and every
    replayed step still renders a new image."""
    cfg = cartpole_cfg()
    cfg.scene.cube = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Cube",
        spawn=sim_utils.CuboidCfg(
            size=(0.2, 0.2, 0.2), rigid_props=sim_utils.UsdPhysicsRigidBodyCfg(), mass_props=sim_utils.MassCfg(mass=1.0)
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, 1.2)),
    )
    cfg.scene.camera = CameraCfg(
        prim_path="{ENV_REGEX_NS}/Camera",
        offset=CameraCfg.OffsetCfg(pos=(0.0, -1.0, 1.0), rot=(0.0, 0.0, 0.7071, 0.7071), convention="world"),
        data_types=["rgb"],
        width=96,
        height=64,
        spawn=sim_utils.PinholeCameraCfg(focal_length=2.0, horizontal_aperture=2.0, clipping_range=(0.01, 20.0)),
        renderer_cfg=NewtonOptixRendererCfg(),
    )
    image = mdp2.Observation(mdp.image_rgb, inputs={"image": mdp2.Entity("camera").rgb})
    cfg.task.observations["cameras"] = mdp2.ObservationGroup(terms={"rgb": image}, concatenate=False)
    env = MDP2RLEnv(cfg)
    try:
        env.reset()
        images = []
        for step in range(10):
            observations, *_ = env.step(torch.zeros(NUM_ENVS, 1, device=env.device))
            if step >= 6:
                images.append(observations["cameras"]["rgb"].clone())
        assert env.is_captured and env.num_graphs == 2
        assert all(not torch.equal(before, after) for before, after in zip(images, images[1:]))
    finally:
        env.close()


lifetime_steps = mdp2.Term(
    torch=mdp2.Implementation(compute=lambda steps: steps.clone(), update=lambda steps: steps.add_(1.0)),
    state={"steps": mdp2.State(persistent=True)},
)
"""Steps since the start, across episodes."""


def test_update_task_keeps_the_state_of_the_uses_both_tasks_have():
    """Replacing the task on a running environment keeps the state, random streams, and tuned values of the uses
    that both tasks have, takes the other weights from the new task, truncates the episodes, and replays the new
    task's step as a graph. Without truncating, the episodes go on with the reward sums of the rewards both have."""
    cfg = cartpole_cfg()
    cfg.task.quantities = {"lifetime": mdp2.Quantity(lifetime_steps)}
    alive = replace(cfg.task.rewards["alive"], weight=mdp2.Tunable(1.0))
    cfg.task = replace(cfg.task, rewards={**cfg.task.rewards, "alive": alive})
    env = MDP2RLEnv(cfg)
    try:
        env.reset()
        actions = torch.zeros(NUM_ENVS, 1, device=env.device)
        for _ in range(3):
            env.step(actions)
        assert env.is_captured and env.num_graphs == 1
        env.tune("rewards.alive.weight", 7.0, at="step")
        streams = {name: env.state.rng.torch[row].clone() for row, name in enumerate(env.mdp.streams)}

        task = replace(
            cfg.task,
            rewards={
                **cfg.task.rewards,
                "terminating": replace(cfg.task.rewards["terminating"], weight=-5.0),
                "upright": mdp2.Reward(mdp.is_alive, inputs={"terminated": mdp2.terminated}),
            },
        )
        env.update_task(task)
        rewards = [op.name for op in env.mdp.ops[mdp2.Phase.REWARDS]]
        lifetime = env.state.arrays[mdp2.term_state("quantities.lifetime", "steps")].torch
        assert (lifetime == 3.0).all() and (env.episode_length_buf == 0).all()
        weights = env.state.reward_weights.torch
        assert (weights[:, rewards.index("rewards.alive")] == 7.0).all()  # Tuned: kept
        assert (weights[:, rewards.index("rewards.terminating")] == -5.0).all()  # Edited: the new task's
        assert weights[:, rewards.index("rewards.upright")].tolist() == [1.0] * NUM_ENVS
        for name, values in streams.items():
            # The reset that truncated the episodes advanced every stream once.
            rng.advance(values[None])
            assert torch.equal(env.state.rng.torch[env.mdp.streams.index(name)], values), name

        _, _, _, _, extras = env.step(actions)
        env.step(actions)
        assert env.is_captured and env.num_graphs == 1 and "Episode_Reward/upright" in extras["log"]
        assert (lifetime == 5.0).all()

        sums = env.step_buffers()["episode_rewards"].clone()
        env.update_task(cfg.task, truncate=False)
        kept = [rewards.index(op.name) for op in env.mdp.ops[mdp2.Phase.REWARDS]]
        assert (env.episode_length_buf == 2).all()
        assert torch.equal(env.step_buffers()["episode_rewards"], sums[kept])
    finally:
        env.close()


def test_env_without_rl_config_updates_its_task_without_truncating():
    """An MDP2Env, whose config has no episode budget, updates its task without truncating: the episodes go on."""
    rl = cartpole_cfg()
    cfg = MDP2EnvCfg(
        sim=rl.sim, scene=rl.scene, task=rl.task, decimation=rl.decimation, backend=rl.backend, seed=rl.seed
    )
    env = MDP2Env(cfg)
    try:
        env.reset()
        for _ in range(2):
            env.step(torch.zeros(NUM_ENVS, 1, device=env.device))
        env.update_task(cfg.task, truncate=False)
        assert (env.state.episode_length.torch == 2).all()
    finally:
        env.close()


def test_delayed_actuators_run_in_captured_steps():
    """Delayed actuators, which Newton runs natively, replay in the step's graph: the cart follows changing actions
    as it does stepping eagerly."""
    velocities = []
    for capture in (True, False):
        cfg = cartpole_cfg()
        cfg.capture = capture
        delayed_cart(cfg)
        env = MDP2RLEnv(cfg)
        try:
            env.reset(seed=0)
            for step in range(6):
                env.step(torch.full((NUM_ENVS, 1), (-1.0) ** step, device=env.device))
                velocities.append(env.scene["robot"].data.joint_vel.torch[:, 0].clone())
            assert env.is_captured == capture
        finally:
            env.close()
    torch.testing.assert_close(torch.stack(velocities[:6]), torch.stack(velocities[6:]))
    assert torch.stack(velocities).abs().amax() > 0.0


@pytest.mark.parametrize("newton_actuators", [True, False], ids=["newton", "isaaclab"])
def test_reset_gains_reach_where_each_group_keeps_them_in_the_worlds_that_reset(newton_actuators):
    """Reset gains reach the solver's joint gains of the implicit pole, and the explicit cart's own gains, in Newton's
    drive or in the Isaac Lab model, in the worlds that reset only."""
    cfg = cartpole_cfg()
    cfg.sim.use_newton_actuators = newton_actuators
    cfg.scene.robot.actuators["cart"] = IdealPDActuatorCfg(
        joint_names_expr=["slider_to_cart"], joint_effort_limit=400.0, stiffness=0.0, damping=10.0
    )
    cfg.task.events["gains"] = mdp2.Event(
        mdp.randomize_actuator_gains,
        mode=mdp2.EventMode.RESET,
        inputs={"asset": robot, "joint_ids": joints},
        params={"stiffness_distribution_params": (2.0, 3.0), "damping_distribution_params": (4.0, 5.0)},
    )
    cfg.verify_capture = 10
    env = MDP2RLEnv(cfg)
    try:
        env.reset(seed=0)
        asset = env.scene["robot"]

        def gains() -> torch.Tensor:
            if newton_actuators:
                cart = [read_group_parameter(asset.actuators, "cart", "drive", attr)[:, 0] for attr in ("kp", "kd")]
            else:
                cart = [asset.actuators["cart"].stiffness[:, 0], asset.actuators["cart"].damping[:, 0]]
            pole = [asset.data.joint_stiffness.torch[:, 1], asset.data.joint_damping.torch[:, 1]]
            return torch.stack(cart + pole, -1).clone()

        # The first step runs eagerly and the second captures; the reset below runs in a replayed step.
        for _ in range(2):
            env.step(torch.zeros(NUM_ENVS, 1, device=env.device))
        before = gains()
        assert ((before[:, ::2] >= 2.0) & (before[:, ::2] <= 3.0)).all()
        assert ((before[:, 1::2] >= 4.0) & (before[:, 1::2] <= 5.0)).all()
        joint_pos = asset.data.joint_pos.torch.clone()
        joint_pos[0, 0] = 2.0
        asset.write_joint_position_to_sim_index(position=joint_pos[:1], env_ids=[0])
        env.step(torch.zeros(NUM_ENVS, 1, device=env.device))
        assert env.is_captured and env.num_graphs == 1
        changed = gains() != before
        assert changed[0].all() and not changed[1:].any()
    finally:
        env.close()


def test_physics_that_cannot_capture_its_step_steps_between_the_graphs(monkeypatch):
    """A physics backend that cannot capture its step steps eagerly, between the graphs of the MDP, which the backend
    still records with its own capture."""
    cfg = cartpole_cfg()
    env = MDP2RLEnv(cfg)
    try:
        manager = env.sim.backend_manager
        captures = []
        capture = manager.capture
        monkeypatch.setattr(manager, "supports_step_capture", lambda: False)
        monkeypatch.setattr(manager, "capture", lambda fn: captures.append(fn) or capture(fn))
        env._work = env._step_work()
        env.reset()
        actions = torch.ones(NUM_ENVS, 1, device=env.device)
        joint_pos = env.scene["robot"].data.joint_pos.torch
        start = joint_pos.clone()
        for _ in range(3):
            env.step(actions)
        # The physics steps eagerly, and the rest of the step replays as one graph after it.
        assert env.is_captured and env.num_graphs == 1 and len(captures) == 1
        assert (joint_pos[:, 0] != start[:, 0]).all()  # The cart moved
    finally:
        env.close()


def test_replayed_steps_do_the_host_work_of_their_physics_steps():
    """Replayed steps count their physics steps and advance the simulation time, as stepping eagerly does."""
    env = MDP2RLEnv(cartpole_cfg())
    try:
        env.reset()
        steps, time = env.sim.get_physics_step_count(), env.sim.backend_manager.get_simulation_time()
        for _ in range(5):
            env.step(torch.zeros(NUM_ENVS, 1, device=env.device))
        assert env.is_captured and env.num_graphs == 1
        assert env.sim.get_physics_step_count() - steps == 5 * env.cfg.decimation
        assert env.sim.backend_manager.get_simulation_time() - time == pytest.approx(5 * env.step_dt)
    finally:
        env.close()


def push_pole_torch(mask, joint_vel, joint_ids):
    joint_vel[:, joint_ids.long()] += 5.0 * mask[:, None]


def test_tunables_switches_stages_variations_and_control_actions_run_in_the_captured_step():
    """A task with a tunable weight, a switched reward, a variation, an action at the control rate, and a sequence
    whose second task pushes the pole when it starts, steps alike captured and uncaptured; the solver sees the push,
    and tunings change replayed steps."""
    cfg = cartpole_cfg()
    task = cfg.task
    task = replace(
        task,
        actions={"joint_effort": replace(task.actions["joint_effort"], rate=mdp2.ActionRate.CONTROL)},
        rewards={
            **task.rewards,
            "alive": replace(task.rewards["alive"], weight=mdp2.Tunable(1.0)),
            "pole_vel": replace(task.rewards["pole_vel"], when=mdp2.Tunable(True)),
        },
    )
    ready = mdp2.Quantity(after_steps, inputs={"episode_length": mdp2.episode_length}, params={"steps": 3})
    push = mdp2.Event(
        mdp2.Term(torch=push_pole_torch),
        inputs={"joint_ids": pole},
        outputs={"joint_vel": robot.joint_vel},
        mode=mdp2.EventMode.START,
    )
    cfg.task = mdp2.compose(
        task,
        mdp.variation("cart_start", robot.joint_pos, cart, mdp.Uniform(-0.1, 0.1)),
        mdp2.TaskCfg(quantities={"ready": ready}),
        mdp2.sequence(
            warm=mdp2.Milestone(mdp2.quantities.ready),
            push=mdp2.TaskCfg(events={"push": push}, done=mdp2.terminated),
        ),
    )
    cfg.task.terminations["cart_out_of_bounds"] = None
    cfg.verify_capture = 10
    env = MDP2RLEnv(cfg)
    try:
        env.reset()
        cart_start = env.state.arrays[mdp2.quantities.cart_start].torch
        actions = torch.zeros(NUM_ENVS, 1, device=env.device)
        pole_vel = env.scene["robot"].data.joint_vel.torch[:, 1]
        for step in range(1, 6):
            _, _, _, _, extras = env.step(actions)
            if step == 2:
                still = pole_vel.abs().max().item()
        # The push task started at the end of step 3, and the solver stepped the pushed pole from step 4.
        assert env.is_captured and still < 2.0 and (pole_vel.abs() > 3.0).all()
        assert ((cart_start >= -0.1) & (cart_start < 0.1)).all() and cart_start.std() > 0
        rewards = [op.name for op in env.mdp.ops[mdp2.Phase.REWARDS]]
        alive, pole_vel_term = rewards.index("rewards.alive"), rewards.index("rewards.pole_vel")
        env.tune("rewards.alive.weight", 0.0, at="step")
        env.tune("rewards.pole_vel.when", False, at="step")
        env.step(actions)
        assert (env.transition.reward_terms.torch[:, alive] == 0.0).all()
        env.step(actions)  # The switch turned off at the end of the step before
        assert (env.transition.reward_terms.torch[:, pole_vel_term] == 0.0).all()
        assert env.state.revision.torch.tolist() == [2] * NUM_ENVS
    finally:
        env.close()


def test_external_terms_hold_inside_the_graph_wait_between_graphs_and_post_to_the_step():
    """A holding external term adds no graph to the captured step and a waiting one splits it; a function that a worker
    posts runs where the next step starts, in the thread that steps; closing the environment stops the workers."""
    posted = []

    def double(joint_pos, post):
        asked = env.common_step_counter
        post(lambda env: posted.append((asked, env.common_step_counter, threading.current_thread())))
        return 2.0 * joint_pos

    graphs = {}
    for missing in (mdp2.OnMissing.HOLD, mdp2.OnMissing.WAIT):
        cfg = cartpole_cfg()
        term = mdp2.ExternalTerm(compute=double, shape=("worlds", "joints"), on_missing=missing)
        cfg.task.observations["model"] = {"double": mdp2.Observation(term, inputs={"joint_pos": robot.joint_pos})}
        env = MDP2RLEnv(cfg)
        try:
            env.reset()
            joint_pos = env.scene["robot"].data.joint_pos.torch
            for _ in range(4):
                observations, *_ = env.step(torch.ones(NUM_ENVS, 1, device=env.device))
                if missing is mdp2.OnMissing.WAIT:
                    # The observation is of the state that the replayed step reached.
                    assert torch.equal(observations["model"], 2.0 * joint_pos)
            assert env.is_captured
            graphs[missing] = env.num_graphs
            (worker,) = env._external
        finally:
            env.close()
        assert not worker._thread.is_alive()
    assert graphs == {mdp2.OnMissing.HOLD: 1, mdp2.OnMissing.WAIT: 2}
    assert posted and all(thread is threading.main_thread() for _, _, thread in posted)
    # A waiting term computes within a step, so what it posts there runs in the next one.
    assert [ran - asked for asked, ran, _ in posted[-3:]] == [1, 1, 1]


def test_external_action_waits_before_the_captured_physics():
    """An external action that waits does so where the step starts, so the step stays one graph, and its result is
    the action of that step: the task's action scales it, and it drives the physics."""
    frames = {"count": 0}

    def device(joint_pos):
        frames["count"] += 1
        if frames["count"] % 2:  # Every other poll has no valid frame
            return None
        return torch.full((NUM_ENVS, 1), 0.5, device=joint_pos.device)

    cfg = cartpole_cfg()
    term = mdp2.ExternalTerm(compute=device, shape=("worlds", 0), executor=mdp2.Executor.INLINE)
    cfg.task.actions["teleop"] = mdp2.Action(
        term, inputs={"joint_pos": robot.joint_pos}, outputs={"cart": mdp2.actions.joint_effort}
    )
    env = MDP2RLEnv(cfg)
    try:
        env.reset()
        for _ in range(4):
            env.step(torch.zeros(NUM_ENVS, 1, device=env.device))
        assert env.is_captured and env.num_graphs == 1 and frames["count"] == 8
        assert (env.state.actions.torch == 0.5).all()  # The last action is the device's, as a policy's would be
        assert (env.scene["robot"].data.joint_effort_target.torch[:, 0] == 50.0).all()
        assert (env.scene["robot"].data.joint_vel.torch[:, 0] > 0.0).all()  # The carts are pushed
    finally:
        env.close()


def test_recompose_switches_to_another_scene_and_task_while_stepping(monkeypatch):
    """A config built on a worker takes over mid-episode, also after a switch that failed; one queued for a reset
    waits for the full reset."""
    cfg = cartpole_cfg()
    cfg.record_step_results = True
    cfg.scene.ground = AssetBaseCfg(prim_path="/World/ground", spawn=sim_utils.GroundPlaneCfg())
    # Its first update captures a graph on the worker, which must not record or break the steps of this thread.
    cfg.scene.scanner = RayCasterCfg(
        prim_path="{ENV_REGEX_NS}/Robot/cart",
        pattern_cfg=patterns.GridPatternCfg(resolution=0.5, size=(0.5, 0.5)),
        mesh_prim_paths=["/World/ground"],
    )

    def joint_state(env):
        return torch.cat([env.scene_data.data("robot", field).torch for field in ("joint_pos", "joint_vel")], dim=1)

    started = []  # The environment and joint state that each step of the new config starts from
    edited = copy.copy(cfg)
    edited.step = [Stage(lambda stepped: started.append((stepped, joint_state(stepped))), capturable=False), *cfg.step]
    edited.scene = copy.copy(cfg.scene)
    edited.scene.cube = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Cube",
        spawn=sim_utils.CuboidCfg(
            size=(0.2, 0.2, 0.2),
            rigid_props=sim_utils.UsdPhysicsRigidBodyCfg(),
            mass_props=sim_utils.MassCfg(mass=1.0),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, 3.0)),
    )
    height = mdp2.Reward(
        mdp.base_height_l2,
        inputs={"root_link_pose_w": mdp2.Entity("cube").root_link_pose_w},
        params={"target_height": 0.0},
    )
    edited.task = mdp2.compose(cfg.task, mdp2.TaskCfg(rewards={"height": height}))

    step_work = MDP2RLEnv._step_work

    def fail_to_bind(self):
        if self is env:
            raise RuntimeError("binding failed")
        return step_work(self)

    env = MDP2RLEnv(cfg)
    try:
        actions = torch.zeros(NUM_ENVS, 1, device=env.device)
        env.reset(seed=7)
        deadline = time.monotonic() + 60.0
        with monkeypatch.context() as patch, pytest.raises(RuntimeError, match="binding failed"):
            patch.setattr(MDP2RLEnv, "_step_work", fail_to_bind)
            env.recompose(edited, at="step")
            while time.monotonic() < deadline:
                env.step(actions)
        assert SimulationContext.open_simulations() == (env.sim,)

        env.recompose(edited, at="step")
        env.episode_index.fill_(3)
        while env.cfg is not edited:
            assert time.monotonic() < deadline
            expected, length = joint_state(env), env.episode_length_buf.clone()
            episode = env.episode_index.clone()
            _, _, terminated, truncated, _ = env.step(actions)
        assert SimulationContext.from_stage() is env.sim
        assert started[0][0] is env and torch.equal(started[0][1], expected)
        assert torch.equal(env.episode_length_buf, torch.where(terminated | truncated, 0, length + 1))
        assert torch.equal(env.step_episode_index, episode)
        assert (env.transition.reward_terms.torch[:, -1] > 0.0).all()  # The cube is above the ground

        env.recompose(cfg, at="reset")
        for _ in range(3):
            env.step(actions)
        assert env.cfg is edited
        env.reset()
        assert env.cfg is cfg and "cube" not in env.scene.rigid_objects
        for _ in range(3):
            env.step(actions)
        assert env.num_graphs == 1
    finally:
        env.close()


def test_recompose_keeps_what_the_new_config_starts_differently():
    """A moved object and its new mass take effect, while an unchanged object and the gravity reached go on."""
    cfg = cartpole_cfg()
    cfg.scene.cube = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Cube",
        spawn=sim_utils.CuboidCfg(
            size=(0.2, 0.2, 0.2),
            rigid_props=sim_utils.UsdPhysicsRigidBodyCfg(),
            mass_props=sim_utils.MassCfg(mass=1.0),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, 50.0)),
    )
    cfg.scene.falling = cfg.scene.cube.replace(prim_path="{ENV_REGEX_NS}/Falling")
    cube = mdp2.Entity("cube")
    cfg.task.events["double_mass"] = mdp2.Event(
        mdp.randomize_rigid_body_mass,
        inputs={"asset": cube, "body_ids": cube.bodies(".*")},
        params={"mass_distribution_params": (2.0, 2.0), "operation": "scale"},
    )
    edited = copy.deepcopy(cfg)
    edited.scene.cube.init_state.pos = (0.0, 0.0, 20.0)
    edited.scene.cube.spawn.mass_props.mass = 5.0

    env = MDP2RLEnv(cfg)
    try:
        env.reset()
        env.scene_data.data("scene", "gravity_w").torch[:, 2] = -1.0  # As a curriculum does
        env.scene_data.commit(env._all_envs.warp, [mdp2.FieldSelector("scene", "gravity_w")])
        for _ in range(5):
            env.step(torch.zeros(NUM_ENVS, 1, device=env.device))
        falling = env.scene["falling"].data.root_link_pose_w.torch.clone()

        env.recompose(edited, at="reset")
        env.reset()
        assert (env.scene["cube"].data.root_link_pose_w.torch[:, 2] == 20.0).all()
        assert (env.scene["cube"].data.body_mass.torch == 10.0).all()
        torch.testing.assert_close(env.scene["falling"].data.root_link_pose_w.torch, falling)
        assert (env.scene["cube"].data.GRAVITY_VEC_W.torch[:, 2] == -1.0).all()
    finally:
        env.close()
