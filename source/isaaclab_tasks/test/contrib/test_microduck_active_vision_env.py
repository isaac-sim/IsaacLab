# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The MicroDuck active-vision environment in simulation: a slow task policy over the walking policy, and objects
that the task moves."""

import gymnasium as gym
import pytest
import torch

pytest.importorskip("isaaclab_fovi", reason="needs the fovi extra")
pytest.importorskip("fovi.models.dinov3", reason="The encoder needs the fovi[models] extra.")

import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.app import validate_launch  # noqa: E402
from isaaclab.sim import SimulationContext  # noqa: E402

import isaaclab_tasks  # noqa: F401, E402
from isaaclab_tasks.contrib.active_gaze.microduck import mdp  # noqa: E402
from isaaclab_tasks.utils.parse_cfg import parse_env_cfg  # noqa: E402

TASK = "IsaacContrib-Pursuit-MicroDuck-Fovi"
NUM_ENVS = 8
STEPS = 10


def test_a_step_is_five_walker_steps_that_walk_the_robot_and_slide_the_objects():
    sim_utils.create_new_stage()
    env = None
    try:
        env_cfg = parse_env_cfg(TASK, device="cuda", num_envs=NUM_ENVS)
        env_cfg.seed = 0
        validate_launch(env_cfg, {"visualizer": []})
        env = gym.make(TASK, cfg=env_cfg).unwrapped
        env.reset()
        robot, collection, objects = env.scene["robot"], env.scene["objects"], mdp.scene_objects(env)
        walker = env.action_manager.get_term("walker")
        ran_at = []
        walker.policy.register_forward_hook(lambda *_: ran_at.append(env.sim.get_physics_step_count()))

        # A step of the task policy is five steps of the walking policy, each of four physics steps of 5 ms.
        assert env.step_dt == pytest.approx(0.1)
        assert env.max_episode_length == round(env.cfg.episode_length_s / 0.1)

        start = robot.data.root_pos_w.torch[:, :2].clone()
        heading = robot.data.heading_w.torch.clone()
        forward = torch.zeros(NUM_ENVS, env.action_manager.total_action_dim, device=env.device)
        forward[:, 0] = 1.0
        running = torch.ones(NUM_ENVS, dtype=torch.bool, device=env.device)
        with torch.inference_mode():
            for _ in range(STEPS):
                before, velocity = objects.positions.clone(), objects.velocity.clone()
                begun = env.sim.get_physics_step_count()
                _, _, terminated, truncated, _ = env.step(forward)
                running &= ~(terminated | truncated)
                # The walking policy ran at its own rate within the step, though the physics steps are run several
                # at a time.
                assert ran_at[-5:] == [begun + index * walker.cfg.decimation for index in range(5)]
                assert env.sim.get_physics_step_count() - begun == 5 * walker.cfg.decimation

                # The objects of an episode move along their lanes at their own speeds. They are where the task put
                # them, at rest on the floor: nothing of the physics moves them.
                moving = running[:, None] & objects.present
                assert moving.any() and (velocity[moving].abs() > 0).any()
                slid = objects.positions[..., 0] - before[..., 0]
                torch.testing.assert_close(slid[moving], velocity[moving] * env.step_dt, atol=1e-5, rtol=0)
                simulated = collection.data.body_link_pos_w.torch
                slots = objects.slot[..., None].expand(-1, -1, 2)
                by_kind = objects.positions[..., :2].gather(1, slots)
                here = running[:, None] & objects.present.gather(1, objects.slot)
                torch.testing.assert_close(simulated[..., :2][here], by_kind[here], atol=1e-4, rtol=0)
                assert simulated[..., 2][here].amin() > 0.0

            # The walking policy carries the robot the way the task policy commands, and keeps it up.
            assert running.any()
            moved = robot.data.root_pos_w.torch[:, :2] - start
            along = moved[:, 0] * heading.cos() + moved[:, 1] * heading.sin()
            # A second at a commanded 0.35 m/s, from a standing start.
            assert along[running].amin() > 0.2
            assert not env.termination_manager.get_term("fell_over").any()
    finally:
        if env is not None:
            env.close()
        SimulationContext.clear_instance()
