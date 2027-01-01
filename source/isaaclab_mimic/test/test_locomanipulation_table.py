# Copyright (c) 2026-2027, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Check G1 table collisions and independent replay of recordings."""

import gymnasium as gym
import pytest
import torch

from isaaclab.app import launch_simulation
from isaaclab.test.utils import DeviceScope, test_devices

import isaaclab_mimic.locomanipulation_sdg.envs  # noqa: F401

from isaaclab_tasks.utils import parse_env_cfg


@pytest.mark.ov
@pytest.mark.parametrize("device", test_devices(DeviceScope.CUDA))
@torch.inference_mode()
def test_replay_contacts_and_relocated_table_support(device) -> None:
    """Reset solver history across recordings and move the collision support with the table."""
    task = "Isaac-G1-SteeringWheel-Locomanipulation"
    cfg = parse_env_cfg(task, device=device, num_envs=1)
    cfg.scene.robot_pov_cam = None
    cfg.observations.policy.robot_pov_cam = None
    cfg.recorders = {}
    with launch_simulation(cfg, {"device": device, "headless": True}):
        env = gym.make(task, cfg=cfg).unwrapped
        try:
            env.reset(seed=42)
            initial = env.scene.get_state(is_relative=True)
            action = env.build_action_vector(
                env.get_left_hand().get_pose()[0],
                env.get_right_hand().get_pose()[0],
                torch.zeros(7, device=device),
                torch.zeros(7, device=device),
                torch.zeros(3, device=device),
            )

            def first_step() -> tuple[torch.Tensor, torch.Tensor]:
                env.sim.reset()
                env.reset_to(initial, is_relative=True)
                env.step(action)
                state = env.scene.get_state(is_relative=True)
                return (
                    state["articulation"]["robot"]["joint_velocity"],
                    state["rigid_object"]["object"]["root_velocity"],
                )

            first = first_step()
            for _ in range(4):
                env.sim.step(visualize=False)
            second = first_step()
            torch.testing.assert_close(first, second)

            fixture = env.get_end_fixture()
            original = fixture.get_pose()
            moved = original.clone()
            moved[0, :2] += moved.new_tensor([4.0, -1.0])
            fixture.set_pose(moved)
            wheel = env.scene["object"]

            def drop_at(pose: torch.Tensor) -> torch.Tensor:
                start = pose.clone()
                start[0, 2] = 0.82
                wheel.write_root_pose_to_sim_index(root_pose=start)
                wheel.write_root_velocity_to_sim_index(root_velocity=start.new_zeros((1, 6)))
                for _ in range(100):
                    env.scene.write_data_to_sim()
                    env.sim.step(visualize=False)
                    env.scene.update(dt=env.physics_dt)
                return wheel.data.root_pos_w.torch[0, 2].clone()

            assert drop_at(env.get_start_fixture().get_pose()) > 0.65
            assert drop_at(moved) > 0.65
            assert drop_at(original) < 0.1
        finally:
            env.close()
