# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Scan-driven steering and tiled warehouse navigation."""

import gymnasium as gym
import pytest
import torch

from isaaclab.app import launch_simulation
from isaaclab.test.utils import DeviceScope, test_devices
from isaaclab.utils import validate

from isaaclab_tasks.contrib.navigation.config.primitive_base.policy import GapFollower
from isaaclab_tasks.contrib.navigation.config.primitive_base.warehouse import EXIT_X
from isaaclab_tasks.utils import parse_env_cfg, resolve_task_config


def test_default_navigation_agent_uses_only_the_scan():
    """Train and play must resolve the agent without requiring privileged critic observations."""
    task = "IsaacContrib-Navigation-Lidar"
    library = gym.spec(task).kwargs["default_agent"]
    _, agent_cfg = resolve_task_config(task, f"{library}_cfg_entry_point", overrides=[])
    validate(agent_cfg)
    assert agent_cfg.obs_groups == {"actor": ["policy"], "critic": ["policy"]}


def test_gap_follower_brakes_and_turns_away_from_obstructions():
    """A wall just left or right of the forward ray requires opposite turns across the azimuth seam."""
    scan = torch.full((3, 360), 8.0)
    scan[1, 1:66] = 1.0
    scan[2, -65:] = 1.0
    speed, turn = GapFollower("cpu")(scan).unbind(dim=1)
    assert turn[1] < 0 < turn[2]
    assert turn[0] == 0
    assert (speed[1:] < speed[0]).all()


@pytest.mark.integration
@pytest.mark.rendering
@pytest.mark.ov
@pytest.mark.parametrize("device", test_devices(DeviceScope.CUDA))
def test_warehouse_scan_follows_the_moving_base(device):
    """Check per-robot scans, rewards and resets after a collision or arrival."""
    task = "IsaacContrib-Navigation-Lidar"
    cfg = parse_env_cfg(task, device=device, num_envs=2)
    with launch_simulation(cfg), gym.make(task, cfg=cfg) as env, torch.inference_mode():
        obs, _ = env.reset()
        scene = env.unwrapped.scene
        scan = obs["policy"].clone()
        cloud = scene["lidar"].data
        assert scan.shape == (2, 360)
        # The first pallet faces the base at x=2.6 m. At 10° the beam clears its edge
        # and reaches the striped barrier at x=6.1 m. Behind the robot the aisle is open.
        assert cloud.valid.torch[:, [0, 10]].all()
        assert torch.allclose(cloud.points.torch[:, 0, 0], scan.new_tensor(2.6), atol=0.01)
        assert torch.allclose(cloud.points.torch[:, 10, 0], scan.new_tensor(6.1), atol=0.01)
        assert not cloud.valid.torch[:, 180].any()
        assert not cloud.points.torch[:, 180].isfinite().any()
        assert torch.allclose(scan[:, [0, 90, 180]], scan.new_tensor([2.6, 2.1, 8.0]), atol=0.01)

        controller = GapFollower(device)
        for _ in range(30):
            actions = controller(obs["policy"])
            actions[1] = 0
            obs, reward, _, _, _ = env.step(actions)
        position = scene["robot"].data.root_link_pos_w.torch - scene.env_origins
        assert position[0, 0] > 1.0 and position[0, 1] > 0.2
        assert reward[0] > 0 and reward[1] == 0
        assert obs["policy"][0, 0] > 4.0
        torch.testing.assert_close(obs["policy"][1], scan[1], atol=1e-3, rtol=0)

        # The second base ignores the scan. The first should clear the same pallet.
        straight = scan.new_tensor([1.5, 0.0])
        for _ in range(50):
            actions = controller(obs["policy"])
            actions[1] = straight
            obs, reward, terminated, truncated, _ = env.step(actions)
            if terminated.any():
                break
        assert terminated.tolist() == [False, True] and not truncated.any()
        assert reward[1] < 0
        torch.testing.assert_close(obs["policy"][1], scan[1], atol=1e-3, rtol=0)
        assert scene["robot"].data.root_link_pos_w.torch[0, 0] - scene.env_origins[0, 0] > 3.4

        # Zero speed isolates the terminal rewards. Both reach the line, but only one stays in the aisle.
        robot = scene["robot"]
        at_bay = robot.data.root_link_pose_w.torch.clone()
        at_bay[:, :2] = scene.env_origins[:, :2]
        at_bay[:, 0] += EXIT_X
        at_bay[1, 1] += 2.2
        robot.write_root_pose_to_sim_index(root_pose=at_bay)
        stopped = torch.zeros_like(actions)
        _, reward, terminated, truncated, _ = env.step(stopped)
        assert terminated.all() and not truncated.any()
        assert env.unwrapped.termination_manager.get_term("reached_bay").all()
        torch.testing.assert_close(reward, scan.new_tensor([10.0, -10.0]))

        # The first robot stays at its reset pose. The second arrives exactly at the time limit.
        pose = robot.data.root_link_pose_w.torch.clone()
        pose[1, 0] += EXIT_X
        robot.write_root_pose_to_sim_index(root_pose=pose)
        env.unwrapped.episode_length_buf[1] = env.unwrapped.max_episode_length - 1
        _, reward, terminated, truncated, _ = env.step(stopped)
        assert terminated.tolist() == [False, True] and truncated.tolist() == [False, True]
        assert not reward.any()

        # With the bonus disabled the same two endings keep only the original failure penalty.
        baseline = parse_env_cfg(task, overrides=["env.rewards.arrival.weight=0.0"])
        env.unwrapped.reward_manager.set_term_cfg("arrival", baseline.rewards.arrival)
        robot.write_root_pose_to_sim_index(root_pose=at_bay)
        _, reward, _, _, _ = env.step(stopped)
        torch.testing.assert_close(reward, scan.new_tensor([0.0, -10.0]))
