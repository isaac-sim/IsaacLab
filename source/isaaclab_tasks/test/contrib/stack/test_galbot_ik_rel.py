# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import gymnasium as gym
import pytest
import torch

from isaaclab.app import launch_simulation
from isaaclab.test.utils import DeviceScope, test_devices

from isaaclab_tasks.utils import resolve_task_config


@pytest.mark.ov
@pytest.mark.integration
@pytest.mark.parametrize("device", test_devices(DeviceScope.CUDA))
def test_galbot_left_arm_tracks_relative_translation(device: str) -> None:
    """A forward teleoperation command should move the TCP forward with little lateral drift."""
    task = "IsaacContrib-Stack-Cube-Galbot-Left-Arm-Gripper-Visuomotor-IK-Rel"
    cfg, _ = resolve_task_config(task, "", overrides=[])
    cfg.scene.num_envs = 1
    cfg.seed = 42
    with launch_simulation(cfg, {"visualizer": [], "device": device}):
        with gym.make(task, cfg=cfg) as env, torch.inference_mode():
            env.reset(seed=42)
            robot = env.unwrapped.scene["robot"]
            tcp = robot.find_bodies("left_gripper_tcp_link")[0][0]
            action = torch.zeros((1, 7), device=env.unwrapped.device)
            action[:, -1] = 1.0
            for _ in range(20):
                env.step(action)

            start = robot.data.body_pos_w.torch[0, tcp].clone()
            action[:, 0] = 0.05
            for _ in range(4):
                env.step(action)
            displacement = robot.data.body_pos_w.torch[0, tcp] - start
            assert displacement[0] > 0.02, displacement
            assert displacement[1:].abs().max() < 0.005, displacement

            for name in ("ego_cam", "left_wrist_cam", "right_wrist_cam"):
                output = env.unwrapped.scene[name].data.output
                assert output["rgb"].shape == (1, 256, 256, 3)
                assert output["distance_to_image_plane"].shape == (1, 256, 256, 1)
