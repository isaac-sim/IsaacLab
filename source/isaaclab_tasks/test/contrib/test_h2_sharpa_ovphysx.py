# Copyright (c) 2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""H2 Sharpa camera tracking and packing success."""

import math

import gymnasium as gym
import pytest
import torch

from isaaclab.app import launch_simulation
from isaaclab.test.utils import DeviceScope, test_devices

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import parse_env_cfg

_CAMERAS = ("front_camera", "left_wrist_camera", "right_wrist_camera")
_APPLE = "IsaacContrib-Pick-And-Place-Apple-H2-Sharpa"
_PACK = "IsaacContrib-Pack-AGX-Orin-H2-Sharpa"


@pytest.mark.ov
@pytest.mark.parametrize("device", test_devices(DeviceScope.CUDA))
@torch.inference_mode()
def test_h2_sharpa_replicated_tabletop(device: str) -> None:
    """Both arms track a step while the table supports the apple and all cameras return images."""
    cfg = parse_env_cfg(_APPLE, device=device, num_envs=2)
    cfg.seed = 42
    with launch_simulation(cfg, {"device": device, "headless": True}):
        env = gym.make(_APPLE, cfg=cfg)
        try:
            obs, _ = env.reset(seed=42)
            initial = obs["policy"]["robot_policy_joint_pos"].clone()
            wrists = [env.unwrapped.scene[name] for name in ("left_wrist_camera", "right_wrist_camera")]
            initial_positions = [camera.data.pos_w.torch.clone() for camera in wrists]
            robot = env.unwrapped.scene["robot"]
            head_ids, _ = robot.find_joints("head_yaw_joint")
            front = env.unwrapped.scene["front_camera"]
            initial_view = front.data.quat_w_world.torch.clone()
            robot.actuators.target_command.set_position_index(
                value=torch.full((2, 1), 0.2, device=device), joint_ids=head_ids
            )
            target = initial.clone()
            target[:, [0, 7]] += 0.15
            for _ in range(30):
                obs, _, terminated, truncated, _ = env.step(target)
            assert not (terminated | truncated).any()
            delta = obs["policy"]["robot_policy_joint_pos"] - initial
            assert torch.isfinite(delta).all()
            assert (delta[:, [0, 7]] > 0.1).all()
            assert (env.unwrapped.scene["apple"].data.root_pos_w[:, 2] > 1.0).all()
            alignment = (initial_view * front.data.quat_w_world.torch).sum(dim=-1).abs()
            assert (alignment < 0.9999).all()
            for camera, position in zip(wrists, initial_positions, strict=True):
                displacement = torch.linalg.vector_norm(camera.data.pos_w.torch - position, dim=-1)
                assert (displacement > 0.01).all()
            for name in _CAMERAS:
                image = obs["camera_images"][name]
                assert image.shape == (2, 240, 320, 3)
                assert (image.float().flatten(1).std(dim=1) > 1).all()
        finally:
            env.close()


@pytest.mark.ov
@pytest.mark.parametrize("device", test_devices(DeviceScope.CUDA))
@torch.inference_mode()
def test_pack_agx_seating(device: str) -> None:
    """Only a level AGX on the box floor counts as seated, even with a loose lift tolerance."""
    cfg = parse_env_cfg(_PACK, device=device, num_envs=4)
    cfg.scene.front_camera = cfg.scene.left_wrist_camera = cfg.scene.right_wrist_camera = None
    cfg.observations.camera_images = None
    cfg.seed = 0
    with launch_simulation(cfg, {"device": device, "headless": True}):
        env = gym.make(_PACK, cfg=cfg)
        try:
            env.reset(seed=0)
            task = env.unwrapped
            agx = task.scene["agx_orin"]
            box = task.scene["protective_box"]
            term = task.termination_manager.get_term_cfg("task_success")
            pose = torch.cat((box.data.root_pos_w.torch, box.data.root_quat_w.torch), dim=-1)
            pose[:, 2] += 0.1
            agx.write_root_pose_to_sim_index(root_pose=pose)
            for _ in range(term.params["lift_hold_steps"] + term.params["align_hold_steps"]):
                term.func(task, **term.params)
            assert (term.func.phase == 2).all()

            # Release from rest just above the floor and let the contact settle.
            pose[:, 2] = box.data.root_pos_w.torch[:, 2] + 0.006
            agx.write_root_pose_to_sim_index(root_pose=pose)
            agx.write_root_velocity_to_sim_index(root_velocity=torch.zeros((4, 6), device=device))
            for _ in range(60):
                task.sim.step(render=False)
                task.scene.update(cfg.sim.dt)
            settled = agx.data.root_pos_w.torch[:, 2] - box.data.root_pos_w.torch[:, 2]
            assert (settled.abs() < 0.001).all()

            # Replay the measured rim and table heights alongside the supported pose.
            pose[:, 2] = agx.data.root_pos_w.torch[:, 2]
            pose[1, 2] = box.data.root_pos_w.torch[1, 2] + 0.072
            pose[2, 2] = box.data.root_pos_w.torch[2, 2] - 0.01945
            # The fourth device is at floor height, but rolls 0.3 rad about its local X axis.
            pose[3, 3:] = torch.tensor([math.sin(0.15), 0.0, 0.0, math.cos(0.15)], device=device)
            term.params["rotation_tolerance"] = 0.4
            agx.write_root_pose_to_sim_index(root_pose=pose)
            for _ in range(term.params["seat_hold_steps"]):
                term.func(task, **term.params)
            torch.testing.assert_close(term.func.phase, torch.tensor([3, 2, 2, 2], device=device))
        finally:
            env.close()
