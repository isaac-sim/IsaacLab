# Copyright (c) 2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Reference motion progression across captured reads and partial resets."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch

from isaaclab.managers import CommandManager
from isaaclab.test.utils import DeviceScope, test_devices

from isaaclab_tasks.core.motion_tracking.mdp.commands_cfg import MotionCommandCfg


@pytest.mark.parametrize("device", test_devices(DeviceScope.CUDA))
def test_captured_motion_follows_partial_reset_and_clip_end(tmp_path, device):
    """A policy captured at frame zero must see each environment's current reference."""
    path = tmp_path / "clip.npz"
    zeros = np.zeros((4, 1, 3))
    clip = dict(
        joint_pos=np.arange(4)[:, None],
        joint_vel=np.zeros((4, 1)),
        body_pos_w=zeros,
        body_quat_w=np.tile([0, 0, 0, 1], (4, 1, 1)),
        body_lin_vel_w=zeros,
        body_ang_vel_w=zeros,
    )
    np.savez(path, fps=50, body_names=["base"], joint_names=["joint"], **clip)
    robot = MagicMock(body_names=["base"], joint_names=["joint"])
    robot.find_bodies.return_value = ([0], ["base"])
    for name, values in clip.items():
        getattr(robot.data, name).torch = torch.tensor(values[:2], dtype=torch.float32, device=device)
    robot.data.soft_joint_pos_limits.torch = torch.tensor([[[-4.0, 4.0]]], device=device).expand(2, 1, 2)
    env = MagicMock(num_envs=2, device=device, step_dt=0.02, common_step_counter=0)
    env.cfg.decimation, env.cfg.sim.dt = 1, env.step_dt
    env.scene.__getitem__.return_value = robot
    env.scene.env_origins = torch.zeros(2, 3, device=device)
    cfg = MotionCommandCfg(
        asset_name="robot", motion_file=str(path), anchor_body_name="base", body_names=["base"], sampling_mode="start"
    )
    manager = env.command_manager = CommandManager(SimpleNamespace(motion=cfg), env)
    manager.reset()
    torch.testing.assert_close(manager.get_command("motion")[:, 0], torch.zeros(2, device=device))
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        observed = manager.get_command("motion")

    for step, expected in enumerate(([1, 1], [2, 2], [1, 3], [2, 3]), start=1):
        env.common_step_counter = step
        if step == 3:
            manager.reset([0])
        manager.resample(step)
        graph.replay()
        torch.testing.assert_close(observed[:, 0], torch.tensor(expected, dtype=torch.float32, device=device))
