# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import pytest
import torch

from isaaclab.app import validate_launch
from isaaclab.test.utils import DeviceScope, test_devices

from isaaclab_tasks.contrib.forge.forge_env import ForgeEnv
from isaaclab_tasks.contrib.forge.forge_env_cfg import ForgeTaskPegInsertCfg


@pytest.mark.ov
@pytest.mark.parametrize("device", test_devices(DeviceScope.CUDA))
def test_noisy_pose_velocity(device):
    """Policy velocities follow noisy poses across real resets; critic velocities stay physical."""
    cfg = ForgeTaskPegInsertCfg()
    cfg.scene.num_envs = 2
    cfg.sim.device = device
    cfg.sim.render_interval = cfg.decimation
    cfg.seed = 42
    validate_launch(cfg, {"visualizer": []})
    with ForgeEnv(cfg) as env, torch.inference_mode():
        for pos_noise, rot_noise in ((0.0, 0.0), (0.001, 10.0)):
            cfg.obs_rand.fingertip_pos, cfg.obs_rand.fingertip_rot_deg = pos_noise, rot_noise
            env.reset()
            torch.testing.assert_close(env.ee_linvel_fd, torch.zeros_like(env.ee_linvel_fd))
            torch.testing.assert_close(env.ee_angvel_fd, torch.zeros_like(env.ee_angvel_fd))
            for _ in range(2):
                previous_pos = env.noisy_fingertip_pos.clone()
                previous_quat = env.noisy_fingertip_quat.clone()
                env.flip_quats *= -1
                env.step_sim_no_action()
                torch.testing.assert_close(env.ee_linvel_fd, (env.noisy_fingertip_pos - previous_pos) / env.physics_dt)
                yaw = 2 * torch.atan2(env.noisy_fingertip_quat[:, 1], env.noisy_fingertip_quat[:, 0])
                previous_yaw = 2 * torch.atan2(previous_quat[:, 1], previous_quat[:, 0])
                delta_yaw = yaw - previous_yaw
                expected_yaw_rate = torch.atan2(torch.sin(delta_yaw), torch.cos(delta_yaw)) / env.physics_dt
                torch.testing.assert_close(env.ee_angvel_fd[:, 2], expected_yaw_rate, rtol=1e-3, atol=1e-4)
                torch.testing.assert_close(env.noisy_fingertip_quat.norm(dim=-1), torch.ones_like(env.flip_quats))
                _, critic = env._get_factory_obs_state_dict()
                torch.testing.assert_close(critic["ee_linvel"], env.fingertip_midpoint_linvel)
                torch.testing.assert_close(critic["ee_angvel"], env.fingertip_midpoint_angvel)
