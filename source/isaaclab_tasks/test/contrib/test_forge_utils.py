# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import pytest
import torch

from isaaclab.app import validate_launch
from isaaclab.test.utils import DeviceScope, test_devices
from isaaclab.utils.math import quat_from_matrix

from isaaclab_tasks.contrib.forge import forge_utils
from isaaclab_tasks.contrib.forge.forge_env import ForgeEnv
from isaaclab_tasks.contrib.forge.forge_env_cfg import ForgeTaskPegInsertCfg


def _random_rotation_matrices(num: int, generator: torch.Generator) -> torch.Tensor:
    q, r = torch.linalg.qr(torch.randn((num, 3, 3), generator=generator, dtype=torch.float64))
    q = q * torch.sign(torch.diagonal(r, dim1=-2, dim2=-1)).unsqueeze(-2)
    # Flip one column where needed so every matrix is a proper rotation.
    q[torch.linalg.det(q) < 0, :, 0] *= -1.0
    return q


def _wrench_in_frame(points, forces, rot, pos):
    """Reference wrench of point forces, expressed in the frame (rot, pos) and taken about its origin."""
    force = forces.sum(dim=1)
    torque = torch.cross(points - pos.unsqueeze(1), forces, dim=-1).sum(dim=1)
    rot_t = rot.transpose(-2, -1)
    return (rot_t @ force.unsqueeze(-1)).squeeze(-1), (rot_t @ torque.unsqueeze(-1)).squeeze(-1)


@pytest.mark.unit
def test_change_FT_frame_matches_point_force_reference():
    generator = torch.Generator().manual_seed(0)
    num = 64

    # Two point forces per sample so the wrench has a non-trivial torque about any origin.
    points = torch.randn((num, 2, 3), generator=generator, dtype=torch.float64)
    forces = torch.randn((num, 2, 3), generator=generator, dtype=torch.float64)

    source_pos = torch.randn((num, 3), generator=generator, dtype=torch.float64)
    target_pos = torch.randn((num, 3), generator=generator, dtype=torch.float64)
    source_rot = _random_rotation_matrices(num, generator)
    target_rot = _random_rotation_matrices(num, generator)

    source_F, source_T = _wrench_in_frame(points, forces, source_rot, source_pos)
    expected_F, expected_T = _wrench_in_frame(points, forces, target_rot, target_pos)

    target_F, target_T = forge_utils.change_FT_frame(
        source_F,
        source_T,
        (quat_from_matrix(source_rot), source_pos),
        (quat_from_matrix(target_rot), target_pos),
    )

    torch.testing.assert_close(target_F, expected_F)
    torch.testing.assert_close(target_T, expected_T)


@pytest.mark.kitless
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
            for _ in range(4):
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
                torch.testing.assert_close(env.prev_fingertip_pos, env.fingertip_midpoint_pos)
                torch.testing.assert_close(env.prev_fingertip_quat, env.fingertip_midpoint_quat)
                _, critic = env._get_factory_obs_state_dict()
                torch.testing.assert_close(critic["ee_linvel"], env.fingertip_midpoint_linvel)
                torch.testing.assert_close(critic["ee_angvel"], env.fingertip_midpoint_angvel)
