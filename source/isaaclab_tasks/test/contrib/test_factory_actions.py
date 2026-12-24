# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import math
from types import SimpleNamespace

import torch

from isaaclab.utils.math import euler_xyz_from_quat, quat_from_euler_xyz, wrap_to_pi

from isaaclab_tasks.contrib.factory.factory_env import FactoryEnv


def test_one_sided_yaw_action_is_constant_over_the_physics_steps() -> None:
    """With ``unidirectional_rot``, every physics step of a policy step commands the same yaw offset."""
    yaw_actions = torch.tensor([-1.0, 0.0, 1.0])
    num_envs = len(yaw_actions)
    zeros = torch.zeros(num_envs)

    env = object.__new__(FactoryEnv)
    env._is_closed = True
    env.sim = SimpleNamespace(device="cpu")
    env.scene = SimpleNamespace(num_envs=num_envs)
    env.cfg = SimpleNamespace(ctrl=SimpleNamespace(pos_action_bounds=[0.05, 0.05, 0.05]))
    env.cfg_task = SimpleNamespace(unidirectional_rot=True)
    env._robot = SimpleNamespace(_data=SimpleNamespace(_sim_timestamp=0.0))
    env.last_update_timestamp = 0.0
    env.actions = torch.zeros(num_envs, 6)
    env.actions[:, 5] = yaw_actions
    env.pos_threshold = torch.full((num_envs, 3), 0.02)
    env.rot_threshold = torch.full((num_envs, 3), 0.1)
    env.fingertip_midpoint_pos = torch.zeros(num_envs, 3)
    env.fingertip_midpoint_quat = quat_from_euler_xyz(zeros + math.pi, zeros, zeros)
    env.fixed_pos_obs_frame = torch.zeros(num_envs, 3)
    env.init_fixed_pos_obs_noise = torch.zeros(num_envs, 3)
    targets = []
    env.generate_ctrl_signals = lambda **kwargs: targets.append(kwargs["ctrl_target_fingertip_midpoint_quat"])

    for _ in range(3):
        env._apply_action()

    # The action range [-1, 1] maps to yaw offsets from zero to minus the rotation threshold.
    yaw_offsets = torch.stack([wrap_to_pi(euler_xyz_from_quat(target)[2]) for target in targets])
    expected = torch.tensor([0.0, -0.05, -0.1]).repeat(3, 1)
    torch.testing.assert_close(yaw_offsets, expected, rtol=0.0, atol=1e-5)
