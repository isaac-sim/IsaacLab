# Copyright (c) 2022-2027, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for GearAssembly environment configuration defaults."""

import torch

from isaaclab.utils import instantiate

from isaaclab_tasks.contrib.deploy.gear_assembly.config.ur_10e.joint_pos_env_cfg import UR10e2F140GearAssemblyEnvCfg


def test_gear_shaft_pos_noise_is_sampled_per_component():
    """The reset-held shaft position noise must not move the shaft only along the (1, 1, 1) diagonal."""
    noise_cfg = UR10e2F140GearAssemblyEnvCfg().observations.policy.gear_shaft_pos.noise
    noise = instantiate(noise_cfg, num_envs=64, device="cpu")(torch.zeros(64, 3))
    assert not torch.equal(noise[:, 0], noise[:, 1])
