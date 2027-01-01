# Copyright (c) 2022-2027, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Smoke tests for contributed environments that run without Isaac Sim."""

from pathlib import Path

import gymnasium as gym
import pytest
import torch

from isaaclab.utils.math import euler_xyz_from_quat, quat_apply

import isaaclab_tasks  # noqa: F401
import isaaclab_tasks.contrib.nist as nist
from isaaclab_tasks.contrib.automate import automate_algo_utils
from isaaclab_tasks.contrib.factory import factory_utils

# Local imports should be imported last
from contrib_env_test_utils import contrib_environment_params, num_envs  # isort: skip
from env_test_utils import _run_environments  # isort: skip


@pytest.mark.unit
def test_factory_one_sided_yaw_preserves_policy_action():
    """Each substep must read the original command, including both endpoints of the yaw range."""
    action = torch.zeros(3, 3)
    yaw = torch.tensor([-1.0, 0.0, 1.0])
    action[:, 2] = yaw
    upright = torch.tensor([[1.0, 0.0, 0.0, 0.0]]).expand(3, -1)
    target = factory_utils.fingertip_target_quat(upright, action, torch.full_like(action, 0.1), unidirectional_rot=True)
    torch.testing.assert_close(euler_xyz_from_quat(target)[2], torch.tensor([0.0, -0.05, -0.1]))
    torch.testing.assert_close(action[:, 2], yaw)


@pytest.mark.unit
def test_automate_grasp_places_fingertips_below_palm() -> None:
    """For a palm that points down, the fingertip center lies below the palm and the fingertips point down."""
    grasp = torch.tensor([[0.01, -0.02, 0.1429, 0.0, 1.0, 0.0, 0.0]])
    pos, quat = automate_algo_utils.get_fingertip_grasp_pose(grasp, palm_to_finger_dist=0.1134)
    torch.testing.assert_close(pos, torch.tensor([[0.01, -0.02, 0.0295]]))
    torch.testing.assert_close(quat_apply(quat, torch.tensor([[0.0, 0.0, 1.0]])), torch.tensor([[0.0, 0.0, -1.0]]))


def test_nist_registration():
    task = gym.spec("IsaacContrib-NIST-Franka")
    assert task.entry_point == "isaaclab_tasks.contrib.nist.nist_env:NISTEnv"
    assert task.kwargs["env_cfg_entry_point"] == "isaaclab_tasks.contrib.nist.nist_env_cfg:NISTEnvCfg"
    assert task.kwargs["rsl_rl_cfg_entry_point"].endswith(":NISTPPORunnerCfg")
    assert "IsaacContrib-Factory-Franka" not in gym.registry
    assert "IsaacContrib-Factory-Variant-Franka" not in gym.registry
    task_root = Path(nist.__file__).parent
    for old_file in (
        "factory_assets_cfg.py",
        "factory_presets.py",
        "factory_variant_env.py",
        "factory_variant_env_cfg.py",
        "factory_variant_scene_cfg.py",
        "variant_reset_env_cfg.py",
    ):
        assert not (task_root / old_file).exists()


@pytest.mark.parametrize("task_name", contrib_environment_params())
def test_contrib_environments_kitless(task_name):
    _run_environments(task_name, device="cuda", num_envs=num_envs(task_name))
