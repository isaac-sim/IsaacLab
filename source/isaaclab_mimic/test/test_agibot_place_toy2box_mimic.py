# Copyright (c) 2024-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest
import torch

from isaaclab_mimic.envs.agibot_place_toy2box_ik_rel_mimic_env import IKAgibotPlaceToy2BoxMimicEnv


@pytest.mark.parametrize(
    ("target_z", "gripper", "expected_z"),
    [
        (0.38, -1.0, 0.38),  # Grasp below the box.
        (0.64, -1.0, 0.69),  # Carry the truck above the rim.
        (0.49, 1.0, 0.51),  # Open gripper on approach.
        (0.69, -1.0, 0.715),  # Taper the lift above the rim.
        (0.74, 1.0, 0.74),  # Release above the box.
    ],
)
def test_truck_clearance(target_z: float, gripper: float, expected_z: float) -> None:
    """Raise the wrist near the selected box rim while preserving the grasp and release targets."""
    env = object.__new__(IKAgibotPlaceToy2BoxMimicEnv)
    env.cfg = SimpleNamespace(subtask_configs={"agibot": []})
    env.obs_buf = {
        "policy": {
            "eef_pos": torch.zeros(2, 3),
            "eef_quat": torch.tensor([[0.0, 0.0, 0.0, 1.0]]).repeat(2, 1),
            "box_positions": torch.tensor([[0.0, 0.0, 0.0], [0.9, 0.0, 0.5]]),
        }
    }
    target = torch.eye(4)
    target[:3, 3] = torch.tensor([0.8, 0.1, target_z])
    action = env.target_eef_pose_to_action({"agibot": target}, {"agibot": torch.tensor([gripper])}, env_id=1)
    torch.testing.assert_close(action, torch.tensor([0.8, 0.1, expected_z, 0.0, 0.0, 0.0, gripper]))
    assert target[2, 3] == target_z
