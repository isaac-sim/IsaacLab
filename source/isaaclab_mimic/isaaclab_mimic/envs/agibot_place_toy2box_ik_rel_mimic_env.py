# Copyright (c) 2024-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

import torch

from .pick_place_mimic_env import PickPlaceRelMimicEnv


class IKAgibotPlaceToy2BoxMimicEnv(PickPlaceRelMimicEnv):
    """Keep the carried truck clear of the box rim during trajectory generation."""

    def target_eef_pose_to_action(
        self,
        target_eef_pose_dict: dict,
        gripper_action_dict: dict,
        action_noise_dict: dict | None = None,
        env_id: int = 0,
    ) -> torch.Tensor:
        action = super().target_eef_pose_to_action(target_eef_pose_dict, gripper_action_dict, action_noise_dict, env_id)
        # The truck can sit about 5 cm lower in the IK grasp than in the source demonstrations.
        # Raise the approach and transfer through the rim height without shifting grasp or release.
        # Start 5 cm below the box center and taper off between 16 and 22 cm above it.
        (target,) = target_eef_pose_dict.values()
        height = target[2, 3] - self.obs_buf["policy"]["box_positions"][env_id, 2]
        clearance = (0.5 * (height + 0.05)).clamp(0.0, 0.05)
        action[2] += clearance * ((0.22 - height) / 0.06).clamp(0.0, 1.0)
        return action
