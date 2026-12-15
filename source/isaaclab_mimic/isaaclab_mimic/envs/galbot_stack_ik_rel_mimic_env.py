# Copyright (c) 2024-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

import torch

from .galbot_stack_rmp_rel_mimic_env import RmpFlowGalbotCubeStackRelMimicEnv


class IKGalbotCubeStackRelMimicEnv(RmpFlowGalbotCubeStackRelMimicEnv):
    """Generate bounded relative motions in the Galbot base frame."""

    def target_eef_pose_to_action(
        self,
        target_eef_pose_dict: dict[str, torch.Tensor],
        gripper_action_dict: dict[str, torch.Tensor],
        action_noise_dict: dict[str, float | torch.Tensor] | None = None,
        env_id: int = 0,
    ) -> torch.Tensor:
        """Limit each translation component to 0.018 m and each rotation component to 0.1 rad per step."""
        action = super().target_eef_pose_to_action(
            target_eef_pose_dict, gripper_action_dict, action_noise_dict=action_noise_dict, env_id=env_id
        )
        pos, rot, grip = action.split((3, 3, 1), dim=-1)
        return torch.cat((pos.clamp(-0.018, 0.018), rot.clamp(-0.1, 0.1), grip), dim=-1)
