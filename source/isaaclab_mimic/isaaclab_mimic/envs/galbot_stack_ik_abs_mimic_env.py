# Copyright (c) 2024-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

import torch

import isaaclab.utils.math as PoseUtils

from .galbot_stack_ik_rel_mimic_env import IKGalbotCubeStackRelMimicEnv


class IKGalbotCubeStackAbsMimicEnv(IKGalbotCubeStackRelMimicEnv):
    """Generate absolute IK targets with the same motion limits as the relative task."""

    def target_eef_pose_to_action(
        self,
        target_eef_pose_dict: dict[str, torch.Tensor],
        gripper_action_dict: dict[str, torch.Tensor],
        action_noise_dict: dict[str, float | torch.Tensor] | None = None,
        env_id: int = 0,
    ) -> torch.Tensor:
        """Apply the bounded motion to the measured pose, keeping the commanded quaternion normalized."""
        delta = super().target_eef_pose_to_action(
            target_eef_pose_dict, gripper_action_dict, action_noise_dict=action_noise_dict, env_id=env_id
        )
        pose = self.get_robot_eef_pose(next(iter(target_eef_pose_dict)), env_ids=[env_id])
        pos, rot = PoseUtils.unmake_pose(pose)
        pos, quat = PoseUtils.apply_delta_pose(pos, PoseUtils.quat_from_matrix(rot), delta[None, :6])
        return torch.cat((pos[0], quat[0], delta[-1:]), dim=-1)

    def action_to_target_eef_pose(self, action: torch.Tensor) -> dict[str, torch.Tensor]:
        """Read the absolute position and orientation directly from the action."""
        target = PoseUtils.make_pose(action[:, :3], PoseUtils.matrix_from_quat(action[:, 3:7]))
        return {next(iter(self.cfg.subtask_configs)): target}
