# Copyright (c) 2024-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Sequence

import torch

import isaaclab.utils.math as PoseUtils

from .franka_stack_ik_rel_mimic_env import FrankaCubeStackIKRelMimicEnv


class IKGalbotCubeStackRelMimicEnv(FrankaCubeStackIKRelMimicEnv):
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

    def get_object_poses(self, env_ids: Sequence[int] | None = None) -> dict[str, torch.Tensor]:
        """Return each selected rigid object's pose in the robot base frame."""
        if env_ids is None:
            env_ids = slice(None)

        state = self.scene.get_state(is_relative=True)
        rigid_object_states = state["rigid_object"]
        robot_states = state["articulation"]["robot"]
        root_pose = robot_states["root_pose"]
        root_pos = root_pose[env_ids, :3]
        root_quat = root_pose[env_ids, 3:7]

        object_pose_matrix = dict()
        for obj_name, obj_state in rigid_object_states.items():
            pos_obj_base, quat_obj_base = PoseUtils.subtract_frame_transforms(
                root_pos, root_quat, obj_state["root_pose"][env_ids, :3], obj_state["root_pose"][env_ids, 3:7]
            )
            rot_obj_base = PoseUtils.matrix_from_quat(quat_obj_base)
            object_pose_matrix[obj_name] = PoseUtils.make_pose(pos_obj_base, rot_obj_base)

        return object_pose_matrix
