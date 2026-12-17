# Copyright (c) 2024-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from collections.abc import Sequence

import torch

import isaaclab.utils.math as PoseUtils

from .franka_stack_ik_rel_mimic_env import FrankaCubeStackIKRelMimicEnv


class IKGalbotCubeStackRelMimicEnv(FrankaCubeStackIKRelMimicEnv):
    """Generate bounded relative motions in the Galbot base frame."""

    def get_object_poses(self, env_ids: Sequence[int] | None = None):
        """
        Rewrite this function to get the pose of each object in robot base frame,
        relevant to Isaac Lab Mimic data generation in the current scene.

        Args:
            env_ids: Environment indices to get the pose for. If None, all envs are considered.

        Returns:
            A dictionary that maps object names to object pose matrix in base frame of robot (4x4 torch.Tensor)
        """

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

    def action_to_target_eef_pose(self, action: torch.Tensor) -> dict[str, torch.Tensor]:
        """Annotate the scaled and clipped command applied by the relative IK action."""
        arm = self.cfg.actions.arm_action
        command = action[:, :6] * arm.scale + arm.offset
        pos = command[:, :3].clamp(*arm.clip["pos_.*"])
        return super().action_to_target_eef_pose(torch.cat((pos, command[:, 3:], action[:, -1:]), dim=-1))

    def target_eef_pose_to_action(
        self,
        target_eef_pose_dict: dict[str, torch.Tensor],
        gripper_action_dict: dict[str, torch.Tensor],
        action_noise_dict: dict[str, float | torch.Tensor] | None = None,
        env_id: int = 0,
    ) -> torch.Tensor:
        """Limit the translation [m] and rotation [rad] per step without changing their directions."""
        action = super().target_eef_pose_to_action(
            target_eef_pose_dict, gripper_action_dict, action_noise_dict=action_noise_dict, env_id=env_id
        )
        pos, rot, grip = action.split((3, 3, 1), dim=-1)
        # Bound retargeted turns to two 0.05 rad keyboard increments per step.
        rotation_limit = 0.1
        pos = pos * (self.cfg.translation_limit / pos.norm().clamp_min(self.cfg.translation_limit))
        rot = rot * (rotation_limit / rot.norm().clamp_min(rotation_limit))
        return torch.cat((pos, rot, grip), dim=-1)
