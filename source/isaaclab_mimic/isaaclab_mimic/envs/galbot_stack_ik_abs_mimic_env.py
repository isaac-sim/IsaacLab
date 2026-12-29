# Copyright (c) 2024-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import torch

import isaaclab.utils.math as PoseUtils

from .franka_stack_ik_abs_mimic_env import FrankaCubeStackIKAbsMimicEnv
from .galbot_stack_ik_rel_mimic_env import IKGalbotCubeStackRelMimicEnv


class IKGalbotCubeStackAbsMimicEnv(IKGalbotCubeStackRelMimicEnv):
    """Generate absolute IK targets with the same motion limits as the relative task."""

    def _pose_command(
        self, current: torch.Tensor, target: torch.Tensor, noise: float | torch.Tensor | None, env_id: int
    ) -> torch.Tensor:
        """Apply the same bounded motion to the measured pose for absolute IK."""
        delta = super()._pose_command(current, target, noise, env_id)
        pos, rot = PoseUtils.unmake_pose(current[None])
        pos, quat = PoseUtils.apply_delta_pose(pos, PoseUtils.quat_from_matrix(rot), delta[None])
        return torch.cat((pos[0], quat[0]))

    action_to_target_eef_pose = FrankaCubeStackIKAbsMimicEnv.action_to_target_eef_pose
