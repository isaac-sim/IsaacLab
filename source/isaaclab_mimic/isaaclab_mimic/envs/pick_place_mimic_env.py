# Copyright (c) 2024-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Sequence

import torch

import isaaclab.utils.math as PoseUtils

from .franka_stack_ik_abs_mimic_env import FrankaCubeStackIKAbsMimicEnv
from .franka_stack_ik_rel_mimic_env import FrankaCubeStackIKRelMimicEnv


class _PickPlaceObservations:
    """Object poses and grasp signals shared by the two pick-and-place controllers."""

    def get_object_poses(self, env_ids: Sequence[int] | None = None) -> dict[str, torch.Tensor]:
        """Return rigid and articulated object poses in the robot base frame."""
        if env_ids is None:
            env_ids = slice(None)
        state = self.scene.get_state(is_relative=True)
        root = state["articulation"]["robot"]["root_pose"][env_ids]
        poses = {}
        for name, obj in (state["rigid_object"] | state["articulation"]).items():
            if name == "robot":
                continue
            pose = obj["root_pose"][env_ids]
            pos, quat = PoseUtils.subtract_frame_transforms(root[:, :3], root[:, 3:7], pose[:, :3], pose[:, 3:7])
            poses[name] = PoseUtils.make_pose(pos, PoseUtils.matrix_from_quat(quat))
        return poses

    def get_subtask_term_signals(self, env_ids: Sequence[int] | None = None) -> dict[str, torch.Tensor]:
        """Return the grasp signals present for the configured end effectors."""
        if env_ids is None:
            env_ids = slice(None)
        terms = self.obs_buf["subtask_terms"]
        keys = ["grasp", *(f"grasp_{i + 1}" for i in range(len(self.cfg.subtask_configs)))]
        return {key: terms[key][env_ids] for key in keys if key in terms}


class PickPlaceRelMimicEnv(_PickPlaceObservations, FrankaCubeStackIKRelMimicEnv):
    """Pick and place with relative IK commands in the robot base frame."""


class PickPlaceAbsMimicEnv(_PickPlaceObservations, FrankaCubeStackIKAbsMimicEnv):
    """Pick and place with absolute IK commands in the robot base frame."""
