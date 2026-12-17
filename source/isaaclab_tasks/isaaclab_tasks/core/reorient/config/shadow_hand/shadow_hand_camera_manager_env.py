# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Manager-based Shadow Hand camera environment that trains its feature extractor once per step."""

import torch

from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.envs.common import VecEnvStepReturn


class ShadowHandCameraManagerEnv(ManagerBasedRLEnv):
    """Advance the task, then learn once from the prediction returned to the policy."""

    def step(self, action: torch.Tensor) -> VecEnvStepReturn:
        result = super().step(action)
        extractor = self.observation_manager.cfg.policy.camera_features.func.feature_extractor
        body = self.scene["object"].data
        pose = torch.cat((body.root_pos_w.torch - self.scene.env_origins, body.root_quat_w.torch), dim=-1)
        self.extras.setdefault("log", {}).update(
            extractor.update(self._shadow_hand_camera_embeddings, pose, self.scene["tiled_camera"].data.output)
        )
        return result
