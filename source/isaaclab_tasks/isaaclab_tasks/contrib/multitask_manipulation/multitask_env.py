# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Manager-based environment with selection-aware heterogeneous resets."""

import torch

from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.utils import index_fill_

from .selection_utils import build_asset_selections


class MultitaskManipulationEnv(ManagerBasedRLEnv):
    """Manager-based manipulation environment whose assets occupy partial physics views."""

    def load_managers(self) -> None:
        """Resolve the physics views once before constructing the task terms."""
        self.selections = build_asset_selections(self.scene)
        super().load_managers()

    def _reset_idx(self, env_ids: torch.Tensor | slice) -> None:
        """Reset only the instances present in the requested environments.

        Args:
            env_ids: Global environment IDs to reset.
        """
        global_env_ids = self.scene._ALL_INDICES[env_ids]

        self.curriculum_manager.compute(env_ids=global_env_ids)
        for asset_name, asset in (*self.scene.articulations.items(), *self.scene.rigid_objects.items()):
            instance_ids, _ = self.selections[asset_name].select(global_env_ids)
            if instance_ids.numel():
                asset.reset(instance_ids)

        if "reset" in self.event_manager.available_modes:
            env_step_count = self._sim_step_counter // self.cfg.decimation
            self.event_manager.apply(mode="reset", env_ids=global_env_ids, global_env_step_count=env_step_count)

        self.extras["log"] = {}
        managers = (
            self.observation_manager,
            self.action_manager,
            self.reward_manager,
            self.curriculum_manager,
            self.command_manager,
            self.event_manager,
            self.termination_manager,
            self.recorder_manager,
        )
        for manager in managers:
            self.extras["log"].update(manager.reset(global_env_ids))

        index_fill_(self.episode_length_buf, global_env_ids, 0)
