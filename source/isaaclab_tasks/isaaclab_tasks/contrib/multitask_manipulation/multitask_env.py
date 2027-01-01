# Copyright (c) 2022-2027, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Manager-based environment with selection-aware heterogeneous resets."""

import torch

from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.utils import index_fill_


class MultitaskManipulationEnv(ManagerBasedRLEnv):
    """Manager-based manipulation environment whose assets occupy partial physics views."""

    def _reset_idx(self, env_ids: torch.Tensor | slice) -> None:
        """Reset only the instances present in the requested environments.

        Args:
            env_ids: Global environment IDs to reset.
        """
        global_env_ids = self.scene._ALL_INDICES[env_ids]

        self.curriculum_manager.compute(env_ids=global_env_ids)
        # The multitask reset event clears each asset using the same local IDs as its state writes.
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
