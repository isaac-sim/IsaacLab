# Copyright (c) 2022-2027, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Selection-aware pose commands for contributed heterogeneous task batches."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

from isaaclab.managers import CommandTerm
from isaaclab.markers import VisualizationMarkers
from isaaclab.utils.leapp import POSE7_ELEMENT_NAMES
from isaaclab.utils.math import combine_frame_transforms, quat_from_euler_xyz, quat_unique

from ..selection_utils import view_env_ids

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

    from .commands_cfg import SelectedUniformPoseCommandCfg


class SelectedUniformPoseCommand(CommandTerm):
    """Sample root-frame pose commands only where the configured scene entity exists."""

    cfg: SelectedUniformPoseCommandCfg

    def __init__(self, cfg: SelectedUniformPoseCommandCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self.cfg.cmd_kind = self.cfg.cmd_kind or "frame/pose"
        self.cfg.element_names = self.cfg.element_names or POSE7_ELEMENT_NAMES.copy()
        self.pose_command = torch.zeros(self.num_envs, 7, device=self.device)
        self._reference = env.scene[cfg.asset_name]
        template = env.scene.cloner_cfg.clone_template
        self._env_ids = torch.tensor(view_env_ids(self._reference, template), dtype=torch.long, device=self.device)
        self._env_mask = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._env_mask[self._env_ids] = True

        if cfg.object_name is None:
            self._tracked = self._reference
            self._tracked_env_ids = self._env_ids
        else:
            self._tracked = env.scene[cfg.object_name]
            tracked_ids = view_env_ids(self._tracked, template)
            self._tracked_env_ids = torch.tensor(tracked_ids, dtype=torch.long, device=self.device)
        self._body_idx = None
        if cfg.body_name is not None:
            (self._body_idx,) = self._tracked.find_bodies(cfg.body_name)[0]

    @property
    def command(self) -> torch.Tensor:
        """Pose command, shape ``(num_envs, 7)``."""
        return self.pose_command

    def _resample_command(self, env_ids: Sequence[int] | slice) -> None:
        env_ids = self._env.scene._ALL_INDICES[env_ids, ...]
        env_ids = env_ids[self._env_mask[env_ids]]
        ranges = self.cfg.ranges
        sample = torch.empty(len(env_ids), device=self.device)
        self.pose_command[env_ids, 0] = sample.uniform_(*ranges.pos_x)
        self.pose_command[env_ids, 1] = sample.uniform_(*ranges.pos_y)
        self.pose_command[env_ids, 2] = sample.uniform_(*ranges.pos_z)
        euler = torch.empty(len(env_ids), 3, device=self.device)
        euler[:, 0].uniform_(*ranges.roll)
        euler[:, 1].uniform_(*ranges.pitch)
        euler[:, 2].uniform_(*ranges.yaw)
        self.pose_command[env_ids, 3:] = quat_unique(quat_from_euler_xyz(*euler.unbind(-1)))

    def _update_metrics(self) -> None:
        pass

    def _update_command(self) -> None:
        pass

    def _set_debug_vis_impl(self, debug_vis: bool) -> None:
        if debug_vis and not hasattr(self, "goal_pose_visualizer"):
            self.goal_pose_visualizer = VisualizationMarkers(self.cfg.goal_pose_visualizer_cfg)
            self.current_pose_visualizer = VisualizationMarkers(self.cfg.current_pose_visualizer_cfg)
        if not hasattr(self, "goal_pose_visualizer"):
            return
        self.goal_pose_visualizer.set_visibility(debug_vis)
        self.current_pose_visualizer.set_visibility(debug_vis)

    def _debug_vis_callback(self, event) -> None:
        if not self._reference.is_initialized or not self._tracked.is_initialized:
            return

        reference_pose_w = self._reference.data.root_link_pose_w.torch
        command = self.pose_command[self._env_ids]
        goal_pos_w, goal_quat_w = combine_frame_transforms(
            reference_pose_w[:, :3], reference_pose_w[:, 3:7], command[:, :3], command[:, 3:]
        )
        self.goal_pose_visualizer.visualize(goal_pos_w, goal_quat_w, environment_ids=self._env_ids)

        if self._body_idx is None:
            tracked_pose_w = self._tracked.data.root_link_pose_w.torch
        else:
            tracked_pose_w = self._tracked.data.body_link_pose_w.torch[:, self._body_idx]
        self.current_pose_visualizer.visualize(
            tracked_pose_w[:, :3], tracked_pose_w[:, 3:7], environment_ids=self._tracked_env_ids
        )
