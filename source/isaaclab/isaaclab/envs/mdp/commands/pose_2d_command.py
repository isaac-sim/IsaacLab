# Copyright (c) 2022-2027, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Sub-module containing command generators for the 2D-pose for locomotion tasks."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

from isaaclab.assets import Articulation
from isaaclab.managers import CommandTerm
from isaaclab.markers import VisualizationMarkers
from isaaclab.terrains import TerrainImporter
from isaaclab.utils import index_fill_
from isaaclab.utils.buffers import TimestampedBuffer
from isaaclab.utils.math import quat_apply_inverse, quat_from_euler_xyz, wrap_to_pi, yaw_quat

if TYPE_CHECKING:
    from ... import ManagerBasedEnv
    from .commands_cfg import TerrainBasedPose2dCommandCfg, UniformPose2dCommandCfg


class UniformPose2dCommand(CommandTerm):
    """Command generator that generates pose commands containing a 3-D position and heading.

    The command generator samples uniform 2D positions around the environment origin. It sets
    the height of the position command to the default root height of the robot. The heading
    command is either set to point towards the target or is sampled uniformly.
    This can be configured through the
    :attr:`~isaaclab.envs.mdp.commands.commands_cfg.UniformPose2dCommandCfg.simple_heading` parameter in
    the configuration.
    """

    cfg: UniformPose2dCommandCfg
    """Configuration for the command generator."""

    def __init__(self, cfg: UniformPose2dCommandCfg, env: ManagerBasedEnv):
        """Initialize the command generator class.

        Args:
            cfg: The configuration parameters for the command generator.
            env: The environment object.
        """
        # initialize the base class
        super().__init__(cfg, env)

        # obtain the robot and terrain assets
        # -- robot
        self.robot: Articulation = env.scene[cfg.asset_name]

        self._command = TimestampedBuffer()
        # -- commands: (x, y, z, heading)
        self.pos_command_w = torch.zeros(self.num_envs, 3, device=self.device)
        self.heading_command_w = torch.zeros(self.num_envs, device=self.device)
        # -- metrics
        self.metrics["error_pos"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["error_heading"] = torch.zeros(self.num_envs, device=self.device)
        # -- per-episode sticky success bit (only used when cfg.position_success_threshold is set)
        self._track_success = cfg.position_success_threshold is not None
        if self._track_success:
            self._succeeded = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

        # adds (optional) cmd kind and element names for leapp export
        # during export, semantic data about this command will be used to annotate the command input
        self.cfg.cmd_kind = self.cfg.cmd_kind or "command/body/pose"
        self.cfg.element_names = self.cfg.element_names or ["x", "y", "z", "heading"]

    def __str__(self) -> str:
        msg = "PositionCommand:\n"
        msg += f"\tCommand dimension: {tuple(self.command.shape[1:])}\n"
        msg += f"\tResampling time range: {self.cfg.resampling_time_range}"
        return msg

    @property
    def command(self) -> torch.Tensor:
        """Goal position and heading relative to the current robot pose."""
        data = self.robot.data
        # Capture the calculation even if eager execution already populated the cache.
        capturing = self.pos_command_w.is_cuda and torch.cuda.is_current_stream_capturing()
        if not capturing and self._command.timestamp == data.pose_version:
            return self._command.data
        target = self.pos_command_w - data.root_pos_w.torch
        pos = quat_apply_inverse(yaw_quat(data.root_quat_w.torch), target)
        heading = wrap_to_pi(self.heading_command_w - data.heading_w.torch)
        command = torch.cat((pos, heading[:, None]), dim=1)
        if not capturing:
            self._command.data, self._command.timestamp = command, data.pose_version
        return command

    """
    Implementation specific functions.
    """

    def record(self):
        # logs data
        self.metrics["error_pos"] = torch.linalg.norm(
            self.pos_command_w[:, :2] - self.robot.data.root_pos_w.torch[:, :2], dim=1
        )
        self.metrics["error_heading"] = torch.abs(wrap_to_pi(self.heading_command_w - self.robot.data.heading_w.torch))
        if self._track_success:
            self._succeeded |= self.metrics["error_pos"] < self.cfg.position_success_threshold

    def reset(self, env_ids: Sequence[int] | None = None) -> dict[str, torch.Tensor]:
        extras = super().reset(env_ids)
        if self._track_success:
            if env_ids is None:
                env_ids = slice(None)
            # Write the unified ``Metrics/success_rate`` directly to env extras so it shares
            # a TensorBoard card with the same metric from other tasks.
            self._env.extras.setdefault("log", {})["Metrics/success_rate"] = self._succeeded[env_ids].float().mean()
            index_fill_(self._succeeded, env_ids, False)
        return extras

    def _resample_command(self, env_ids: Sequence[int] | slice) -> None:
        self._command.timestamp = -1
        count = len(range(self.num_envs)[env_ids]) if isinstance(env_ids, slice) else len(env_ids)
        self._sample_position(env_ids, count)
        data = self.robot.data
        self.pos_command_w[env_ids, 2] += data.default_root_pose.torch[env_ids, 2]
        if self.cfg.simple_heading:
            # Pick the closer of the two headings along the line to the target.
            target = self.pos_command_w[env_ids] - data.root_pos_w.torch[env_ids]
            forward = torch.atan2(target[:, 1], target[:, 0])
            backward = wrap_to_pi(forward + torch.pi)
            heading = data.heading_w.torch[env_ids]
            facing = wrap_to_pi(forward - heading).abs() < wrap_to_pi(backward - heading).abs()
            self.heading_command_w[env_ids] = torch.where(facing, forward, backward)
        else:
            self.heading_command_w[env_ids] = self.heading_command_w.new_empty(count).uniform_(*self.cfg.ranges.heading)

    def _sample_position(self, env_ids: Sequence[int] | slice, count: int) -> None:
        self.pos_command_w[env_ids] = self._env.scene.env_origins[env_ids]
        r = self.pos_command_w.new_empty(count)
        self.pos_command_w[env_ids, 0] += r.uniform_(*self.cfg.ranges.pos_x)
        self.pos_command_w[env_ids, 1] += r.uniform_(*self.cfg.ranges.pos_y)

    def _set_debug_vis_impl(self, debug_vis: bool):
        # create markers if necessary for the first time
        if debug_vis:
            if not hasattr(self, "goal_pose_visualizer"):
                self.goal_pose_visualizer = VisualizationMarkers(self.cfg.goal_pose_visualizer_cfg)
            # set their visibility to true
            self.goal_pose_visualizer.set_visibility(True)
        else:
            if hasattr(self, "goal_pose_visualizer"):
                self.goal_pose_visualizer.set_visibility(False)

    def _debug_vis_callback(self, event):
        # update the box marker
        self.goal_pose_visualizer.visualize(
            translations=self.pos_command_w,
            orientations=quat_from_euler_xyz(
                torch.zeros_like(self.heading_command_w),
                torch.zeros_like(self.heading_command_w),
                self.heading_command_w,
            ),
            environment_ids=self._env.scene._ALL_INDICES,
        )


class TerrainBasedPose2dCommand(UniformPose2dCommand):
    """Command generator that generates pose commands based on the terrain.

    This command generator samples the position commands from the valid patches of the terrain.
    The heading commands are either set to point towards the target or are sampled uniformly.

    It expects the terrain to have a valid flat patches under the key 'target'.
    """

    cfg: TerrainBasedPose2dCommandCfg
    """Configuration for the command generator."""

    def __init__(self, cfg: TerrainBasedPose2dCommandCfg, env: ManagerBasedEnv):
        # initialize the base class
        super().__init__(cfg, env)

        # obtain the terrain asset
        self.terrain: TerrainImporter = env.scene["terrain"]

        # obtain the valid targets from the terrain
        if "target" not in self.terrain.flat_patches:
            raise RuntimeError(
                "The terrain-based command generator requires a valid flat patch under 'target' in the terrain."
                f" Found: {list(self.terrain.flat_patches.keys())}"
            )
        # valid targets: (terrain_level, terrain_type, num_patches, 3)
        self.valid_targets: torch.Tensor = self.terrain.flat_patches["target"]

    def _sample_position(self, env_ids: Sequence[int] | slice, count: int) -> None:
        ids = torch.randint(self.valid_targets.shape[2], (count,), device=self.device)
        self.pos_command_w[env_ids] = self.valid_targets[
            self.terrain.terrain_levels[env_ids], self.terrain.terrain_types[env_ids], ids
        ]
