# Copyright (c) 2022-2027, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Object pose commands for the lift environments."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

from isaaclab.assets import Asset, AssetBase, VisualMaterial
from isaaclab.managers import CommandTerm
from isaaclab.markers import VisualizationMarkers
from isaaclab.utils.leapp import POSE7_ELEMENT_NAMES
from isaaclab.utils.math import combine_frame_transforms, quat_error_magnitude, quat_from_euler_xyz, quat_unique

if TYPE_CHECKING:
    from isaaclab.assets import Articulation, CableObject, DeformableObject, RigidObject
    from isaaclab.envs import ManagerBasedEnv

    from .pose_commands_cfg import (
        CableUniformPoseCommandCfg,
        DeformableUniformPoseCommandCfg,
        ObjectUniformPoseCommandCfg,
    )


class ObjectUniformPoseCommand(CommandTerm):
    """Uniform pose command generator for an object, expressed in the robot root frame.

    The position is drawn uniformly within the configured Cartesian bounds and the orientation from
    uniformly drawn roll, pitch and yaw angles, converted to an ``(x, y, z, w)`` quaternion that is
    optionally made unique by enforcing a positive real part. The command buffer has shape
    ``(num_envs, 7)`` as ``(x, y, z, qx, qy, qz, qw)``.

    For the metrics and visualization the command is transformed into the world frame with the robot
    root pose. The ``position_error`` and ``orientation_error`` metrics compare the commanded and the
    object's current world-frame poses.
    """

    cfg: ObjectUniformPoseCommandCfg
    """Configuration for the command generator."""

    def __init__(self, cfg: ObjectUniformPoseCommandCfg, env: ManagerBasedEnv):
        """Initialize the command generator class.

        Args:
            cfg: The configuration parameters for the command generator.
            env: The environment object.
        """
        # initialize the base class
        super().__init__(cfg, env)

        # extract the robot and the object for which the command is generated
        self.robot: Articulation = env.scene[cfg.asset_name]
        self.object: RigidObject = env.scene[cfg.object_name]
        self.success_vis_asset: RigidObject | Asset | None = None
        if cfg.success_vis_asset_name in env.scene.keys():
            self.success_vis_asset = env.scene[cfg.success_vis_asset_name]
        if isinstance(self.success_vis_asset, Asset) and not isinstance(self.success_vis_asset, AssetBase):
            offset = torch.tensor(self.success_vis_asset.cfg.init_state.pos, device=self.device)
            self._static_success_vis_pos_w = env.scene.env_origins + offset
        else:
            self._static_success_vis_pos_w = None
        self.success_vis_material: VisualMaterial | None = None
        if cfg.success_vis_material_name is not None:
            self.success_vis_material = env.scene[cfg.success_vis_material_name]
            if not self.success_vis_material.is_per_env:
                raise ValueError(f"Success material '{cfg.success_vis_material_name}' must be per-environment.")
            self._success_vis_colors = torch.tensor(cfg.success_vis_colors, device=self.device)

        # create buffers
        # -- commands: (x, y, z, qx, qy, qz, qw) in root frame
        self.pose_command_b = torch.zeros(self.num_envs, 7, device=self.device)
        self.pose_command_b[:, 6] = 1.0
        # -- metrics
        self.metrics["position_error"] = torch.zeros(self.num_envs, device=self.device)
        if not self.cfg.position_only:
            self.metrics["orientation_error"] = torch.zeros(self.num_envs, device=self.device)

        # success markers, always visible
        self.success_visualizer: VisualizationMarkers | None = None
        if self.success_vis_asset is not None:
            self.success_visualizer = VisualizationMarkers(self.cfg.success_visualizer_cfg)
            self.success_visualizer.set_visibility(True)
        self._visualize_success(torch.zeros(self.num_envs, dtype=torch.bool, device=self.device))

        # adds (optional) cmd kind and element names for leapp export
        # during export, semantic data about this command will be used to annotate the command input
        self.cfg.cmd_kind = self.cfg.cmd_kind or "frame/pose"
        self.cfg.element_names = self.cfg.element_names or POSE7_ELEMENT_NAMES.copy()

    def __str__(self) -> str:
        msg = "ObjectUniformPoseCommand:\n"
        msg += f"\tCommand dimension: {tuple(self.command.shape[1:])}\n"
        msg += f"\tResampling time range: {self.cfg.resampling_time_range}\n"
        return msg

    """
    Properties
    """

    @property
    def command(self) -> torch.Tensor:
        """The desired pose command. Shape is (num_envs, 7).

        The first three elements correspond to the position, followed by the quaternion orientation in (x, y, z, w).
        """
        return self.pose_command_b

    @property
    def pose_command_w(self) -> torch.Tensor:
        """Target pose expressed in the current world frame."""
        data = self.robot.data
        pose = self.command
        position, orientation = combine_frame_transforms(
            data.root_pos_w.torch, data.root_quat_w.torch, pose[:, :3], pose[:, 3:]
        )
        return torch.cat((position, orientation), dim=-1)

    @property
    def object_pos_w(self) -> torch.Tensor:
        """World position tracked by the command."""
        return self.object.data.root_pos_w.torch

    def record(self) -> None:
        target = self.pose_command_w
        self.metrics["position_error"] = torch.linalg.norm(target[:, :3] - self.object_pos_w, dim=-1)
        success = self.metrics["position_error"] < 0.05
        if not self.cfg.position_only:
            self.metrics["orientation_error"] = quat_error_magnitude(self.object.data.root_quat_w.torch, target[:, 3:])
            success &= self.metrics["orientation_error"] < 0.5
        self._visualize_success(success)

    def _visualize_success(self, success: torch.Tensor) -> None:
        """Update the success markers and material from per-environment success. Shape is (num_envs,)."""
        if self.success_visualizer is not None:
            self.success_visualizer.visualize(
                self._get_success_vis_pos_w(),
                marker_indices=success.int(),
                environment_ids=self._env.scene._ALL_INDICES,
            )
        if self.success_vis_material is not None:
            colors = self._success_vis_colors[success.long()]
            VisualMaterial.write_channels([self.success_vis_material], {"color": colors.unsqueeze(0)})

    def _get_success_vis_pos_w(self) -> torch.Tensor:
        """Return the success visualization positions in the world frame."""
        if self._static_success_vis_pos_w is not None:
            return self._static_success_vis_pos_w
        return self.success_vis_asset.data.root_pos_w.torch

    def _resample_command(self, env_ids: Sequence[int]):
        # sample new pose targets
        # -- position
        num_envs = len(range(self.num_envs)[env_ids]) if isinstance(env_ids, slice) else len(env_ids)
        r = torch.empty(num_envs, device=self.device)
        self.pose_command_b[env_ids, 0] = r.uniform_(*self.cfg.ranges.pos_x)
        self.pose_command_b[env_ids, 1] = r.uniform_(*self.cfg.ranges.pos_y)
        self.pose_command_b[env_ids, 2] = r.uniform_(*self.cfg.ranges.pos_z)
        # -- orientation
        euler_angles = torch.zeros_like(self.pose_command_b[env_ids, :3])
        euler_angles[:, 0].uniform_(*self.cfg.ranges.roll)
        euler_angles[:, 1].uniform_(*self.cfg.ranges.pitch)
        euler_angles[:, 2].uniform_(*self.cfg.ranges.yaw)
        quat = quat_from_euler_xyz(euler_angles[:, 0], euler_angles[:, 1], euler_angles[:, 2])
        # make sure the quaternion has real part as positive
        self.pose_command_b[env_ids, 3:] = quat_unique(quat) if self.cfg.make_quat_unique else quat

    def _set_debug_vis_impl(self, debug_vis: bool):
        if debug_vis:
            if not hasattr(self, "goal_visualizer"):
                self.goal_visualizer = VisualizationMarkers(self.cfg.goal_pose_visualizer_cfg)
                self.curr_visualizer = VisualizationMarkers(self.cfg.curr_pose_visualizer_cfg)
            # set their visibility to true
            self.goal_visualizer.set_visibility(True)
            self.curr_visualizer.set_visibility(True)
        else:
            if hasattr(self, "goal_visualizer"):
                self.goal_visualizer.set_visibility(False)
                self.curr_visualizer.set_visibility(False)

    def _debug_vis_callback(self, event):
        # check if robot is initialized
        # note: this is needed in-case the robot is de-initialized. we can't access the data
        if not self.robot.is_initialized:
            return
        environment_ids = self._env.scene._ALL_INDICES
        target = self.pose_command_w
        position = self.object_pos_w
        if self.cfg.position_only:
            distance = torch.linalg.norm(target[:, :3] - position, dim=-1)
            markers = (distance < 0.05).int() + 1
            self.goal_visualizer.visualize(target[:, :3], marker_indices=markers, environment_ids=environment_ids)
            self.curr_visualizer.visualize(position, marker_indices=markers, environment_ids=environment_ids)
        else:
            self.goal_visualizer.visualize(target[:, :3], target[:, 3:], environment_ids=environment_ids)
            self.curr_visualizer.visualize(
                position, self.object.data.root_quat_w.torch, environment_ids=environment_ids
            )


class DeformableUniformPoseCommand(ObjectUniformPoseCommand):
    """Uniform position command for a deformable object, tracked by its center of mass.

    Deformable objects expose no root orientation, so the target is tracked with the COM
    (:attr:`~isaaclab.assets.DeformableObject.data.root_pos_w`) and only ``position_only``
    commands are supported.
    """

    cfg: DeformableUniformPoseCommandCfg
    """Configuration for the command generator."""

    object: DeformableObject
    """The deformable object tracked by the command."""

    def __init__(self, cfg: DeformableUniformPoseCommandCfg, env: ManagerBasedEnv):
        if not cfg.position_only:
            raise ValueError("DeformableUniformPoseCommand only supports position_only commands.")
        super().__init__(cfg, env)


class CableUniformPoseCommand(ObjectUniformPoseCommand):
    """Uniform position command tracked by one cable segment."""

    cfg: CableUniformPoseCommandCfg
    """Configuration for the command generator."""

    object: CableObject
    """Cable tracked by the command."""

    def __init__(self, cfg: CableUniformPoseCommandCfg, env: ManagerBasedEnv):
        if not cfg.position_only:
            raise ValueError("CableUniformPoseCommand only supports position_only commands.")
        super().__init__(cfg, env)
        if not 0 <= cfg.segment_index < self.object.num_segments:
            raise ValueError(f"segment_index must be in [0, {self.object.num_segments}), received {cfg.segment_index}.")

    @property
    def object_pos_w(self) -> torch.Tensor:
        return self.object.data.segment_pose_w.torch[:, self.cfg.segment_index, :3]
