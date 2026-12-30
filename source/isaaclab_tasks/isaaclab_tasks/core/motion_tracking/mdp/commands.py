# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

# Adapted from HybridRobotics/whole_body_tracking (MIT).
# See docs/licenses/dependencies/motion-tracking-license.txt.

"""Reference motion commands and failure-adaptive phase sampling."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

from isaaclab.assets import Articulation
from isaaclab.managers import CommandTerm
from isaaclab.utils.buffers import TimestampedBuffer
from isaaclab.utils.datasets import MotionLoader
from isaaclab.utils.math import (
    quat_apply,
    quat_error_magnitude,
    quat_from_euler_xyz,
    quat_inv,
    quat_mul,
    sample_uniform,
    yaw_quat,
)

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

    from .commands_cfg import MotionCommandCfg


class MotionCommand(CommandTerm):
    """Command term for the motion tracking task."""

    cfg: MotionCommandCfg

    def __init__(self, cfg: MotionCommandCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self.robot: Articulation = env.scene[cfg.asset_name]
        self.robot_anchor_body_index = self.robot.body_names.index(self.cfg.anchor_body_name)
        self.motion_anchor_body_index = self.cfg.body_names.index(self.cfg.anchor_body_name)
        self.body_indices = torch.tensor(
            self.robot.find_bodies(self.cfg.body_names, preserve_order=True)[0], dtype=torch.long, device=self.device
        )
        if cfg.input_velocity_point not in ("link", "com"):
            raise ValueError(f"Unknown input velocity point: {cfg.input_velocity_point!r}; expected 'link' or 'com'.")
        kinematics = None

        def body_state(state):
            from ..supermimic import ArticulationKinematics

            nonlocal kinematics
            if kinematics is None:
                kinematics = ArticulationKinematics(env, cfg.asset_name, self.device)
            return tuple(value[:, self.body_indices] for value in kinematics.forward(state))

        self.motion = MotionLoader(
            self.cfg.motion_file,
            body_names=[cfg.body_name_map.get(name, name) for name in cfg.body_names],
            joint_names=self.robot.joint_names,
            device=self.device,
            forward_kinematics=body_state,
            source_fps=cfg.source_fps,
            target_fps=1 / env.step_dt,
            csv=cfg.csv,
        )
        if cfg.input_velocity_point == "link" and kinematics is None:
            offsets = self.robot.data.body_com_pos_b.torch[0, self.body_indices]
            if offsets.shape != (len(cfg.body_names), 3) or not torch.isfinite(offsets).all():
                raise ValueError("Expected finite body COM offsets with shape (tracked bodies, 3).")
            offsets = offsets.to(device=self.device, dtype=self.motion.body_pos_w.dtype)
            offsets_w = quat_apply(self.motion.body_quat_w, offsets.expand_as(self.motion.body_pos_w))
            self.motion.body_lin_vel_w.add_(torch.cross(self.motion.body_ang_vel_w, offsets_w, dim=-1))
        if not math.isclose(self.motion.fps * env.step_dt, 1.0, rel_tol=1e-5):
            raise ValueError("Motion FPS must match the policy rate; resample the reference before training.")
        if cfg.body_names[0] != self.robot.body_names[0]:
            raise ValueError("The first tracked body must be the articulation root.")
        self._first_frame = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self._frame_offset = torch.zeros_like(self._first_frame)
        self.last_frame = torch.zeros_like(self._first_frame)
        self._frames = TimestampedBuffer()
        self.bin_count = int(self.motion.time_step_total // (1 / (env.cfg.decimation * env.cfg.sim.dt))) + 1
        self.bin_failed_count = torch.zeros(self.bin_count, dtype=torch.float, device=self.device)
        self._last_sample_step = 0
        self._current_bin_failed = torch.zeros(self.bin_count, dtype=torch.float, device=self.device)
        self.kernel = torch.tensor(
            [self.cfg.adaptive_lambda**i for i in range(self.cfg.adaptive_kernel_size)], device=self.device
        )
        self.kernel = self.kernel / self.kernel.sum()
        self.metrics = {
            "sampling_entropy": torch.zeros(self.num_envs, device=self.device),
            "sampling_top1_prob": torch.zeros(self.num_envs, device=self.device),
            "sampling_top1_bin": torch.zeros(self.num_envs, device=self.device),
        }

    def __str__(self) -> str:
        msg = "MotionCommand:\n"
        msg += f"\tAsset name: {self.cfg.asset_name}\n"
        msg += f"\tMotion file: {self.cfg.motion_file}\n"
        msg += f"\tAnchor body name: {self.cfg.anchor_body_name}\n"
        msg += f"\tBody names: {self.cfg.body_names}"
        return msg

    @property
    def time_steps(self) -> torch.Tensor:
        """Reference frames for the active control interval, bounded by each sampled clip."""
        step = self._env.command_manager.step
        if self._frames.timestamp != step:
            self._frames.data = (self._frame_offset + step).clamp_(self._first_frame, self.last_frame)
            self._frames.timestamp = step
        return self._frames.data

    @property
    def command(self) -> torch.Tensor:
        """The command tensor. Shape is (num_envs, 2 * num_joints)."""
        return torch.cat([self.joint_pos, self.joint_vel], dim=1)

    @property
    def joint_pos(self) -> torch.Tensor:
        """The desired joint positions. Shape is (num_envs, num_joints)."""
        return self.motion.joint_pos[self.time_steps]

    @property
    def joint_vel(self) -> torch.Tensor:
        """The desired joint velocities. Shape is (num_envs, num_joints)."""
        return self.motion.joint_vel[self.time_steps]

    @property
    def body_pos_w(self) -> torch.Tensor:
        """The desired body positions in the world frame. Shape is (num_envs, num_bodies, 3)."""
        return self.motion.body_pos_w[self.time_steps] + self._env.scene.env_origins[:, None, :]

    @property
    def body_quat_w(self) -> torch.Tensor:
        """The desired body quaternions in the world frame. Shape is (num_envs, num_bodies, 4)."""
        return self.motion.body_quat_w[self.time_steps]

    @property
    def body_lin_vel_w(self) -> torch.Tensor:
        """The desired body linear velocities in the world frame. Shape is (num_envs, num_bodies, 3)."""
        return self.motion.body_lin_vel_w[self.time_steps]

    @property
    def body_ang_vel_w(self) -> torch.Tensor:
        """The desired body angular velocities in the world frame. Shape is (num_envs, num_bodies, 3)."""
        return self.motion.body_ang_vel_w[self.time_steps]

    @property
    def body_pos_relative_w(self) -> torch.Tensor:
        """Reference body positions aligned to the robot's current horizontal position and yaw."""
        anchor_pos = self.robot_anchor_pos_w.clone()
        anchor_pos[:, 2] = self.anchor_pos_w[:, 2]
        yaw_delta = yaw_quat(quat_mul(self.robot_anchor_quat_w, quat_inv(self.anchor_quat_w)))
        yaw_delta = yaw_delta[:, None, :].expand(-1, len(self.cfg.body_names), -1)
        return anchor_pos[:, None, :] + quat_apply(yaw_delta, self.body_pos_w - self.anchor_pos_w[:, None, :])

    @property
    def body_quat_relative_w(self) -> torch.Tensor:
        """Reference body orientations aligned to the robot's current yaw, retaining reference tilt."""
        yaw_delta = yaw_quat(quat_mul(self.robot_anchor_quat_w, quat_inv(self.anchor_quat_w)))
        return quat_mul(yaw_delta[:, None, :].expand(-1, len(self.cfg.body_names), -1), self.body_quat_w)

    @property
    def anchor_pos_w(self) -> torch.Tensor:
        """The desired anchor position in the world frame. Shape is (num_envs, 3)."""
        return self.motion.body_pos_w[self.time_steps, self.motion_anchor_body_index] + self._env.scene.env_origins

    @property
    def anchor_quat_w(self) -> torch.Tensor:
        """The desired anchor quaternion in the world frame. Shape is (num_envs, 4)."""
        return self.motion.body_quat_w[self.time_steps, self.motion_anchor_body_index]

    @property
    def anchor_lin_vel_w(self) -> torch.Tensor:
        """The desired anchor linear velocity in the world frame. Shape is (num_envs, 3)."""
        return self.motion.body_lin_vel_w[self.time_steps, self.motion_anchor_body_index]

    @property
    def anchor_ang_vel_w(self) -> torch.Tensor:
        """The desired anchor angular velocity in the world frame. Shape is (num_envs, 3)."""
        return self.motion.body_ang_vel_w[self.time_steps, self.motion_anchor_body_index]

    @property
    def robot_body_pos_w(self) -> torch.Tensor:
        """The current body positions of the robot in the world frame. Shape is (num_envs, num_bodies, 3)."""
        return self.robot.data.body_pos_w.torch[:, self.body_indices]

    @property
    def robot_body_quat_w(self) -> torch.Tensor:
        """The current body quaternions of the robot in the world frame. Shape is (num_envs, num_bodies, 4)."""
        return self.robot.data.body_quat_w.torch[:, self.body_indices]

    @property
    def robot_body_lin_vel_w(self) -> torch.Tensor:
        """The current body linear velocities of the robot in the world frame. Shape is (num_envs, num_bodies, 3)."""
        return self.robot.data.body_lin_vel_w.torch[:, self.body_indices]

    @property
    def robot_body_ang_vel_w(self) -> torch.Tensor:
        """The current body angular velocities of the robot in the world frame. Shape is (num_envs, num_bodies, 3)."""
        return self.robot.data.body_ang_vel_w.torch[:, self.body_indices]

    @property
    def robot_anchor_pos_w(self) -> torch.Tensor:
        """The current anchor position of the robot in the world frame. Shape is (num_envs, 3)."""
        return self.robot.data.body_pos_w.torch[:, self.robot_anchor_body_index]

    @property
    def robot_anchor_quat_w(self) -> torch.Tensor:
        """The current anchor quaternion of the robot in the world frame. Shape is (num_envs, 4)."""
        return self.robot.data.body_quat_w.torch[:, self.robot_anchor_body_index]

    @property
    def robot_anchor_lin_vel_w(self) -> torch.Tensor:
        """The current anchor linear velocity of the robot in the world frame. Shape is (num_envs, 3)."""
        return self.robot.data.body_lin_vel_w.torch[:, self.robot_anchor_body_index]

    @property
    def robot_anchor_ang_vel_w(self) -> torch.Tensor:
        """The current anchor angular velocity of the robot in the world frame. Shape is (num_envs, 3)."""
        return self.robot.data.body_ang_vel_w.torch[:, self.robot_anchor_body_index]

    def reset(self, env_ids: Sequence[int] | slice | None = None) -> dict[str, torch.Tensor]:
        """Measure the final tracking errors before sampling and writing the next reference."""
        self.metrics["error_anchor_pos"] = torch.norm(self.anchor_pos_w - self.robot_anchor_pos_w, dim=-1)
        self.metrics["error_anchor_rot"] = quat_error_magnitude(self.anchor_quat_w, self.robot_anchor_quat_w)
        self.metrics["error_anchor_lin_vel"] = torch.norm(self.anchor_lin_vel_w - self.robot_anchor_lin_vel_w, dim=-1)
        self.metrics["error_anchor_ang_vel"] = torch.norm(self.anchor_ang_vel_w - self.robot_anchor_ang_vel_w, dim=-1)
        self.metrics["error_body_pos"] = torch.norm(self.body_pos_relative_w - self.robot_body_pos_w, dim=-1).mean(
            dim=-1
        )
        self.metrics["error_body_rot"] = quat_error_magnitude(self.body_quat_relative_w, self.robot_body_quat_w).mean(
            dim=-1
        )
        self.metrics["error_body_lin_vel"] = torch.norm(self.body_lin_vel_w - self.robot_body_lin_vel_w, dim=-1).mean(
            dim=-1
        )
        self.metrics["error_body_ang_vel"] = torch.norm(self.body_ang_vel_w - self.robot_body_ang_vel_w, dim=-1).mean(
            dim=-1
        )
        self.metrics["error_joint_pos"] = torch.norm(self.joint_pos - self.robot.data.joint_pos.torch, dim=-1)
        self.metrics["error_joint_vel"] = torch.norm(self.joint_vel - self.robot.data.joint_vel.torch, dim=-1)

        return super().reset(env_ids)

    def _start_clip(self, env_ids: Sequence[int] | slice, frames: torch.Tensor, step: int) -> None:
        self._first_frame[env_ids] = frames
        self._frame_offset[env_ids] = frames - step
        self.last_frame[env_ids] = self.motion.clip_end(frames) - 1
        self._frames.timestamp = -1

    def _resample_command(self, env_ids: Sequence[int] | slice) -> None:
        num_envs = len(range(self.num_envs)[env_ids]) if isinstance(env_ids, slice) else len(env_ids)
        if num_envs == 0:
            return
        if self.cfg.sampling_mode == "start":
            ids = torch.arange(self.num_envs, device=self.device)[env_ids]
            frames = self.motion.motion_starts[ids % len(self.motion.names)]
        elif self.cfg.sampling_mode == "adaptive":
            frames = self._adaptive_sampling(env_ids)
        else:
            raise ValueError(f"Unknown motion sampling mode: {self.cfg.sampling_mode}.")
        self._start_clip(env_ids, frames, self._env.command_manager.step)
        root_pos = self.motion.body_pos_w[frames, 0] + self._env.scene.env_origins[env_ids]
        root_ori = self.motion.body_quat_w[frames, 0]
        root_lin_vel = self.motion.body_lin_vel_w[frames, 0]
        root_ang_vel = self.motion.body_ang_vel_w[frames, 0]

        ranges = torch.tensor(
            [self.cfg.pose_range.get(key, (0.0, 0.0)) for key in ("x", "y", "z", "roll", "pitch", "yaw")],
            device=self.device,
        )
        offsets = sample_uniform(ranges[:, 0], ranges[:, 1], (num_envs, 6), device=self.device)
        root_pos += offsets[:, :3]
        root_ori = quat_mul(quat_from_euler_xyz(offsets[:, 3], offsets[:, 4], offsets[:, 5]), root_ori)
        ranges = torch.tensor(
            [self.cfg.velocity_range.get(key, (0.0, 0.0)) for key in ("x", "y", "z", "roll", "pitch", "yaw")],
            device=self.device,
        )
        offsets = sample_uniform(ranges[:, 0], ranges[:, 1], (num_envs, 6), device=self.device)
        root_lin_vel += offsets[:, :3]
        root_ang_vel += offsets[:, 3:]
        joint_pos = self.motion.joint_pos[frames]
        joint_pos += sample_uniform(*self.cfg.joint_position_range, joint_pos.shape, self.device)
        limits = self.robot.data.soft_joint_pos_limits.torch[env_ids]
        joint_pos = joint_pos.clamp(limits[..., 0], limits[..., 1])
        self.robot.write_joint_state_to_sim(joint_pos, self.motion.joint_vel[frames], env_ids=env_ids)
        self.robot.write_root_state_to_sim(
            torch.cat([root_pos, root_ori, root_lin_vel, root_ang_vel], dim=-1), env_ids=env_ids
        )

    def _adaptive_sampling(self, env_ids: Sequence[int] | slice) -> torch.Tensor:
        """Adaptive sampling to compute the starting index of the motion."""
        num_envs = len(range(self.num_envs)[env_ids]) if isinstance(env_ids, slice) else len(env_ids)
        # The previous failures enter the EMA once. Intervening steps only decay it.
        step = self._env.command_manager.step
        elapsed = step - self._last_sample_step
        if elapsed:
            alpha = self.cfg.adaptive_alpha
            self.bin_failed_count.lerp_(self._current_bin_failed, alpha).mul_((1 - alpha) ** (elapsed - 1))
            self._current_bin_failed.zero_()
            self._last_sample_step = step
        episode_failed = self._env.termination_manager.terminated[env_ids]
        if torch.any(episode_failed):
            current_bin_index = torch.clamp(
                self.time_steps * self.bin_count // max(self.motion.time_step_total, 1), 0, self.bin_count - 1
            )
            fail_bins = current_bin_index[env_ids][episode_failed]
            self._current_bin_failed += torch.bincount(fail_bins, minlength=self.bin_count)
        sampling_probabilities = self.bin_failed_count + self.cfg.adaptive_uniform_ratio / float(self.bin_count)
        sampling_probabilities = torch.nn.functional.pad(
            sampling_probabilities.unsqueeze(0).unsqueeze(0), (0, self.cfg.adaptive_kernel_size - 1), mode="replicate"
        )
        sampling_probabilities = torch.nn.functional.conv1d(sampling_probabilities, self.kernel.view(1, 1, -1)).view(-1)
        sampling_probabilities = sampling_probabilities / sampling_probabilities.sum()
        sampled_bins = torch.multinomial(sampling_probabilities, num_envs, replacement=True)
        frames = (
            (sampled_bins + sample_uniform(0.0, 1.0, (num_envs,), device=self.device))
            / self.bin_count
            * (self.motion.time_step_total - 1)
        ).long()
        entropy = -(sampling_probabilities * (sampling_probabilities + 1e-12).log()).sum()
        normalized_entropy = entropy / math.log(self.bin_count) if self.bin_count > 1 else torch.zeros_like(entropy)
        max_prob, max_bin = sampling_probabilities.max(dim=0)
        self.metrics["sampling_entropy"][:] = normalized_entropy
        self.metrics["sampling_top1_prob"][:] = max_prob
        self.metrics["sampling_top1_bin"][:] = max_bin.float() / self.bin_count
        return frames
