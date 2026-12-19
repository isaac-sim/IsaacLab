# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Active-nut thread engagement and cumulative screw-turn tracking."""

from __future__ import annotations

import math

import torch

from isaaclab.utils.math import quat_conjugate, quat_mul


def nut_engaged_on_bolt(
    nut_pos: torch.Tensor,
    nut_quat_xyzw: torch.Tensor,
    bolt_base_pos: torch.Tensor,
    major_diameter_m: torch.Tensor,
    bolt_height_m: torch.Tensor,
    flange_height_m: torch.Tensor,
    nut_height_m: torch.Tensor,
    radial_tolerance_m: float,
    max_tilt_rad: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Check whether each env's active nut is coaxially seated on its bolt; returns ``(engaged, depth, radial)``."""
    radial_dist = torch.hypot(nut_pos[..., 0] - bolt_base_pos[..., 0], nut_pos[..., 1] - bolt_base_pos[..., 1])
    qx, qy = nut_quat_xyzw[..., 0], nut_quat_xyzw[..., 1]
    level = (1.0 - 2.0 * (qx * qx + qy * qy)).abs().clamp(max=1.0) >= math.cos(max_tilt_rad)

    z_flange_top = bolt_base_pos[..., 2] + flange_height_m
    z_entry = z_flange_top + bolt_height_m + 0.5 * nut_height_m
    z_bottom = z_flange_top + 0.5 * nut_height_m
    axial_depth = (z_entry - nut_pos[..., 2]).clamp(min=0.0)
    axial_in_range = (nut_pos[..., 2] <= z_entry + 0.002) & (nut_pos[..., 2] >= z_bottom - 0.002)

    radial_limit = radial_tolerance_m + 0.25 * major_diameter_m
    engaged = (radial_dist <= radial_limit) & level & axial_in_range
    return engaged, axial_depth.clamp(max=bolt_height_m), radial_dist


def advance_screw_turns(
    engaged: torch.Tensor,
    prev_engaged: torch.Tensor,
    axial_depth_m: torch.Tensor,
    pitch_m: torch.Tensor,
    depth_baseline_m: torch.Tensor,
    turns: torch.Tensor,
    turns_best: torch.Tensor,
    nut_quat_xyzw: torch.Tensor,
    prev_nut_quat_xyzw: torch.Tensor,
    yaw_turns: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Advance tightening turns via ``min(depth_turns, yaw_turns)``, rebasing yaw across disengagement."""
    first_engage = engaged & (depth_baseline_m < 0.0)
    depth_baseline_m = torch.where(first_engage, axial_depth_m, depth_baseline_m)
    continuously_engaged = engaged & prev_engaged & ~first_engage

    dq = quat_mul(nut_quat_xyzw.reshape(-1, 4), quat_conjugate(prev_nut_quat_xyzw.reshape(-1, 4))).view_as(
        nut_quat_xyzw
    )
    dq = torch.where(dq[..., 3:4] < 0.0, -dq, dq)
    delta_yaw_turns = -2.0 * torch.atan2(dq[..., 2], dq[..., 3]) / (2.0 * math.pi)

    yaw_turns = torch.where(first_engage, torch.zeros_like(yaw_turns), yaw_turns)
    yaw_turns = torch.where(continuously_engaged, yaw_turns + delta_yaw_turns, yaw_turns)

    depth_turns = (axial_depth_m - depth_baseline_m) / pitch_m
    turns = torch.where(engaged, torch.minimum(depth_turns, yaw_turns), turns)
    turns_gain = (turns - turns_best).clamp(min=0.0)
    return depth_baseline_m, turns, turns_best + turns_gain, turns_gain, nut_quat_xyzw.clone(), yaw_turns


class ActiveThreadState:
    """Per-environment engagement and screw-turn accumulators for the active nut slot."""

    def __init__(self, num_envs: int, device: torch.device | str) -> None:
        self.engaged = torch.zeros(num_envs, dtype=torch.bool, device=device)
        self.prev_engaged = torch.zeros(num_envs, dtype=torch.bool, device=device)
        self.screwed = torch.zeros(num_envs, dtype=torch.bool, device=device)
        self.axial_depth_m = torch.zeros(num_envs, dtype=torch.float32, device=device)
        self.radial_dist_m = torch.zeros(num_envs, dtype=torch.float32, device=device)
        self.depth_baseline_m = torch.full((num_envs,), -1.0, dtype=torch.float32, device=device)
        self.yaw_turns = torch.zeros(num_envs, dtype=torch.float32, device=device)
        self.turns = torch.zeros(num_envs, dtype=torch.float32, device=device)
        self.turns_best = torch.zeros(num_envs, dtype=torch.float32, device=device)
        self.turns_gain = torch.zeros(num_envs, dtype=torch.float32, device=device)
        self.prev_rot = torch.zeros((num_envs, 4), dtype=torch.float32, device=device)
        self.prev_rot[:, 3] = 1.0

    def reset(self, env_ids: torch.Tensor, active_nut_rot: torch.Tensor) -> None:
        """Clear all turn accumulators for *env_ids* and anchor ``prev_rot`` to the reset nut orientation."""
        self.depth_baseline_m[env_ids] = -1.0
        self.prev_rot[env_ids] = active_nut_rot
        self.yaw_turns[env_ids] = 0.0
        self.turns[env_ids] = 0.0
        self.turns_best[env_ids] = 0.0
        self.turns_gain[env_ids] = 0.0
        self.engaged[env_ids] = False
        self.prev_engaged[env_ids] = False
        self.screwed[env_ids] = False

    def update(
        self,
        *,
        nut_pos: torch.Tensor,
        nut_rot: torch.Tensor,
        bolt_pos: torch.Tensor,
        major_diameter_m: torch.Tensor,
        pitch_m: torch.Tensor,
        bolt_height_m: torch.Tensor,
        flange_height_m: torch.Tensor,
        nut_height_m: torch.Tensor,
        radial_tolerance_m: float,
        max_tilt_rad: float,
        target_screw_turns: float,
        advance_turns: bool,
    ) -> None:
        """Recompute coaxial engagement and optionally advance cumulative screw turns for each active nut."""
        self.engaged, self.axial_depth_m, self.radial_dist_m = nut_engaged_on_bolt(
            nut_pos,
            nut_rot,
            bolt_pos,
            major_diameter_m,
            bolt_height_m,
            flange_height_m,
            nut_height_m,
            radial_tolerance_m,
            max_tilt_rad,
        )
        if not advance_turns:
            return
        baseline, turns, turns_best, turns_gain, prev_rot, yaw_turns = advance_screw_turns(
            self.engaged,
            self.prev_engaged,
            self.axial_depth_m,
            pitch_m,
            self.depth_baseline_m,
            self.turns,
            self.turns_best,
            nut_rot,
            self.prev_rot,
            self.yaw_turns,
        )
        self.depth_baseline_m, self.turns, self.turns_best = baseline, turns, turns_best
        self.turns_gain, self.yaw_turns = turns_gain, yaw_turns
        self.prev_rot.copy_(prev_rot)
        self.prev_engaged.copy_(self.engaged)
        self.screwed = self.screwed | (self.engaged & (turns >= target_screw_turns))
